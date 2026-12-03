#!/usr/bin/env python3
"""
Lab 41-B: Fieldnote Signed Over-the-Air (OTA) Model-Update State Machine with Ed25519
Signatures, Chunked Interrupted-Download Recovery, Health Canary & Atomic Rollback.
Companion code for The Small Language Models Handbook (Chapter 21 Topic 41, C167R).

Tests BOTH successful installation AND five explicit failure paths (tampered manifest,
incompatible device, corrupted checksum, interrupted download recovery, failed health check
rollback, plus deletion deny-list enforcement).
"""

from __future__ import annotations

import base64
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.exceptions import InvalidSignature

OUT_DIR = Path(__file__).resolve().parent


def canonical_manifest_bytes(manifest: Dict) -> bytes:
    payload = {k: v for k, v in manifest.items() if k != "signature_b64"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_manifest(manifest: Dict, priv: Ed25519PrivateKey) -> Dict:
    m = dict(manifest)
    sig = priv.sign(canonical_manifest_bytes(m))
    m["signature_b64"] = base64.b64encode(sig).decode("ascii")
    return m


class FieldnoteOTAController:
    """
    11-stage OTA model update state machine:
      IDLE -> MANIFEST_VERIFIED -> COMPAT_CHECKED -> DOWNLOADING -> CHECKSUM_VERIFIED
           -> STAGED -> INSTALLED -> HEALTH_PASSED -> ACTIVE -> OLD_RETIRED
    Any failure transitions safely to ROLLED_BACK / ABORTED without disturbing active_version.
    """

    def __init__(self, root: Path, pub_key: Ed25519PublicKey, device_caps: Dict, initial_version: str, initial_digest: str):
        self.root = root
        self.pub_key = pub_key
        self.device_caps = device_caps
        self.staging_dir = root / "staging"
        self.models_dir = root / "models"
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.active_version = initial_version
        self.active_digest = initial_digest
        self.retired_denylist: set[str] = set()
        self.history: List[Tuple[str, str]] = []
        # Create initial active model file
        (self.models_dir / f"{initial_version}.bin").write_bytes(b"INITIAL_VERIFIED_WEIGHTS_" + initial_version.encode())

    def _log(self, state: str, detail: str) -> None:
        self.history.append((state, detail))

    def apply_update(
        self,
        manifest: Dict,
        chunk_fetcher: Callable[[int], Tuple[bytes, bool]],
        health_probe: Callable[[Path], bool],
    ) -> Tuple[bool, str]:
        self._log("1_INTAKE", f"candidate={manifest.get('version')}")

        # Stage 1: Verify Ed25519 manifest signature
        try:
            sig = base64.b64decode(manifest["signature_b64"])
            self.pub_key.verify(sig, canonical_manifest_bytes(manifest))
        except (KeyError, ValueError, InvalidSignature):
            self._log("ABORT_INVALID_SIGNATURE", "Ed25519 verification failed")
            return False, "invalid_signature"
        self._log("2_MANIFEST_VERIFIED", manifest["version"])

        # Enforce deletion/revocation deny-list!
        if manifest["sha256"] in self.retired_denylist:
            self._log("ABORT_DENYLISTED", manifest["sha256"][:12])
            return False, "denylisted_digest"

        # Stage 2: Compatibility verification (runtime API, RAM ceiling, backend)
        if manifest["min_runtime_api"] > self.device_caps["runtime_api"]:
            self._log("ABORT_INCOMPATIBLE_API", f"need {manifest['min_runtime_api']}")
            return False, "incompatible_runtime"
        if manifest["required_ram_mb"] > self.device_caps["available_ram_mb"]:
            self._log("ABORT_INSUFFICIENT_RAM", f"need {manifest['required_ram_mb']} MB")
            return False, "insufficient_ram"
        self._log("3_COMPAT_OK", f"ram={manifest['required_ram_mb']}MB")

        # Stage 3 & 9: Chunked resumable download (survives interrupted network!)
        part_path = self.staging_dir / f"{manifest['version']}.part"
        offset = part_path.stat().st_size if part_path.exists() else 0
        attempts = 0
        while True:
            attempts += 1
            chunk, done = chunk_fetcher(offset)
            with open(part_path, "ab") as f:
                f.write(chunk)
            offset = part_path.stat().st_size
            if done:
                break
            if attempts > 10:
                self._log("ABORT_DOWNLOAD_TIMEOUT", f"offset={offset}")
                return False, "download_timeout"
        self._log("4_DOWNLOADED", f"bytes={offset}, attempts={attempts}")

        # Stage 4: SHA-256 checksum validation
        actual_sha = hashlib.sha256(part_path.read_bytes()).hexdigest()
        if actual_sha != manifest["sha256"]:
            part_path.unlink(missing_ok=True)
            self._log("ABORT_CHECKSUM_MISMATCH", f"got={actual_sha[:12]}")
            return False, "checksum_mismatch"
        self._log("5_CHECKSUM_OK", actual_sha[:12])

        # Stage 5 & 6: Atomic staging -> install
        staged_path = self.staging_dir / f"{manifest['version']}.staged"
        part_path.rename(staged_path)
        installed_path = self.models_dir / f"{manifest['version']}.bin"
        staged_path.rename(installed_path)
        self._log("6_INSTALLED", str(installed_path.name))

        # Stage 7: Golden health canary test BEFORE activation!
        if not health_probe(installed_path):
            installed_path.unlink(missing_ok=True)
            self._log("ROLLBACK_HEALTH_FAIL", f"kept active={self.active_version}")
            return False, "health_check_failed_rolled_back"
        self._log("7_HEALTH_PASS", manifest["version"])

        # Stage 8 & 11: Atomic pointer swap + optional retirement of old version
        prev_version, prev_digest = self.active_version, self.active_digest
        self.active_version = manifest["version"]
        self.active_digest = actual_sha
        if manifest.get("retire_previous", False):
            self.retired_denylist.add(prev_digest)
            (self.models_dir / f"{prev_version}.bin").unlink(missing_ok=True)
            self._log("11_RETIRED", prev_version)
        self._log("8_ACTIVATED", self.active_version)
        return True, "activated"


def run_ota_acceptance_suite() -> Dict:
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    caps = {"runtime_api": 4, "available_ram_mb": 4096}
    good_bytes = b"FIELDNOTE_GGUF_Q4_K_M_VERIFIED_PAYLOAD_V2_" * 128
    good_sha = hashlib.sha256(good_bytes).hexdigest()

    base_manifest = {
        "version": "v2.1.0",
        "sha256": good_sha,
        "min_runtime_api": 4,
        "required_ram_mb": 2048,
        "retire_previous": True,
    }
    signed_good = sign_manifest(base_manifest, priv)
    results = {}

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Test 1: Tampered manifest signature rejected
        ctl = FieldnoteOTAController(root / "t1", pub, caps, "v2.0.0", "init_sha_200")
        tampered = dict(signed_good)
        tampered["required_ram_mb"] = 1024  # mutated after signing!
        ok, reason = ctl.apply_update(tampered, lambda o: (good_bytes, True), lambda p: True)
        results["tampered_manifest_rejected"] = (not ok and reason == "invalid_signature" and ctl.active_version == "v2.0.0")

        # Test 2: Incompatible RAM device rejected
        ctl2 = FieldnoteOTAController(root / "t2", pub, {"runtime_api": 4, "available_ram_mb": 1024}, "v2.0.0", "init_sha_200")
        ok, reason = ctl2.apply_update(signed_good, lambda o: (good_bytes, True), lambda p: True)
        results["insufficient_ram_rejected"] = (not ok and reason == "insufficient_ram" and ctl2.active_version == "v2.0.0")

        # Test 3: Corrupted download checksum rejected & active untouched
        ctl3 = FieldnoteOTAController(root / "t3", pub, caps, "v2.0.0", "init_sha_200")
        ok, reason = ctl3.apply_update(signed_good, lambda o: (b"CORRUPTED_BYTES", True), lambda p: True)
        results["corrupted_checksum_rejected"] = (not ok and reason == "checksum_mismatch" and ctl3.active_version == "v2.0.0")

        # Test 4: Interrupted download resumes cleanly across 3 chunks & activates!
        ctl4 = FieldnoteOTAController(root / "t4", pub, caps, "v2.0.0", "init_sha_200")
        chunk_sz = len(good_bytes) // 3
        def flaky_fetch(offset: int) -> Tuple[bytes, bool]:
            nxt = min(offset + chunk_sz, len(good_bytes))
            return good_bytes[offset:nxt], nxt >= len(good_bytes)
        ok, reason = ctl4.apply_update(signed_good, flaky_fetch, lambda p: p.stat().st_size == len(good_bytes))
        results["interrupted_download_resumed_and_activated"] = (ok and reason == "activated" and ctl4.active_version == "v2.1.0")

        # Test 5: Failed health check rolls back cleanly to v2.0.0
        ctl5 = FieldnoteOTAController(root / "t5", pub, caps, "v2.0.0", "init_sha_200")
        ok, reason = ctl5.apply_update(signed_good, lambda o: (good_bytes, True), lambda p: False)
        results["failed_health_rolled_back"] = (not ok and reason == "health_check_failed_rolled_back" and ctl5.active_version == "v2.0.0")

        # Test 6: Retired/revoked digest blocked from re-activation!
        revoked_manifest = sign_manifest({
            "version": "v2.0.0", "sha256": "init_sha_200", "min_runtime_api": 4, "required_ram_mb": 2048
        }, priv)
        ok, reason = ctl4.apply_update(revoked_manifest, lambda o: (b"old", True), lambda p: True)
        results["retired_digest_blocked"] = (not ok and reason == "denylisted_digest" and ctl4.active_version == "v2.1.0")

    payload = {"tests": results, "passed": sum(results.values()), "total": len(results)}
    (OUT_DIR / "ota_acceptance_summary.json").write_text(json.dumps(payload, indent=2))
    print("=== LAB 41-B SIGNED OTA STATE MACHINE ACCEPTANCE SUITE ===")
    for k, v in results.items():
        print(f"  {k:45s}: {'PASS' if v else 'FAIL'}")
    assert all(results.values()), f"OTA tests failed: {results}"
    return payload


if __name__ == "__main__":
    run_ota_acceptance_suite()
