"""Refuse floating tags and missing runtime constraints in deploy files."""

from __future__ import annotations

import re
from dataclasses import dataclass

FLOATING = re.compile(r"(?:^|[:\s@/])(?:latest|main|master)(?:\s|$|['\"])", re.I)
FROM_LINE = re.compile(r"^\s*FROM\s+(\S+)", re.I | re.M)
DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$", re.I)
PLACEHOLDER = re.compile(r"replace|changeme|example|base_digest", re.I)
USER_LINE = re.compile(r"^\s*USER\s+(?!0\b|root\b)(\S+)", re.I | re.M)
HEALTHCHECK = re.compile(r"^\s*HEALTHCHECK\b", re.I | re.M)


@dataclass(frozen=True)
class PolicyFinding:
    path: str
    ok: bool
    errors: tuple[str, ...]

    def to_public(self) -> dict:
        return {"path": self.path, "ok": self.ok, "errors": list(self.errors)}


def check_dockerfile(text: str, path: str = "Dockerfile") -> PolicyFinding:
    errors: list[str] = []
    froms = FROM_LINE.findall(text)
    if not froms:
        errors.append("no FROM line")
    for image in froms:
        if image.startswith("--"):  # FROM --platform=... next token not parsed; skip flags
            continue
        # FROM [--platform=x] image  is not fully parsed; image is first token.
        if FLOATING.search(image) or image.endswith(":latest"):
            errors.append(f"floating tag in FROM {image}")
        if not DIGEST.search(image):
            errors.append(f"FROM is not digest-pinned: {image}")
        if PLACEHOLDER.search(image):
            errors.append(f"placeholder digest in FROM {image}; fill a deployment-noted digest")
    if not USER_LINE.search(text):
        errors.append("no non-root USER")
    if not HEALTHCHECK.search(text):
        errors.append("no HEALTHCHECK")
    if re.search(r"^\s*USER\s+(0|root)\s*$", text, re.I | re.M):
        errors.append("USER root is refused")
    return PolicyFinding(path=path, ok=not errors, errors=tuple(errors))


_LATEST_IMAGE = re.compile(r"image:\s*\S+:(?:latest|main|master)\b", re.I)
_DIGEST_IMAGE = re.compile(r"image:\s*\S+@sha256:[0-9a-f]{64}", re.I)
_RUN_AS_NON_ROOT = re.compile(r"runAsNonRoot:\s*true")
_READ_ONLY = re.compile(r"readOnlyRootFilesystem:\s*true")
_RESOURCES = re.compile(r"resources:\s*\n(?:[ \t]+.+\n)*?[ \t]+limits:", re.I)
_DEST_ANNOT = re.compile(r"(target|target-hash|fieldnote.io/target|dest|dest-hash|fieldnote.io/dest):\s*\S+", re.I)  # legacy dest keys still accepted
_PRIVILEGED = re.compile(r"privileged:\s*true")
_HOST_NET = re.compile(r"hostNetwork:\s*true")


def check_k8s(text: str, path: str = "deploy.yaml") -> PolicyFinding:
    errors: list[str] = []
    if _LATEST_IMAGE.search(text) or re.search(r"image:\s*\S+:latest\b", text):
        errors.append("floating image tag")
    if "kind: Deployment" in text or "kind: Pod" in text:
        if not _DIGEST_IMAGE.search(text):
            errors.append("container image is not digest-pinned")
        if not _RUN_AS_NON_ROOT.search(text):
            errors.append("runAsNonRoot is not true")
        if not _READ_ONLY.search(text):
            errors.append("readOnlyRootFilesystem is not true")
        if not re.search(r"^\s+limits:", text, re.M):
            errors.append("no resource limits")
        if not _DEST_ANNOT.search(text):
            errors.append("no target hash annotation or label")
        if not re.search(r"readinessProbe:", text):
            errors.append("no readinessProbe")
        if not re.search(r"livenessProbe:", text):
            errors.append("no livenessProbe")
    if _PRIVILEGED.search(text):
        errors.append("privileged is refused")
    if _HOST_NET.search(text):
        errors.append("hostNetwork is refused")
    if PLACEHOLDER.search(text) and "sha256:" in text.lower():
        # placeholder in a digest position
        if re.search(r"sha256:[0-9a-f]*[A-Zg-z_]", text) or PLACEHOLDER.search(text):
            if re.search(r"sha256:.*(?:replace|changeme|example|BASE_DIGEST)", text, re.I):
                errors.append("placeholder digest; fill a deployment-noted digest")
    return PolicyFinding(path=path, ok=not errors, errors=tuple(errors))
