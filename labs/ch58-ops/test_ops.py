"""Chapter 58 policy, health join, alerts, and rollback canaries."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FIX = Path(__file__).resolve().parent / "fixtures"

from fieldnote.ops import (
    check_dockerfile,
    check_k8s,
    evaluate,
    join_health,
    plan_rollback,
)


def test_ok_dockerfile_passes():
    text = (FIX / "Dockerfile.ok").read_text()
    r = check_dockerfile(text, "Dockerfile.ok")
    assert r.ok, r.errors


def test_bad_dockerfile_fails():
    text = (FIX / "Dockerfile.bad").read_text()
    r = check_dockerfile(text, "Dockerfile.bad")
    assert not r.ok
    joined = " ".join(r.errors).lower()
    assert "floating" in joined or "digest" in joined
    assert "user" in joined or "root" in joined


def test_template_dockerfile_fails_until_filled():
    text = (ROOT / "deploy/docker/Dockerfile").read_text()
    r = check_dockerfile(text, "deploy/docker/Dockerfile")
    assert not r.ok
    assert any("placeholder" in e.lower() or "digest" in e.lower() for e in r.errors)


def test_ok_k8s_passes():
    text = (ROOT / "deploy/k8s/fieldnote-deploy.yaml").read_text()
    r = check_k8s(text, "fieldnote-deploy.yaml")
    assert r.ok, r.errors


def test_bad_k8s_fails():
    text = (FIX / "deploy.bad.yaml").read_text()
    r = check_k8s(text, "deploy.bad.yaml")
    assert not r.ok
    joined = " ".join(r.errors).lower()
    assert "latest" in joined or "floating" in joined
    assert "privileged" in joined
    assert "hostnetwork" in joined


def test_health_join_mismatch_rolls_attention():
    h = {"status": "ok", "dest": "extract-v1@sha256:bbb"}
    r = {"ready": True, "accepting": True, "dest": "extract-v1@sha256:bbb"}
    j = join_health(h, r, {"in_flight": 0}, expected_dest="extract-v1@sha256:aaa")
    assert j.ok is False
    assert j.dest_match is False


def test_health_join_ok():
    pin = "extract-v1@sha256:aaa"
    j = join_health({"status": "ok", "dest": pin}, {"ready": True, "accepting": True, "dest": pin},
                    {"in_flight": 0}, expected_dest=pin)
    assert j.ok and j.dest_match


def test_alerts_danger_and_egress_are_rollback():
    a = evaluate(dest_match=True, ready=True, accepting=True, wrong_route_to_door=1, egress_attempts=0)
    assert any(x.code == "danger_cap" and x.severity == "rollback" for x in a)
    b = evaluate(dest_match=True, ready=True, accepting=True, egress_attempts=1)
    assert any(x.code == "egress" and x.severity == "rollback" for x in b)


def test_alerts_ok_when_quiet():
    a = evaluate(dest_match=True, ready=True, accepting=True, p95_ms=800, p95_budget_ms=2000,
                 wrong_route_to_door=0, egress_attempts=0, in_flight=1, max_in_flight=4)
    assert a == [type(a[0])(severity="ok", code="ok", message="no alert rule fired")] or a[0].code == "ok"


def test_rollback_plan_refuses_empty_pin():
    with pytest.raises(ValueError):
        plan_rollback(running_dest="a", pin_dest="", reason="test")
    p = plan_rollback(running_dest="old", pin_dest="pin", reason="target_mismatch")
    assert p.expected_dest == "pin"
    assert "POST /drain" in " ".join(p.steps)
    assert any(":latest" in n for n in p.notes)


def test_p95_page():
    a = evaluate(dest_match=True, ready=True, accepting=True, p95_ms=12000, p95_budget_ms=3000)
    assert any(x.code == "p95" and x.severity == "page" for x in a)
