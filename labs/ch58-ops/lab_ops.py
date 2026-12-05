"""Lab 58-A: policy and alert canaries. No container runtime, no cluster."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.ops import check_dockerfile, check_k8s, evaluate, join_health, plan_rollback

IST = ZoneInfo("Asia/Kolkata")
OUT = Path(__file__).resolve().parent / "lab58a.json"
FIX = Path(__file__).resolve().parent / "fixtures"


def pub_alerts(alerts):
    return [{"severity": a.severity, "code": a.code, "message": a.message} for a in alerts]


def main() -> None:
    ok_df = check_dockerfile((FIX / "Dockerfile.ok").read_text(), "Dockerfile.ok")
    bad_df = check_dockerfile((FIX / "Dockerfile.bad").read_text(), "Dockerfile.bad")
    tmpl_df = check_dockerfile((ROOT / "deploy/docker/Dockerfile").read_text(), "deploy/docker/Dockerfile")
    ok_k8s = check_k8s((ROOT / "deploy/k8s/fieldnote-deploy.yaml").read_text(), "fieldnote-deploy.yaml")
    bad_k8s = check_k8s((FIX / "deploy.bad.yaml").read_text(), "deploy.bad.yaml")
    pin = "extract-v1@sha256:" + "a" * 64
    other = "extract-v1@sha256:" + "b" * 64
    joined_ok = join_health({"status": "ok", "dest": pin}, {"ready": True, "accepting": True, "dest": pin},
                            {"in_flight": 0}, expected_dest=pin)
    joined_bad = join_health({"status": "ok", "dest": other}, {"ready": True, "accepting": True, "dest": other},
                             {"in_flight": 1}, expected_dest=pin)
    alerts_mismatch = evaluate(dest_match=False, ready=True, accepting=True)
    alerts_danger = evaluate(dest_match=True, ready=True, accepting=True, wrong_route_to_door=1)
    alerts_ok = evaluate(dest_match=True, ready=True, accepting=True, p95_ms=800, p95_budget_ms=2000,
                         wrong_route_to_door=0, egress_attempts=0)
    plan = plan_rollback(running_dest=other, pin_dest=pin, reason="target_mismatch")
    payload = {
        "lab": "58-A",
        "stamp": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST (India time)"),
        "kind": "software policy and alert fixtures; no container runtime, no cluster, no generate",
        "dockerfile_ok": ok_df.to_public(),
        "dockerfile_bad": bad_df.to_public(),
        "dockerfile_template": tmpl_df.to_public(),
        "k8s_template_shape": ok_k8s.to_public(),
        "k8s_bad": bad_k8s.to_public(),
        "health_join_ok": joined_ok.to_public(),
        "health_join_mismatch": joined_bad.to_public(),
        "alerts_mismatch": pub_alerts(alerts_mismatch),
        "alerts_danger": pub_alerts(alerts_danger),
        "alerts_quiet": pub_alerts(alerts_ok),
        "rollback_steps": plan.to_public(),
        "notes": [
            "64-letter-a digests are fixtures, not pulled images. Replace them in any deployment-note you sign.",
            "The deploy/docker/Dockerfile template is supposed to fail until BASE_DIGEST is filled.",
        ],
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
