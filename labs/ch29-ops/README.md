# Chapter 29 Lab: Enterprise Production Infrastructure, KServe/Ray Serve, OpenTelemetry & FinOps (Lab 58-B)

This directory contains the executable production control-plane suite for **The Small Language Models Handbook** (Chapter 29, Topics 57–58):

- **`manifests/kserve_inferenceservice.yaml`**: Digest-pinned, non-root, read-only rootfs KServe v1beta1 `InferenceService` with NVIDIA MIG `1g.10gb`, startup/readiness/liveness probes, canary traffic split, and tenant `ResourceQuota`.
- **`manifests/ray_serve_config.yaml`**: Ray Serve deployment with fractional GPU allocation, multi-LoRA configuration, graceful shutdown draining, and asymmetric upscale/downscale hysteresis.
- **`manifests/otel_prometheus_grafana.yaml`**: OpenTelemetry Collector pipeline with mandatory `attributes/pii_scrub` processor (deleting prompts, completions, emails, phones and hashing tenant IDs) + Prometheus multi-window 14.4x burn-rate SLO alert rules.
- **`slm_ops_control_plane_lab.py`**: Deterministic verifier exercising MLflow-style registry & 8-field Model Card promotion gates, static manifest policy validation, 200-span PII-leak audit, healthy & regressed canary rollback simulation, dark-launch shadow mirroring, and exact multi-tenant FinOps reconciliation (`8/8` assertions PASS).
- **`make_fig_stageG1.py`**: Generates `fig58b1.png` / `fig58b1.svg`.

## Running the Lab

```bash
python slm_ops_control_plane_lab.py
pytest test_ch29_ops.py
```

*Note: Static YAML validation and control-plane simulations run 100% deterministically on CPU; live `kubectl apply` and GPU cluster scheduling remain reader-run on your Kubernetes cluster.*
