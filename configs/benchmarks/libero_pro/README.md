---
smoke_config: eval.yaml
---

# LIBERO-Pro

Extended LIBERO evaluation with harder task configurations (MuJoCo/robosuite).
[Paper](https://arxiv.org/abs/2310.07899) | [GitHub](https://github.com/Lifelong-Robot-Learning/LIBERO)

**Docker image:** `ghcr.io/allenai/vla-evaluation-harness/libero:latest`

## Configs

| File | Description | Tasks | Episodes/task |
|------|-------------|:-----:|:-------------:|
| `eval.yaml` | `libero_spatial_with_mug` (distractor mug) | 10 | 50 |
| `perturbations.yaml` | Paper protocol: 4 suites × object, position (`swap`), language, task perturbations | 160 | 50 |
