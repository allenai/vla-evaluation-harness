---
smoke_config: spatial.yaml
---

# LIBERO-Plus

LIBERO robustness across 7 perturbation dimensions: layout, camera, initial state, language, light, texture, sensor noise (MuJoCo/robosuite).
[Paper](https://arxiv.org/abs/2510.13626) | [GitHub](https://github.com/sylvestf/LIBERO-plus)

**Docker image:** `ghcr.io/allenai/vla-evaluation-harness/libero-plus:latest`

## Configs

| File | Description | Tasks | Episodes/task |
|------|-------------|:-----:|:-------------:|
| `spatial.yaml` | LIBERO+ Spatial suite | 10 | 50 |
| `all.yaml` | LIBERO+ all suites | 40 | 50 |
