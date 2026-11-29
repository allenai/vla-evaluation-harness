---
smoke_config: spatial.yaml
---

# LIBERO-Plus

LIBERO robustness across 7 perturbation dimensions: layout, camera, initial state, language, light, texture, sensor noise (MuJoCo/robosuite).
[Paper](https://arxiv.org/abs/2510.13626) | [GitHub](https://github.com/sylvestf/LIBERO-plus)

**Docker image:** `ghcr.io/allenai/vla-evaluation-harness/libero-plus:latest`

## Configs

Each perturbed variant is a task, run once (upstream: `num_trials_per_task: 1`).

| File | Description | Variants | Episodes/variant |
|------|-------------|:-----:|:-------------:|
| `spatial.yaml` | LIBERO+ Spatial suite | 2,293 | 1 |
| `all.yaml` | LIBERO+ all suites | 10,030 | 1 |
