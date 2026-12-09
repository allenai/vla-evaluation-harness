---
smoke_config: eval.yaml
---

# VLABench

Language-conditioned manipulation with long-horizon reasoning (MuJoCo / dm_control).
[Paper](https://arxiv.org/abs/2412.18194) | [GitHub](https://github.com/OpenMOSS/VLABench)

**Docker image:** `vla-eval/vlabench:latest`, built locally with `docker/build.sh vlabench` (community tier, not published).

## Configs

| File | Description | Tasks | Episodes/task |
|------|-------------|:-----:|:-------------:|
| `eval.yaml` | Full VLABench evaluation | 100 | 20 |
