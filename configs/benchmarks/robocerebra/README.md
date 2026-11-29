---
smoke_config: eval.yaml
---

# RoboCerebra

Cognitive robot manipulation benchmark (MuJoCo/robosuite).
[Paper](https://arxiv.org/abs/2506.06677) | [GitHub](https://github.com/buaa-colalab/RoboCerebra)

**Docker image:** `ghcr.io/allenai/vla-evaluation-harness/robocerebra:latest`, community support: build it with `docker/build.sh robocerebra` (published images stop at 0.10.0).

## Configs

| File | Description | Tasks | Episodes/task |
|------|-------------|:-----:|:-------------:|
| `eval.yaml` | Full RoboCerebra evaluation | 5 | 50 |
