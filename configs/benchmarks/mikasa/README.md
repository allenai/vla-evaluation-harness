---
smoke_config: eval.yaml
---

# Mikasa

Memory-intensive robot manipulation benchmark (ManiSkill3/SAPIEN).
[Paper](https://arxiv.org/abs/2502.10550) | [GitHub](https://github.com/CognitiveAISystems/MIKASA-Robo)

**Docker image:** `ghcr.io/allenai/vla-evaluation-harness/mikasa-robo:latest`, community support: build it with `docker/build.sh mikasa_robo` (published images stop at 0.10.0).

## Configs

| File | Description | Tasks | Episodes/task |
|------|-------------|:-----:|:-------------:|
| `eval.yaml` | Full Mikasa evaluation | 12 | 50 |
