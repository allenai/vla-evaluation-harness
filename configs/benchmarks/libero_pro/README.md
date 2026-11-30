---
smoke_config: eval.yaml
---

# LIBERO-Pro

LIBERO under perturbed objects, initial states, instructions and environments, to separate skill from memorization (MuJoCo/robosuite).
[Paper](https://arxiv.org/abs/2510.03827) | [GitHub](https://github.com/Zxy-MLlab/LIBERO-PRO)

**Docker image:** `ghcr.io/allenai/vla-evaluation-harness/libero-pro:latest`

## Configs

| File | Description | Tasks | Episodes/task |
|------|-------------|:-----:|:-------------:|
| `eval.yaml` | `libero_spatial_with_mug` (distractor mug) | 10 | 50 |
| `perturbations.yaml` | 4 suites × object, position (`swap`), language, task perturbations; BDDL instructions | 160 | 50 |
| `perturbations_upstream_prompt.yaml` | The same, with the file-name instructions of the official runners and leaderboard | 160 | 50 |

## Instructions

The `lan` and `task` suites rewrite each task's BDDL `(:language ...)` (`task` also its goal) but keep the
original file names, and LIBERO derives `task.language` from the file name, so the official runners give the
model the original instruction. The maintainers recommend the BDDL instruction instead
([LIBERO-PRO#14](https://github.com/Zxy-MLlab/LIBERO-PRO/issues/14)), as recent papers do; that is the
adapter default (`instruction: bddl`). `instruction: filename` reproduces the leaderboard's setting.
