---
smoke_config: eval.yaml
---

# LIBERO-Mem

LIBERO memory-augmented tasks requiring episodic memory (MuJoCo/robosuite).
[Paper](https://arxiv.org/abs/2310.07899) | [GitHub](https://github.com/Lifelong-Robot-Learning/LIBERO)

**Docker image:** `ghcr.io/allenai/vla-evaluation-harness/libero-mem:latest`, community support: build it with `docker/build.sh libero_mem` (published images stop at 0.10.0).

## Configs

| File | Description | Tasks | Episodes/task |
|------|-------------|:-----:|:-------------:|
| `eval.yaml` | LIBERO-Mem evaluation | 10 | 50 |
