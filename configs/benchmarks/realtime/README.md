---
smoke_config: null  # requires real-time capable server
---

# Real-Time Evaluation

Wall-clock-paced evaluation via vla-eval's `mode: live` episode runner.

A benchmark can run here only if it implements `get_hold_action` (the safe stale-tick hold that the runner reuses when the model hasn't produced a fresh action). Kinetix implements it; LIBERO is sync-only and does not.

**Docker image:** `vla-eval/kinetix:latest`, built locally with `docker/build.sh kinetix`

## Configs

| File | Description | Episodes/task |
|------|-------------|:-------------:|
| `eval.yaml` | Kinetix at 10 Hz wall-clock (minimal example) | 10 |

For the RTC paper protocol in live mode, see `configs/benchmarks/kinetix/realtime.yaml`.
