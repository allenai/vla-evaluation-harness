---
smoke_config: libero.yaml
---

# π₀ / π₀-FAST

Flow-matching VLA from Physical Intelligence. [Paper](https://arxiv.org/abs/2410.24164) | [GitHub](https://github.com/Physical-Intelligence/openpi)

## Configs

| File | Benchmark | Checkpoint |
|------|-----------|------------|
| `libero.yaml` | LIBERO | π₀ |
| `libero_fast.yaml` | LIBERO | π₀-FAST |
| `droid.yaml` | DROID / LADDER RoboLab-Long | π₀.₅ DROID |
| `libero_dynamic_async.yaml` | LIBERO-Dynamic, async queue (K = 4, 60.294 ms) | π₀.₅ |
| `libero_dynamic_sync.yaml` | LIBERO-Dynamic, sync hold (K = 10, 60.294 ms) | π₀.₅ |

The LIBERO-Dynamic configs run `pi0_realtime.py`: the same OpenPI policy executed as action chunks under a frozen
inference latency (`ChunkControlServer`, sync episodes only); `--arg latency_s=...` sweeps the latency.
