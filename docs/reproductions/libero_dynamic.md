# LIBERO-Dynamic — Reproduction Report

LIBERO tasks whose targets keep moving; it measures what inference latency and action-chunk execution cost a policy.
[Paper](https://arxiv.org/abs/2610.24579) | [GitHub](https://github.com/renshaojie233/LIBERO-Dynamic) | π₀.₅ (`pi05_libero`,
OpenPI JAX), async queue, K = 4, frozen latency 60.294 ms.

## Results Summary

Success over all 1,800 episodes (600 items × 3 speeds), Wilson 95% CI. "Authors' evaluator" is our run of the authors'
own evaluation package on the same checkpoint and setting; the paper reports one number per cell.

| Group | vla-eval | Authors' evaluator, our run | Paper |
|---|---|---|---|
| All | **1085/1800 = 60.3%** [58.0, 62.5] | 1067/1800 = 59.3% [57.0, 61.5] | 1041/1800 = 57.8% |
| 0.03 m/s | **406/600 = 67.7%** [63.8, 71.3] | 391/600 = 65.2% [61.3, 68.9] | 389/600 = 64.8% |
| 0.06 m/s | **361/600 = 60.2%** [56.2, 64.0] | 362/600 = 60.3% [56.4, 64.2] | 345/600 = 57.5% |
| 0.09 m/s | **318/600 = 53.0%** [49.0, 57.0] | 314/600 = 52.3% [48.3, 56.3] | 307/600 = 51.2% |
| Linear | 401/600 = 66.8% | 384/600 = 64.0% | 376/600 = 62.7% |
| Curvilinear | 326/600 = 54.3% | 318/600 = 53.0% | 307/600 = 51.2% |
| Zigzag | 358/600 = 59.7% | 365/600 = 60.8% | 358/600 = 59.7% |

Differences against the authors' evaluator: +1.0 pp overall (two-proportion p = 0.54), +2.5 / −0.2 / +0.7 pp per
speed; against the paper +2.4 pp (p = 0.14). Every cell agrees within its 95% CI.

| | |
|---|---|
| **Checkpoint** | `gs://openpi-assets/checkpoints/pi05_libero` |
| **Server** | [`pi0_realtime.py`](../../src/vla_eval/model_servers/pi0_realtime.py) on [`ChunkControlServer`](../../src/vla_eval/model_servers/chunk_control.py) |
| **Server config** | [`configs/model_servers/pi0/libero_dynamic_async.yaml`](../../configs/model_servers/pi0/libero_dynamic_async.yaml) |
| **Benchmark configs** | [`configs/benchmarks/libero_dynamic/`](../../configs/benchmarks/libero_dynamic/) (`speed_003/006/009.yaml`) |
| **Results** | [`data/libero-dynamic/`](data/libero-dynamic/): per-item success and steps, the latency sweep |

**Same item, both runs.** The two runs agree on 1,372 of 1,800 items (76.2%; chance 51.9%, Cohen's κ = 0.51); of the
428 that differ, 223 succeed only in vla-eval and 205 only with the authors' evaluator (McNemar p = 0.41). The policy
samples flow-matching noise, so items cannot match one for one.

**Side metrics** (vla-eval / authors' evaluator): policy requests 324,479 / 329,389; mean control steps 362.2 / 367.7;
episodes passing the physical diagnostics 1,608 / 1,611; empty-queue steps after the first action 0 / 0 (every episode
holds the arm for exactly its first 2 steps).

## Protocol

The image runs the authors' evaluation package (`libero_dynamic_eval_supplement.zip` in the repo at `fd45961`, SHA-256
`50f534e9…`) for everything physical: item enumeration, the reviewed-old-physics setup (init state 0, 80 settle steps,
platform install, 40 held, 10 warm-up, 40 moving), platform motion every 2 ms substep, the held-arm latency advance,
the robot freeze, the BDDL success check and the diagnostics. MuJoCo 2.3.7 and robosuite 1.4.0 are the authors' pins.

Timing is split by what owns it:

- **Benchmark:** a sim-time world at 20 Hz (`step_dt` 0.05 s), with two physical primitives in the action:
  `wait_s` (advance the world with the arm held, for sync latency, not rounded to control steps) and `hold_robot`
  (restore the robot and gripper joints around the step: an empty queue).
- **Model server:** the execution policy. `ChunkControlServer` keeps the action queue on the episode's sim clock
  (observation `k` at `k · step_dt`); a chunk requested at `k` is usable from `k + ceil(latency · 20)`, model calls
  take no sim time, so wall-clock load (here 4 servers sharing one H100) cannot change a result. Async: request at
  `len(queue) ≤ ceil(0.5 K)`, drop the actions executed since the request, blend the overlap 0.3 old / 0.7 new,
  append. Sync hold: request on an empty queue and send `wait_s = latency` with the first action. Empty queue: zero
  (sync) or the last action (async, RTC), always with `hold_robot`.
- **Runner:** vla-eval's ordinary sync runner, one observation and one action per step.

## Fidelity checks

**Replay.** 60 episodes of the authors'-evaluator run (20 per speed, seeded random choice) were replayed open loop
from their step traces (executed action, freeze flag, sync latency per step) through `LIBERODynamicBenchmark`:

- the same replay through the authors' code alone, in the same image, gives bit-identical poses and outcomes in 60/60
  episodes: the adapter adds nothing to the world;
- against the traces, the first step agrees to 5 × 10⁻⁷ m (the traces round to 10⁻⁶); 21 episodes stay within 1 mm
  throughout, the rest diverge after a median 177 steps (at least 57), in contact-rich phases; 52/60 keep the
  outcome. The traces' 10⁻⁶ rounding and the image's Python 3.11 / numpy 1.24.4 (the authors': 3.10 / 1.22.4) are the
  candidate causes; a control in the authors' own environment did not run (its EGL contexts abort on our nodes).

**Unit tests** (`tests/test_chunk_control.py`) pin the schedules: K = 4 at 60 ms requests at steps 0, 4, 6, 8, … with
the arm held at steps 0 and 1 only; K = 6 blends the overlap; sync sends the exact latency once per chunk; RTC drops
the delay prefix and conditions on the left-over actions.

## Latency sweep (0.03 m/s, async, K = 4)

| Latency | D (steps) | Success | Mean steps | Held-arm steps per 1000, after the first action |
|---|:-:|---|:-:|:-:|
| 0 ms | 0 | 374/600 = 62.3% [58.4, 66.1] | 346.2 | 0 |
| 60.294 ms | 2 | 406/600 = 67.7% [63.8, 71.3] | 318.2 | 0 |
| 120 ms | 3 | 210/600 = 35.0% [31.3, 38.9] | 498.4 | 329 |
| 180 ms | 4 | 148/600 = 24.7% [21.4, 28.3] | 544.2 | 493 |
| 250 ms | 5 | 89/600 = 14.8% [12.2, 17.9] | 568.8 | 591 |

Above D = 2 the queue (K = 4, request at 2 left) runs dry every cycle, and the arm is held on those steps. At D = 2
the two queued actions are executed by the time a chunk lands, so nothing is blended; at 0 ms the chunk lands on its
own step and is blended with them, the likely cause of the 5.4 pp gap to 60 ms (p = 0.053). For a latency-free
reference, sync hold at 0 ms executes each chunk unblended.

## Cost

One H100 per speed (4 server processes, 24 single-environment shards of 2 CPUs): 82, 95 and 101 min of evaluation,
≈ 4.7 GPU-hours for the 1,800 episodes; recordings 450 MB. The four extra sweep points took 71 to 89 min each. The image is 5.5 GB unpacked (2.7 GB as SquashFS).
