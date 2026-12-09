---
smoke_config: smoke_test.yaml
---

# LIBERO-Dynamic

LIBERO tasks whose target objects keep moving while the robot acts, at three speeds; it measures how inference
latency and action-chunk execution hurt a policy. [Paper](https://arxiv.org/abs/2610.24579) |
[GitHub](https://github.com/renshaojie233/LIBERO-Dynamic) (MIT, inherited from LIBERO)

**Docker image:** `vla-eval/libero-dynamic:latest`, built locally with `docker/build.sh libero_dynamic` (community
tier, not published). The image pins LIBERO-Dynamic at `fd45961` and runs the authors' evaluation package
(`libero_dynamic_eval_supplement.zip`, checked by SHA-256) for the scene, motion physics and success check.

## Protocol

- **Items:** 40 LIBERO tasks (Spatial, Object, Goal, 10) × 3 motion families (`l1` linear, `l2` curvilinear,
  `l3` zigzag) × 5 reviewed trajectories = 600 per speed; speeds 0.03, 0.06 and 0.09 m/s (every `alpha_mps`).
  One task per item, named `{suite}_task{NN}__{level}__traj{NN}`, one episode each.
- **Setup:** LIBERO init state 0; the authors' reviewed-old-physics profile: 80 settle steps, platforms installed under
  the targets, 40 steps with platforms held, 10 zero-action warm-up steps, 40 zero-action steps with motion running.
  Targets move only through contact friction with an invisible platform updated every physics substep.
- **Clock:** 20 Hz control (`step_dt` 0.05 s), MuJoCo step 2 ms; at most 600 steps; the episode ends at the first
  success, the raw BDDL check. The physical diagnostics (`diagnostics_ok`) are reported separately and never filter
  success.
- **Observation:** agentview and wrist images 256×256, rotated 180°; state = eef position, eef axis-angle and two
  gripper joint positions (8-D); the task language.
- **Action:** 7-D delta EEF + gripper, applied without gripper discretization. Two optional keys carry the
  execution policy's effect on the world: `wait_s` advances the world that long with the arm held before the action
  (sync inference latency as continuous physics time), and `hold_robot` restores the robot and gripper joints around
  the step (an empty action queue: the arm stays still while objects move).

## Where timing lives

Latency and chunk scheduling are model properties, so they live on the model server. The benchmark is a sim-time
world with two physical primitives (`wait_s`, `hold_robot`); the runner is the ordinary sync runner, one observation
and one action per 50 ms step. `ChunkControlServer` (`src/vla_eval/model_servers/chunk_control.py`) answers each
observation from an action queue under a frozen per-model latency: in a sync episode observation `k` is the sim
instant `k * step_dt`, a chunk requested at `k` is usable at `k + ceil(latency * 20)`, and model calls take no sim
time, so scores do not depend on the GPU or on server load. Sync hold sends `wait_s = latency` with each new chunk;
async and RTC send the last action with `hold_robot` while the queue is empty. Any other server (no `wait_s`, no
`hold_robot`) is evaluated at zero latency.

## Configs

| File | Description | Tasks | Episodes/task |
|------|-------------|:-----:|:-------------:|
| `all.yaml` | All three speeds | 3 × 600 | 1 |
| `speed_003.yaml` / `speed_006.yaml` / `speed_009.yaml` | One speed | 600 | 1 |
| `smoke_test.yaml` | 2 items at 0.06 m/s | 2 | 1 |

Model server: [`pi0/libero_dynamic_async.yaml`](../../model_servers/pi0/libero_dynamic_async.yaml) (π₀.₅, async
queue, K = 4, 60.294 ms), [`pi0/libero_dynamic_sync.yaml`](../../model_servers/pi0/libero_dynamic_sync.yaml).

```bash
vla-eval serve -c configs/model_servers/pi0/libero_dynamic_async.yaml
vla-eval run -c configs/benchmarks/libero_dynamic/all.yaml
```

π₀.₅ (async, K = 4, 60.294 ms) scores 60.3% over the 1,800 episodes, against 59.3% for the authors' own evaluator on
the same setting and 57.8% in the paper: [reproduction report](../../../docs/reproductions/libero_dynamic.md).

Run one environment per process (shards): several EGL contexts in one process fail on some drivers. When the model
server shares the GPU, set `XLA_PYTHON_CLIENT_PREALLOCATE=false` so rendering keeps framebuffer memory.
