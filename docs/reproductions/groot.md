# Isaac-GR00T — Reproduction Report

NVIDIA's generalist robot foundation model. [GitHub](https://github.com/NVIDIA/Isaac-GR00T) |
[Paper](https://arxiv.org/abs/2503.14734) | 2B params.

## Results Summary

| Benchmark | Reproduced | Reported | Verdict |
|-----------|:----------:|:--------:|:-------:|
| LIBERO | **94.9%** | 97.0% | Approximate (-2.1pp) |
| SimplerEnv WidowX | **29.6%** | 57.1%* | Partial (eggplant gap) |
| SimplerEnv Google Robot | **70.8%** | 67.7%** | Reproduced (above reported) |

\* 4-task subset avg. Full 7-task avg = 62.1%.
\** 6-task set.

### LIBERO

| | |
|---|---|
| **Checkpoint** | `0xAnkitSingh/GR00T-N1.6-LIBERO` (community) |
| **Server config** | [`configs/model_servers/groot/libero.yaml`](../../configs/model_servers/groot/libero.yaml) |
| **Benchmark config** | [`configs/benchmarks/libero/all.yaml`](../../configs/benchmarks/libero/all.yaml) |
| **Results** | [`data/groot-libero/`](data/groot-libero/) |

| Suite | Reproduced | Reported |
|-------|:----------:|:--------:|
| Spatial | 96.6% | 97.65% |
| Object | 98.4% | 98.45% |
| Goal | 96.8% | 97.50% |
| Long | 87.8% | 94.35% |
| **Average** | **94.9%** | **97.0%** |

-2.1pp gap likely due to community checkpoint vs official NVIDIA fine-tuning.

### SimplerEnv — WidowX VM

| | |
|---|---|
| **Checkpoint** | `nvidia/GR00T-N1.6-bridge` (official NVIDIA) |
| **Server config** | [`configs/model_servers/groot/simpler_widowx.yaml`](../../configs/model_servers/groot/simpler_widowx.yaml) |
| **Benchmark config** | [`configs/benchmarks/simpler/widowx_vm_groot.yaml`](../../configs/benchmarks/simpler/widowx_vm_groot.yaml) |
| **Docker image** | `simpler-groot` (base simpler + eef_pos patch) |
| **Results** | [`data/groot-simpler-widowx/`](data/groot-simpler-widowx/) (partial) |

200 episodes per task. `chunk_size: 1`, `max_episode_steps: 300`.

| Task | Reproduced (200eps) | Reported (200eps) |
|------|:-------------------:|:-----------------:|
| Stack | 2.0% | 5.5% |
| Carrot | 54.5% | 65.5% |
| Spoon | 54.0% | 64.5% |
| Eggplant | 8.0% | 93% |
| **Average** | **29.6%** | **57.1%** |

Stack matches (2% vs 5.5%). Carrot/Spoon have ~10pp gap. Eggplant has a known
issue: `deterministic_episodes=False` (random object placement) produces very
low success (8%). With `deterministic_episodes=True`, eggplant reaches 50%.
The remaining gap to 93% and the carrot/spoon ~10pp gap may be due to
differences between our official SimplerEnv and NVIDIA's internal fork.

State input verified identical to reference WidowXBridgeEnv (diff < 1e-15).

### SimplerEnv — Google Robot

| | |
|---|---|
| **Checkpoint** | `nvidia/GR00T-N1.6-fractal` (official NVIDIA) |
| **Server config** | [`configs/model_servers/groot/simpler_google_robot.yaml`](../../configs/model_servers/groot/simpler_google_robot.yaml) |
| **Benchmark config** | [`configs/benchmarks/simpler/google_robot_vm.yaml`](../../configs/benchmarks/simpler/google_robot_vm.yaml) |
| **Docker image** | `simpler-groot` (base simpler + eef_pos patch) |
| **Results** | [`data/groot-simpler-google/`](data/groot-simpler-google/) |

24 episodes per task (reference uses 200). `chunk_size: 1`, `max_episode_steps: 300`.
Sticky gripper (15-step repeat) for Google Robot. Images are resized to 256 × 320 (height × width), matching
[NVIDIA's GoogleFractalEnv](https://github.com/NVIDIA/Isaac-GR00T/blob/ead52833afbbf4243f8cd5e7664f48a94de03b19/gr00t/eval/sim/SimplerEnv/simpler_env.py#L228).

| Task | Reproduced (24eps) | 256 × 256 input (24eps) | Reported (200eps) |
|------|:------------------:|:-----------------------:|:-----------------:|
| pick_coke_can | 70.8% | 100% | 97.5% |
| pick_object | 83.3% | 95.8% | 87% |
| move_near | 91.7% | 54.2% | 75.5% |
| open_drawer | 79.2% | 4.2% | 44% |
| close_drawer | 100% | 100% | 87.5% |
| place_in_closed_drawer | 0% | 0% | 14.5% |
| **Average** | **70.8%** | **59.0%** | **67.7%** |

The square 256 × 256 input that earlier configs used scores 11.8 points lower on average; open_drawer
fails almost always with it. place_in_closed_drawer stays at 0% with either input.
The drawer tasks use SAPIEN's ray-tracing shader and need GPU rendering with OptiX.

State input verified identical to reference GoogleFractalEnv (diff = 0.0).

### RoboCasa365

| | |
|---|---|
| **Checkpoint** | `robocasa/robocasa365_checkpoints`, `gr00t_n1-5/multitask_learning/checkpoint-120000` |
| **Server config** | [`configs/model_servers/groot/robocasa365.yaml`](../../configs/model_servers/groot/robocasa365.yaml) |
| **Benchmark config** | [`configs/benchmarks/robocasa365/eval.yaml`](../../configs/benchmarks/robocasa365/eval.yaml) |
| **Results** | [`data/groot-robocasa365/`](data/groot-robocasa365/) |

50 target tasks × 50 episodes in pretrain kitchens, RoboCasa 1.0.1 horizons. Ours / [leaderboard](https://robocasa.ai/leaderboard.html)
(re-evaluated with the 1.0.1 horizons): Atomic-Seen 49.3 / 50.7, Composite-Seen 14.8 / 14.8, Composite-Unseen 4.1 / 2.7,
**overall 23.8 / 23.9**.

## Configuration Notes

- N1 paper, N1.5, N1.6 differ significantly. All numbers are **N1.6**.
- `Gr00tPolicy` handles normalization, tokenization, and action decoding internally.
- `embodiment_tag` per benchmark: `LIBERO_PANDA`, `OXE_WIDOWX`, `OXE_GOOGLE`.
- `chunk_size=1` for SimplerEnv (reference `--n_action_steps 1`), `chunk_size=16` for LIBERO.
- `invert_gripper=True` for LIBERO, `False` for SimplerEnv.
- SimplerEnv requires eef_pos Docker patch (`Dockerfile.simpler_groot`):
  - WidowX: `ee_gripper_link` + bridge rotation + joint-limit gripper closedness
  - Google Robot: `link_gripper_tcp` + quaternion wxyz→xyzw reorder + gripper closedness
- Google Robot uses sticky gripper (15-step repeat) and relative gripper actions.
- WidowX uses binary gripper (>0.5 → open).
