# Cosmos Policy — Reproduction Report

Video-diffusion policy fine-tuned from Cosmos-Predict2-2B. [GitHub](https://github.com/NVlabs/cosmos-policy) |
[Paper](https://arxiv.org/abs/2601.16163)

## Results Summary

| Benchmark | Reproduced | Reported | Verdict |
|-----------|:----------:|:--------:|:-------:|
| RoboCasa (24 atomic tasks) | **66.2%** | 67.1% | Reproduced (within the 95% CI, ±2.7 pp) |

### RoboCasa

| | |
|---|---|
| **Checkpoint** | `nvidia/Cosmos-Policy-RoboCasa-Predict2-2B` (official, 50 demos per task) |
| **Server config** | [`configs/model_servers/cosmos_policy/robocasa.yaml`](../../configs/model_servers/cosmos_policy/robocasa.yaml) |
| **Benchmark config** | [`configs/benchmarks/robocasa/cosmos_policy.yaml`](../../configs/benchmarks/robocasa/cosmos_policy.yaml) |
| **Results** | [`data/cosmos-robocasa/`](data/cosmos-robocasa/) |

24 tasks × 50 episodes, policy sampling seed 195, as `cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py`: left, right
and wrist cameras at 224 px, world-frame end-effector pose with gripper state, 10 zero actions after reset, scene
`(episode // 10) % 5` of the five evaluation layouts, object split B, 5 action denoising steps, 16 of each 32-action
chunk executed. Differences from the upstream evaluator:

- Scenes: as upstream for the 24 tasks (none excludes an evaluation layout); a task that excluded one would cycle
  through its remaining scenes.
- Initial states: upstream seeds each episode's environment with `195 × episode × 256` when it creates it; the adapter
  keeps one environment per task and leaves initial states unseeded (`seed: null`).
- Simulator: upstream runs `moojink/robocasa-cosmos-policy` (RoboCasa one commit before `v0.2`, plus a removed numpy
  version check) on robosuite 1.5.1 / MuJoCo 3.2.6; the `robocasa` image runs RoboCasa `v0.2` on robosuite 1.5.0.
- Controller: upstream loads a serialized controller config; the adapter uses RoboCasa's `create_env` defaults. Both
  pad the 7-D action to 12-D with a zero base; the last (mode) entry is −1 upstream and 0 here, and robosuite treats
  both as arm mode (base mode only when > 0). The reported 67.1% is the paper's mean over seeds 195 to 197; ours is seed 195 only.
In the first run 18 episodes (3 in each of 6 tasks) hit the then 30 s model-server timeout: an instruction missing
from the bundled T5 embeddings loaded the T5 encoder inside a query. The server now loads it at startup, and those 6
tasks were rerun in full; 19 of their episodes failed with an EGL error before they started and are left out.
Pooled 782 / 1,181 = 66.2%, task mean 66.3%.

Inference runs in a worker on cosmos-policy's own CPython 3.10 environment (its flash-attn and Transformer Engine
wheels are cp310 only); the server relays observations to it.
