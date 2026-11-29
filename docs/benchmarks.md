# Benchmarks

Every benchmark runs in its own Docker image, `ghcr.io/allenai/vla-evaluation-harness/<image>`.
Names link to the configs; each config README has the run details.

Tiers set what each release maintains:

- **1-tier**: published every release; upstream tracked, protocol fixes and reproductions first.
- **2-tier**: published every release after a smoke test.
- **Community**: Dockerfile only; build with `docker/build.sh <name>`. Published images stop at 0.10.0.

🔒 Licence-gated (NVIDIA Isaac Sim EULA): build locally with `--accept-license <name>`; never published.
Reproduced: status of our best reproduction in [docs/reproductions](reproductions/) (✅ within CI, 🟡 ≤5 pp off,
🔧 in progress).

## 1-tier

| Benchmark | Evaluates | Simulator | Shipped configs | Paper | Image | Reproduced |
|---|---|---|---|---|---|:--:|
| [LIBERO](../configs/benchmarks/libero/) | Language-conditioned tabletop manipulation, 4 suites (Spatial, Object, Goal, Long) | MuJoCo | 40 tasks × 50 | [2306.03310](https://arxiv.org/abs/2306.03310) | `libero` | ✅ |
| [LIBERO-Pro](../configs/benchmarks/libero_pro/) | LIBERO under perturbed objects, initial states, instructions and environments, to separate skill from memorization | MuJoCo | 10 × 50 | [2510.03827](https://arxiv.org/abs/2510.03827) | `libero-pro` | |
| [LIBERO-Plus](../configs/benchmarks/libero_plus/) | LIBERO robustness across 7 perturbation dimensions (layout, camera, initial state, language, light, texture, noise) | MuJoCo | 40 × 50 | [2510.13626](https://arxiv.org/abs/2510.13626) | `libero-plus` | |
| [RoboCasa](../configs/benchmarks/robocasa/) | Kitchen manipulation, 24 atomic tasks (RoboCasa `v0.2`) | MuJoCo | 24 × 50 | [2406.02523](https://arxiv.org/abs/2406.02523) | `robocasa` | |
| [RoboCasa365](../configs/benchmarks/robocasa365/) | Household mobile manipulation, the official 50-task multi-task protocol | MuJoCo | 50 × 50 | [2603.04356](https://arxiv.org/abs/2603.04356) | `robocasa365` | |
| [RoboTwin 2.0](../configs/benchmarks/robotwin/) | Dual-arm manipulation, 50 tasks, Easy (clean) and Hard (randomized) | SAPIEN 3 | 50 × 100 | [2506.18088](https://arxiv.org/abs/2506.18088) | `robotwin` | 🟡 |
| [RoboDojo](../configs/benchmarks/robodojo/) | Bimanual dual ARX-X5, 42 tasks across 5 capability dimensions | Isaac Lab | 42 tasks | [2607.04434](https://arxiv.org/abs/2607.04434) | `robodojo` 🔒 | 🔧 |

## 2-tier

| Benchmark | Evaluates | Simulator | Shipped configs | Paper | Image | Reproduced |
|---|---|---|---|---|---|:--:|
| [SimplerEnv](../configs/benchmarks/simpler/) | Real-to-sim evaluation that tracks real-robot results, WidowX (Bridge) and Google Robot | SAPIEN 2 | 4 × 24 (WidowX) | [2405.05941](https://arxiv.org/abs/2405.05941) | `simpler` (+ `simpler-groot`, `simpler-xvla`) | ✅ |
| [CALVIN](../configs/benchmarks/calvin/) | Long-horizon language-conditioned chains of 5 subtasks, ABC→D | PyBullet | 1000 sequences | [2112.03227](https://arxiv.org/abs/2112.03227) | `calvin` | ✅ |
| [RoboMME](../configs/benchmarks/robomme/) | Memory: counting, object permanence, reference and imitation suites | SAPIEN 3 | 4 suites | [2603.04639](https://arxiv.org/abs/2603.04639) | `robomme` | ✅ |
| [VLABench](../configs/benchmarks/vlabench/) | Language-conditioned manipulation with long-horizon reasoning | MuJoCo (dm_control) | 100 × 20 | [2412.18194](https://arxiv.org/abs/2412.18194) | `vlabench` | |
| [MolmoSpaces-Bench](../configs/benchmarks/molmospaces/) | Generalization across diverse scenes and objects (ProcTHOR-Objaverse pick-and-place) | MuJoCo | 200 episodes | [2602.11337](https://arxiv.org/abs/2602.11337) | `molmospaces` | ✅ |

## Community

| Benchmark | Evaluates | Simulator | Shipped configs | Paper | Image |
|---|---|---|---|---|---|
| [LIBERO-Mem](../configs/benchmarks/libero_mem/) | LIBERO tasks that need episodic memory | MuJoCo | 10 × 50 | [GitHub](https://github.com/libero-mem/libero-mem) | `libero-mem` |
| [RoboCerebra](../configs/benchmarks/robocerebra/) | Long-horizon manipulation that needs planning (System 2) | MuJoCo | 5 × 50 | [2506.06677](https://arxiv.org/abs/2506.06677) | `robocerebra` |
| [MIKASA-Robo](../configs/benchmarks/mikasa/) | Memory-dependent tabletop manipulation | SAPIEN 3 | 12 × 50 | [2502.10550](https://arxiv.org/abs/2502.10550) | `mikasa-robo` |
| [ManiSkill2](../configs/benchmarks/maniskill2/) | Generalizable manipulation skills | SAPIEN 2 | 20 × 100 | [2302.04659](https://arxiv.org/abs/2302.04659) | `maniskill2` |
| [DuoBench](../configs/benchmarks/duobench/) | Bimanual coordination on a Franka FR3 Duo, 11 tasks | MuJoCo | 11 × 100 | [2606.11901](https://arxiv.org/abs/2606.11901) | `duobench` |
| [Kinetix](../configs/benchmarks/kinetix/) | 2D physics control, the 12 levels of the RTC paper | JAX | 12 × 2048 | [2410.23208](https://arxiv.org/abs/2410.23208) | `kinetix` |
| [LADDER](../configs/benchmarks/ladder/) | Long horizon at fixed scenes, 1 to 10 subgoals, 145 tasks in 3 suites | SAPIEN 3, Genesis, Isaac Lab | 3 suites | [2610.18053](https://arxiv.org/abs/2610.18053) | `ladder-simpler`, `ladder-robot-arena`, `ladder-robolab` 🔒 |
| [BEHAVIOR-1K](../configs/benchmarks/behavior1k/) | Household activities, BEHAVIOR Challenge 2026 protocol | OmniGibson (Isaac Sim) | 100 tasks | [2403.09227](https://arxiv.org/abs/2403.09227) | `behavior1k` 🔒 |
| [OCBench](../configs/benchmarks/ocbench/) | 28 MuJoCo Warp tasks stepped as one vector of worlds | MuJoCo Warp | 28 × 500 | [2610.07056](https://arxiv.org/abs/2610.07056) | none (`pip install ocbench`) |
