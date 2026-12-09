# Benchmarks

Every benchmark integrated in vla-eval, its support tier, and how far our scores reproduce published ones.
Each benchmark runs in its own Docker image, `ghcr.io/allenai/vla-evaluation-harness/<image>`; config READMEs
have the run details. `docker/build.sh` takes the image name with `-` written `_` (`libero_mem` for `libero-mem`).

Tiers set what each release maintains:

- **1-tier**: published every release; upstream tracked, protocol fixes and reproductions first.
- **2-tier**: published every release after a smoke test.
- **Community**: Dockerfile only; `docker/build.sh <name>` builds `vla-eval/<image>:latest`, which the configs name. Images up to 0.10.0 remain on ghcr.io but no config points to them.

🔒 Licence-gated (NVIDIA Isaac Sim EULA): build locally with `--accept-license <name>`; never published.

**Reproduction status**, overall score against the reported one: ✅ within our 95% CI · ↑ above it · 🟡 below it ·
🔧 in progress. For success rates the CI is ±1.96·√(p(1−p)/n) on our rate p and episode count n (±1.9 pp at 95%
over 500 episodes); for CALVIN it is the same on the sequence-level chain length. Task-level gaps are in the footnotes. Ours / reported; the reported score links to its
checkpoint. Per-codebase details, raw results and pitfalls are in [reproductions/](reproductions/README.md).

## Overview

| Tier | Benchmark | Evaluates | Simulator | Paper | Image | Reproduced |
|---|---|---|---|---|---|:--:|
| 1 | [LIBERO](#libero) | Language-conditioned tabletop manipulation, 4 suites | MuJoCo | [2306.03310](https://arxiv.org/abs/2306.03310) | `libero` | ✅ |
| 1 | [LIBERO-Pro](#libero-pro) | LIBERO under perturbations, separating skill from memorization | MuJoCo | [2510.03827](https://arxiv.org/abs/2510.03827) | `libero-pro` | ✅ |
| 1 | [LIBERO-Plus](#libero-plus) | LIBERO robustness across 7 perturbation dimensions | MuJoCo | [2510.13626](https://arxiv.org/abs/2510.13626) | `libero-plus` | ✅ |
| 1 | [RoboCasa](#robocasa) | Kitchen manipulation, 24 atomic tasks | MuJoCo | [2406.02523](https://arxiv.org/abs/2406.02523) | `robocasa` | ✅ |
| 1 | [RoboCasa365](#robocasa365) | Household mobile manipulation, 50-task multi-task protocol | MuJoCo | [2603.04356](https://arxiv.org/abs/2603.04356) | `robocasa365` | ✅ |
| 1 | [RoboTwin 2.0](#robotwin-20) | Dual-arm manipulation, 50 tasks, Easy and Hard | SAPIEN 3 | [2506.18088](https://arxiv.org/abs/2506.18088) | `robotwin` | ✅ |
| 1 | [RoboDojo](#robodojo) | Bimanual dual ARX-X5, 42 tasks across 5 capability dimensions | Isaac Lab | [2607.04434](https://arxiv.org/abs/2607.04434) | `robodojo` 🔒 | ✅ |
| 2 | [SimplerEnv](#simplerenv) | Real-to-sim evaluation, WidowX (Bridge) and Google Robot | SAPIEN 2 | [2405.05941](https://arxiv.org/abs/2405.05941) | `simpler` | ✅ |
| 2 | [CALVIN](#calvin) | Long-horizon chains of 5 language-conditioned subtasks | PyBullet | [2112.03227](https://arxiv.org/abs/2112.03227) | `calvin` | ✅ |
| 2 | [RoboMME](#robomme) | Memory: counting, permanence, reference, imitation | SAPIEN 3 | [2603.04639](https://arxiv.org/abs/2603.04639) | `robomme` | ✅ |
| 2 | [MolmoSpaces-Bench](#molmospaces-bench) | Manipulation across diverse scenes and objects | MuJoCo | [2602.11337](https://arxiv.org/abs/2602.11337) | `molmospaces` | ✅ |
| C | [LIBERO-Mem](../configs/benchmarks/libero_mem/) | LIBERO tasks that need episodic memory | MuJoCo | [GitHub](https://github.com/libero-mem/libero-mem) | `libero-mem` | |
| C | [RoboCerebra](../configs/benchmarks/robocerebra/) | Long-horizon manipulation that needs planning | MuJoCo | [2506.06677](https://arxiv.org/abs/2506.06677) | `robocerebra` | |
| C | [MIKASA-Robo](../configs/benchmarks/mikasa/) | Memory-dependent tabletop manipulation | SAPIEN 3 | [2502.10550](https://arxiv.org/abs/2502.10550) | `mikasa-robo` | |
| C | [ManiSkill2](../configs/benchmarks/maniskill2/) | Generalizable manipulation skills | SAPIEN 2 | [2302.04659](https://arxiv.org/abs/2302.04659) | `maniskill2` | |
| C | [VLABench](../configs/benchmarks/vlabench/) | Language-conditioned manipulation with long-horizon reasoning | MuJoCo (dm_control) | [2412.18194](https://arxiv.org/abs/2412.18194) | `vlabench` | |
| C | [DuoBench](../configs/benchmarks/duobench/) | Bimanual coordination on a Franka FR3 Duo, 11 tasks | MuJoCo | [2606.11901](https://arxiv.org/abs/2606.11901) | `duobench` | |
| C | [LIBERO-Dynamic](#libero-dynamic) | LIBERO with moving targets: inference latency and action-chunk execution at 3 speeds | MuJoCo | [2610.24579](https://arxiv.org/abs/2610.24579) | `libero-dynamic` | ✅ |
| C | [Kinetix](#kinetix) | 2D physics control, the 12 levels of the RTC paper | JAX | [2410.23208](https://arxiv.org/abs/2410.23208) | `kinetix` | ↑ |
| C | [LADDER](../configs/benchmarks/ladder/) | Long horizon at fixed scenes, 1 to 10 subgoals, 3 suites | SAPIEN 3, Genesis, Isaac Lab | [2610.18053](https://arxiv.org/abs/2610.18053) | `ladder-simpler`, `ladder-robot-arena`, `ladder-robolab` 🔒 | |
| C | [BEHAVIOR-1K](../configs/benchmarks/behavior1k/) | Household activities, BEHAVIOR Challenge 2026 protocol | OmniGibson (Isaac Sim) | [2403.09227](https://arxiv.org/abs/2403.09227) | `behavior1k` 🔒 | |
| C | [OCBench](../configs/benchmarks/ocbench/) | 28 MuJoCo Warp tasks stepped as one vector of worlds | MuJoCo Warp | [2610.07056](https://arxiv.org/abs/2610.07056) | none (`pip install "ocbench[mjwarp]"`, CUDA GPU) | |

## 1-tier

### LIBERO

[Configs](../configs/benchmarks/libero/): 4 suites × 10 tasks × 50 episodes. Scores are 4-suite averages unless a
suite is named; single-suite scores are not comparable with them.

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| OpenVLA | [openvla/openvla](https://github.com/openvla/openvla) | **76.2%** / [76.5%](https://huggingface.co/openvla/openvla-7b) | ✅ | [openvla.md](reproductions/openvla.md) |
| π₀.₅ | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | **97.7%** / [96.9%](https://huggingface.co/collections/physical-intelligence/openpi-6752e26cfc04d5f5013709ef) | ✅ | [openpi.md](reproductions/openpi.md) |
| OpenVLA-OFT | [moojink/openvla-oft](https://github.com/moojink/openvla-oft) | **96.7%** / [97.1%](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10) | ✅ | [oft.md](reproductions/oft.md) |
| X-VLA | [2toinf/X-VLA](https://github.com/2toinf/X-VLA) | **97.4%** / [98.1%](https://huggingface.co/2toINF/X-VLA-Libero) | ✅ | [xvla.md](reproductions/xvla.md) |
| DB-CogACT | [Dexmal/dexbotic](https://github.com/Dexmal/dexbotic) | **94.7%** / [94.9%](https://huggingface.co/Dexmal/libero-db-cogact) | ✅ | [dexbotic.md](reproductions/dexbotic.md) |
| VLANeXt | [DravenALG/VLANeXt](https://github.com/DravenALG/VLANeXt) | **96.9%** / [97.4%](https://huggingface.co/DravenALG/VLANeXt) ¹ | ✅ | [PR #34](https://github.com/allenai/vla-evaluation-harness/pull/34) |
| GR00T N1.6 | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | **94.9%** / [97.0%](https://huggingface.co/0xAnkitSingh/GR00T-N1.6-LIBERO) ² | 🟡 | [groot.md](reproductions/groot.md) |
| starVLA Qwen3-OFT | [starVLA/starVLA](https://github.com/starVLA/starVLA) | Spatial **96.8%** / [97.8%](https://huggingface.co/StarVLA/Qwen3-VL-OFT-LIBERO-4in1) ³ | ✅ | [starvla.md](reproductions/starvla.md) |
| π₀.₅ (LeRobot) | [huggingface/lerobot](https://github.com/huggingface/lerobot) | Object **100%** / [99.0%](https://huggingface.co/lerobot/pi05_libero_finetuned) ⁴ | ✅ | [lerobot.md](reproductions/lerobot.md) |
| GR00T N1.7 (LeRobot) | [huggingface/lerobot](https://github.com/huggingface/lerobot) | Object **99.0%** / [81%](https://huggingface.co/nvidia/gr00t17-lerobot-libero_object-640) ⁴ | ↑ | [lerobot.md](reproductions/lerobot.md) |
| MolmoAct2 (LeRobot) | [huggingface/lerobot](https://github.com/huggingface/lerobot) | Goal **97.0%** / [98.0%](https://huggingface.co/allenai/MolmoAct2-LIBERO) ⁴ | ✅ | [lerobot.md](reproductions/lerobot.md) |
| VLA-JEPA (LeRobot) | [huggingface/lerobot](https://github.com/huggingface/lerobot) | Long **96.0%** / [93.0%](https://huggingface.co/lerobot/VLA-JEPA-LIBERO) ⁴ | ✅ | [lerobot.md](reproductions/lerobot.md) |
| SmolVLA (LeRobot) | [huggingface/lerobot](https://github.com/huggingface/lerobot) | Spatial **85.4%** / – ⁵ | | [lerobot.md](reproductions/lerobot.md) |

¹ Paper per suite: Spatial 99.0, Object 99.2, Goal 96.6, Long 94.8; ours 98.2, 98.8, 97.0, 93.6 (upstream rev since
removed; the server now pins `d911e6b`).
² Community checkpoint, not official NVIDIA.
³ Spatial only (reported 97.8%); our 4-suite average is 96.6%.
⁴ Single suite, 10 tasks × 10 episodes.
⁵ `lerobot/smolvla_libero`, Spatial, 10 tasks × 50 episodes; no official score for this checkpoint (the paper's 90 is
another model). The community report [lerobot#4614](https://github.com/huggingface/lerobot/issues/4614) has 82.7% at a
280-step cap; ours at that cap is 85.8% (95% CI of the gap [−3.1, 10.5]). MuJoCo version and checkpoint revision are
not aligned, so this shows no detectable difference, not agreement.

### LIBERO-Pro

[Configs](../configs/benchmarks/libero_pro/): `perturbations.yaml`, 4 suites × object, position, language and task
perturbations × 10 tasks × 50 episodes. The language and task suites keep the original BDDL file names, so the
official runners send the original instruction; the adapter sends the BDDL instruction by default, as the maintainers
recommend ([LIBERO-PRO#14](https://github.com/Zxy-MLlab/LIBERO-PRO/issues/14)), and `instruction: filename` matches the
paper's leaderboard.

| Model | Codebase | Instruction | Ours / reported | Status | Details |
|---|---|---|---|:--:|---|
| π₀.₅ | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | File name | 16-cell mean **53.5%** / 53.3% ¹ | ✅ | [#235](https://github.com/allenai/vla-evaluation-harness/pull/235) |
| π₀.₅ | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | BDDL | Language **96.4%**, task **26.7%** / 96.2%, 25.8% ² | ✅ | [#235](https://github.com/allenai/vla-evaluation-harness/pull/235) |

¹ `pi05_libero`, 8,000 episodes. Per perturbation (mean of 4 suites): language 97.0, object 85.5, position 27.0, task
4.7; an independent re-evaluation ([LIBERO-PRO#27](https://github.com/Zxy-MLlab/LIBERO-PRO/issues/27)) got 96.4, 86.3,
27.0, 3.9. Neither matches the paper's per-cell figure (object on LIBERO-10: 66% against 92%).
² Means of 4 suites, against the BDDL-instruction measurements in LIBERO-PRO#27; all 8 cells are within the 95% CI.
All 16 cells: 59.6%; the LIBERO-10 language, position and task cells were rerun after EGL errors at env start on one node.

### LIBERO-Plus

[Configs](../configs/benchmarks/libero_plus/): 10,030 perturbed variants of the 4 suites, 1 episode each.

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| OpenVLA-OFT (4-in-1) | [moojink/openvla-oft](https://github.com/moojink/openvla-oft) | **68.5%** / [67.9%](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10) ¹ | ✅ | [oft.md](reproductions/oft.md) |

¹ The paper's OpenVLA-OFT_m (Table 2, total over all variants). Per suite: Spatial 74.6 / 75.4, Object 75.6 / 77.1,
Goal 59.1 / 56.2, LIBERO-10 65.3 / 63.9. Each suite uses its own `unnorm_key` (`oft/libero_joint_<suite>.yaml`).

### RoboCasa

[Configs](../configs/benchmarks/robocasa/): RoboCasa `v0.2`, 24 atomic tasks × 50 episodes.

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| Cosmos Policy | [NVlabs/cosmos-policy](https://github.com/NVlabs/cosmos-policy) | **66.2%** / [67.1%](https://huggingface.co/nvidia/Cosmos-Policy-RoboCasa-Predict2-2B) ¹ | ✅ | [cosmos_policy.md](reproductions/cosmos_policy.md) |

¹ `cosmos_policy.yaml` (Cosmos Policy's own evaluation inputs), one policy seed against the paper's 3-seed mean,
unseeded initial states (upstream seeds each episode); 782 / 1,181 scored episodes (task mean 66.3%), 19 lost to EGL
errors before they started.

### RoboCasa365

[Configs](../configs/benchmarks/robocasa365/): official multi-task protocol, 50 tasks × 50 episodes.

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| GR00T N1.5 | [robocasa-benchmark/Isaac-GR00T](https://github.com/robocasa-benchmark/Isaac-GR00T) | **23.8%** / [23.9%](https://robocasa.ai/leaderboard.html) ¹ | ✅ | [groot.md](reproductions/groot.md) |

¹ `robocasa/robocasa365_checkpoints` multi-task checkpoint, RoboCasa 1.0.1 horizons (the leaderboard's re-evaluation).
Atomic-Seen 49.3 / 50.7, Composite-Seen 14.8 / 14.8, Composite-Unseen 4.1 / 2.7.

### RoboTwin 2.0

[Configs](../configs/benchmarks/robotwin/): 50 tasks, Easy (`demo_clean`) and Hard (`demo_randomized`).

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| X-VLA | [2toinf/X-VLA](https://github.com/2toinf/X-VLA) | Easy **67.2%** / [67.15%](https://github.com/2toINF/X-VLA/issues/96) ¹ | ✅ | [xvla.md](reproductions/xvla.md) |

¹ RoboTwin `ea8b211`, Easy only, 50 tasks × 20 episodes (1,000) at the official client's 300-action cap, against a
third-party run of the released checkpoint with that client. The paper reports 70.0%; with RoboTwin's per-task step
limits we get 78.2% (at `c3ddfa8`), and neither horizon matches the paper task by task. Hard not evaluated.

### RoboDojo

[Configs](../configs/benchmarks/robodojo/): 42 tasks across 5 capability dimensions.

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| π₀.₅ | [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) | Score **10.79**, SR **6.79%** / [11.41, 6.91%](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) ¹ | ✅ | [robodojo.md](reproductions/robodojo.md) |

¹ Mean of the 5 dimension means, seed 0 against the paper's 3-seed mean (status on the success rate); all 42 tasks, 2,040 scored episodes of the
protocol's 2,100, and 127 unstable layouts skipped as upstream (`fill_egg_holder` ran out of stable layouts after 7;
`play_tic_tac_toe` stopped at 36 of 50).

## 2-tier

### SimplerEnv

[Configs](../configs/benchmarks/simpler/): WidowX visual matching (VM, 4 tasks × 24) and Google Robot VM and visual
aggregation (VA).

| Model | Codebase | Setting | Ours / reported | Status | Details |
|---|---|---|---|:--:|---|
| X-VLA | [2toinf/X-VLA](https://github.com/2toinf/X-VLA) | WidowX VM | **94.8%** / [95.8%](https://huggingface.co/2toINF/X-VLA-WidowX) | ✅ | [xvla.md](reproductions/xvla.md) |
| X-VLA | [2toinf/X-VLA](https://github.com/2toinf/X-VLA) | Google Robot VM | **100%** / [98.3%](https://huggingface.co/2toINF/X-VLA-Google-Robot) | ✅ | [xvla.md](reproductions/xvla.md) |
| X-VLA | [2toinf/X-VLA](https://github.com/2toinf/X-VLA) | Google Robot VA | **80.8%** / [84.0%](https://huggingface.co/2toINF/X-VLA-Google-Robot) ¹ | ✅ | [xvla.md](reproductions/xvla.md) |
| starVLA Q2.5-FAST | [starVLA/starVLA](https://github.com/starVLA/starVLA) | WidowX VM | **64.6%** / [58.6%](https://huggingface.co/StarVLA/Qwen-FAST-Bridge-RT-1) | ✅ | [starvla.md](reproductions/starvla.md) |
| starVLA Qwen3-GR00T | [starVLA/starVLA](https://github.com/starVLA/starVLA) | WidowX VM | **66.7%** / [65.3%](https://huggingface.co/StarVLA/Qwen3VL-GR00T-Bridge-RT-1) | ✅ | [starvla.md](reproductions/starvla.md) |
| DB-CogACT | [Dexmal/dexbotic](https://github.com/Dexmal/dexbotic) | WidowX VM | **63.5%** / [69.5%](https://huggingface.co/Dexmal/simpler-db-cogact) | ✅ | [dexbotic.md](reproductions/dexbotic.md) |
| GR00T N1.6 | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | Google Robot VM | **59.7%** / [67.7%](https://huggingface.co/nvidia/GR00T-N1.6-fractal) ² | ✅ | [groot.md](reproductions/groot.md) |
| GR00T N1.6 | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | WidowX VM | **29.6%** / [57.1%](https://huggingface.co/nvidia/GR00T-N1.6-bridge) | 🟡 | [groot.md](reproductions/groot.md) |

¹ Self-reported best rollout. Move Near, 10 variants × 60 episodes.
² 6 tasks × 24 episodes: within the CI overall, but `open_drawer` scores 0/24 against 44%.

### CALVIN

[Configs](../configs/benchmarks/calvin/): ABC→D, 1000 sequences of 5 subtasks; score is the average chain length.

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| X-VLA | [2toinf/X-VLA](https://github.com/2toinf/X-VLA) | **4.30** / [4.43](https://huggingface.co/2toINF/X-VLA-Calvin-ABC_D) ¹ | 🟡 | [xvla.md](reproductions/xvla.md) |
| DB-CogACT | [Dexmal/dexbotic](https://github.com/Dexmal/dexbotic) | **4.02** / [4.06](https://huggingface.co/Dexmal/calvin-db-cogact) | ✅ | [dexbotic.md](reproductions/dexbotic.md) |

¹ 95% CI of the mean chain length over 1,000 sequences: X-VLA 4.21 to 4.39 (excludes 4.43), DB-CogACT 3.92 to 4.12.

### RoboMME

[Configs](../configs/benchmarks/robomme/): 4 suites (Counting, Permanence, Reference, Imitation).

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| MME-VLA π₀.₅ | [RoboMME/robomme_policy_learning](https://github.com/RoboMME/robomme_policy_learning) | **25.5%** / [22.7%](https://huggingface.co/Yinpei/pi05_baseline) ¹ | ✅ | [robomme.md](reproductions/robomme.md) |

¹ Counting suite only (4 of 16 tasks); the full 4-suite evaluation is pending.

### MolmoSpaces-Bench

[Configs](../configs/benchmarks/molmospaces/): pick-and-place on ProcTHOR-Objaverse, 200 episodes.

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| MolmoBot (F=2) | [allenai/MolmoBot](https://github.com/allenai/MolmoBot) | **57.0%** / [57.7%](https://huggingface.co/allenai/MolmoBot-DROID) ¹ | ✅ | [molmobot.md](reproductions/molmobot.md) |

¹ Pick-and-place only (`FrankaPickandPlaceHardBench`, 200 episodes); other task types not reproduced.

## Community

### LIBERO-Dynamic

[Configs](../configs/benchmarks/libero_dynamic/): 40 tasks × 3 motion families × 5 trajectories at 0.03, 0.06 and
0.09 m/s (1,800 episodes).

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| π₀.₅ (async, K = 4, 60.294 ms) | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | **60.3%** / 57.8% (paper) ¹ | ✅ | [libero_dynamic.md](reproductions/libero_dynamic.md) |

¹ The authors' own evaluator, run by us on the same checkpoint and setting, gives 59.3%; per speed vla-eval is 67.7,
60.2 and 53.0% against its 65.2, 60.3 and 52.3%.

### Kinetix

[Configs](../configs/benchmarks/kinetix/): the 12 levels of the RTC paper.

| Model | Codebase | Ours / reported | Status | Details |
|---|---|---|:--:|---|
| RTC | [Physical-Intelligence/real-time-chunking-kinetix](https://github.com/Physical-Intelligence/real-time-chunking-kinetix) | **88.6%** / 84.3% (Fig. 5) ¹ | ↑ | [rtc.md](reproductions/rtc.md) |

¹ d = 2, s = 2, live at 10 Hz, 12 levels × 2048 rollouts; sync 88.2%. Kinetix v3 reads success differently from the
paper's Kinetix; the official script read the same way (f32 physics) gives 88.7% (84.7% with the paper's metric).
