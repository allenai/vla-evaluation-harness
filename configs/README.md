# Evaluation Configs

Quick reference for running evaluations. For reproduction scores, see [docs/benchmarks.md](../docs/benchmarks.md).

## Quick Start

```bash
# 1. Start a model server (terminal 1)
vla-eval serve --config configs/model_servers/xvla/libero.yaml

# 2. Run an evaluation (terminal 2)
vla-eval run --config configs/benchmarks/libero/all.yaml
```

## Benchmarks

See [docs/benchmarks.md](../docs/benchmarks.md) for every benchmark, its support tier and its configs.

## Model Servers

Model names link to their server config directory. For reproduction scores, see [docs/benchmarks.md](../docs/benchmarks.md).

| Model | | Paper | Codebase | Supported Benchmarks | Reproduction |
|-------|:--:|:-----:|----------|---------------------|:------------:|
| [OpenVLA](model_servers/openvla/) | ![✓](https://img.shields.io/badge/✓-8B5CF6) | [2406.09246](https://arxiv.org/abs/2406.09246) | [openvla/openvla](https://github.com/openvla/openvla) | [LIBERO](model_servers/openvla/libero_spatial.yaml), [SimplerEnv GR](model_servers/openvla/simpler_google_robot.yaml) | [report](../docs/reproductions/openvla.md) |
| [π₀ / π₀-FAST](model_servers/pi0/) | ![✓](https://img.shields.io/badge/✓-8B5CF6) | [2410.24164](https://arxiv.org/abs/2410.24164) | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | [LIBERO](model_servers/pi0/libero.yaml) | [report](../docs/reproductions/openpi.md) |
| [GR00T N1.6](model_servers/groot/) | ![✓](https://img.shields.io/badge/✓-8B5CF6) | [2503.14734](https://arxiv.org/abs/2503.14734) | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | [LIBERO](model_servers/groot/libero.yaml), [SimplerEnv](model_servers/groot/simpler_widowx.yaml) | [report](../docs/reproductions/groot.md) |
| [OFT](model_servers/oft/) | ![✓](https://img.shields.io/badge/✓-8B5CF6) | [2502.19645](https://arxiv.org/abs/2502.19645) | [moojink/openvla-oft](https://github.com/moojink/openvla-oft) | [LIBERO](model_servers/oft/libero_spatial.yaml) | [report](../docs/reproductions/oft.md) |
| [X-VLA](model_servers/xvla/) | ![✓](https://img.shields.io/badge/✓-8B5CF6) | [2510.10274](https://arxiv.org/abs/2510.10274) | [2toinf/X-VLA](https://github.com/2toinf/X-VLA) | [LIBERO](model_servers/xvla/libero.yaml), [CALVIN](model_servers/xvla/calvin.yaml), [SimplerEnv](model_servers/xvla/simpler_widowx.yaml), [RoboTwin](model_servers/xvla/robotwin.yaml) | [report](../docs/reproductions/xvla.md) |
| [CogACT](model_servers/cogact/) | ![◇](https://img.shields.io/badge/◇-blue) | [2411.19650](https://arxiv.org/abs/2411.19650) | [microsoft/CogACT](https://github.com/microsoft/CogACT) | [SimplerEnv](model_servers/cogact/cogact.yaml) | — |
| [VLANeXt](model_servers/vlanext/) | ![✓](https://img.shields.io/badge/✓-8B5CF6) | [2602.18532](https://arxiv.org/abs/2602.18532) | [DravenALG/VLANeXt](https://github.com/DravenALG/VLANeXt) | [LIBERO](model_servers/vlanext/libero_spatial.yaml) | [PR #34](https://github.com/allenai/vla-evaluation-harness/pull/34) |
| [DB-CogACT](model_servers/db_cogact/) | ![✓](https://img.shields.io/badge/✓-8B5CF6) | [2510.23511](https://arxiv.org/abs/2510.23511) | [Dexmal/dexbotic](https://github.com/Dexmal/dexbotic) | [LIBERO](model_servers/db_cogact/libero.yaml), [CALVIN](model_servers/db_cogact/calvin.yaml), [SimplerEnv](model_servers/db_cogact/simpler.yaml), [RoboTwin](model_servers/db_cogact/robotwin2.yaml), [ManiSkill2](model_servers/db_cogact/maniskill2.yaml) | [report](../docs/reproductions/dexbotic.md) |
| [starVLA](model_servers/starvla/) | ![✓](https://img.shields.io/badge/✓-8B5CF6) | [2604.05014](https://arxiv.org/abs/2604.05014) | [starVLA/starVLA](https://github.com/starVLA/starVLA) | [LIBERO](model_servers/starvla/libero_qwen3_oft.yaml), [SimplerEnv](model_servers/starvla/groot_simpler.yaml) | [report](../docs/reproductions/starvla.md) |
| [RTC](model_servers/rtc/) | ![◇](https://img.shields.io/badge/◇-blue) | [2506.07339](https://arxiv.org/abs/2506.07339) | [Physical-Intelligence/rtc](https://github.com/Physical-Intelligence/real-time-chunking-kinetix) | [Kinetix](model_servers/rtc/rtc.yaml) | [report](../docs/reproductions/rtc.md) |
| [MolmoBot](model_servers/molmobot/) | ![✓](https://img.shields.io/badge/✓-8B5CF6) | [2603.16861](https://arxiv.org/abs/2603.16861) | [allenai/MolmoBot](https://github.com/allenai/MolmoBot) | [MolmoSpaces](model_servers/molmobot/droid.yaml) | [report](../docs/reproductions/molmobot.md) |
| [MME-VLA](model_servers/mme_vla/) | ![✓](https://img.shields.io/badge/✓-8B5CF6) | [2603.04639](https://arxiv.org/abs/2603.04639) | [RoboMME/robomme_policy_learning](https://github.com/RoboMME/robomme_policy_learning) | [RoboMME](model_servers/mme_vla/pi05_baseline.yaml) | [report](../docs/reproductions/robomme.md) |
| [π₀.₅ (RoboDojo)](model_servers/robodojo_pi05/) | ![◇](https://img.shields.io/badge/◇-blue) | [2607.04434](https://arxiv.org/abs/2607.04434) | [XPolicyLab/XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) | [RoboDojo](model_servers/robodojo_pi05/pi05.yaml) | [report](../docs/reproductions/robodojo.md) |
| [DuoRT](model_servers/duort/) | ![◇](https://img.shields.io/badge/◇-blue) | [Zenodo](https://doi.org/10.5281/zenodo.24944506) | [duort-project/duort](https://github.com/duort-project/duort) | [LIBERO (π₀.₅)](model_servers/duort/pi05_libero.yaml), [LIBERO (SmolVLA)](model_servers/duort/smolvla_libero.yaml), [LIBERO (MolmoAct2)](model_servers/duort/molmoact2_libero.yaml), [LIBERO (GR00T N1.7)](model_servers/duort/groot_n17_libero.yaml) | — |

<sub>![✓](https://img.shields.io/badge/✓-8B5CF6) [reproduced](../docs/reproductions/) · ![◇](https://img.shields.io/badge/◇-blue) integrated, awaiting first reproduction</sub>

## Config Schemas

### Benchmark configs (`benchmarks/<name>/*.yaml`)

Used by `vla-eval run`.

```yaml
server:
  url: "ws://localhost:8000"
docker:
  image: ghcr.io/allenai/vla-evaluation-harness/<name>:latest
output_dir: "./results"
render: gpu                  # optional: gpu (default) | cpu — see --render
benchmarks:
  - benchmark: "vla_eval.benchmarks.<name>.benchmark:ClassName"
    episodes_per_task: 50
    params: { ... }
```

`render` is run-level rather than per entry: the renderer binds at the first simulator
import. `cpu` software-renders and starts the container with no GPU attached; benchmarks
that don't declare CPU support are rejected before the run starts. See
[Render Backends](../docs/render-backends.md).

### Server configs (`model_servers/<name>/*.yaml`)

Used by `vla-eval serve`.

```yaml
extends: _base.yaml          # optional inheritance
script: "src/vla_eval/model_servers/mymodel.py"
args:
  model_path: org/model-name
  chunk_size: 16
```

The `extends` mechanism deep-merges `args` from a base file; `script` is inherited if omitted. Model servers declare their observation requirements via the HELLO handshake, so the benchmark is auto-configured without manual flags.
