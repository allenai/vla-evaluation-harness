# OpenVLA-OFT — Reproduction Report

OpenVLA with Optimized Fine-Tuning. [GitHub](https://github.com/moojink/openvla-oft) |
[Paper](https://arxiv.org/abs/2502.19645) | 7B params (OpenVLA + parallel decoding + action chunking).

## Results Summary

| Benchmark | Reproduced | Reported | Verdict |
|-----------|:----------:|:--------:|:-------:|
| LIBERO | **96.7%** | 97.1% | Reproduced |
| LIBERO-Plus | **68.5%** | 67.9% | Reproduced |

### LIBERO

| | |
|---|---|
| **Checkpoint** | `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` (joint, all 4 suites) |
| **Server configs** | [`configs/model_servers/oft/libero_joint_*.yaml`](../../configs/model_servers/oft/) |
| **Benchmark configs** | [`configs/benchmarks/libero/spatial.yaml`](../../configs/benchmarks/libero/spatial.yaml), etc. |
| **Results** | [`data/oft-libero-joint/`](data/oft-libero-joint/) |

4 suites × 10 tasks × 50 episodes = 2000 episodes. Joint checkpoint (300k steps, all suites combined).

| Suite | Reproduced | Reported |
|-------|:----------:|:--------:|
| Spatial | 96.6% | 97.7% |
| Object | 97.6% | 98.0% |
| Goal | 97.4% | 96.1% |
| Long | 95.4% | 95.3% |
| **Average** | **96.7%** | **96.8%** |

Reported scores from Table XIV of the paper (arxiv 2502.19645), joint checkpoint row.

### LIBERO-Plus

| | |
|---|---|
| **Checkpoint** | `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` (the paper's OpenVLA-OFT_m) |
| **Server config** | One run per suite, each with its own `unnorm_key`: the `libero_plus_<suite>` entry of `all.yaml` against `oft/libero_joint_<spatial\|object\|goal\|long>.yaml` (`libero_10` → `long`). With Spatial's key on every suite, Object and Goal fall to about 5%. |
| **Benchmark config** | [`configs/benchmarks/libero_plus/all.yaml`](../../configs/benchmarks/libero_plus/all.yaml) |
| **Results** | [`data/oft-libero-plus/`](data/oft-libero-plus/) |

10,030 perturbed variants, 1 episode each. Ours / paper (Table 2, OpenVLA-OFT_m):

| Suite | Camera | Robot | Language | Light | Background | Noise | Layout | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Spatial | 53.2 / 55.3 | 21.7 / 19.7 | 92.3 / 92.7 | 98.6 / 100 | 91.9 / 92.3 | 77.2 / 85.2 | 93.8 / 94.5 | 74.6 / 75.4 |
| Object | 67.7 / 70.2 | 19.8 / 18.1 | 100 / 98.5 | 99.3 / 100 | 87.9 / 91.9 | 90.8 / 94.1 | 75.9 / 77.4 | 75.6 / 77.1 |
| Goal | 57.1 / 56.6 | 19.1 / 17.1 | 55.6 / 47.6 | 94.6 / 87.8 | 88.6 / 94.7 | 68.9 / 65.7 | 51.3 / 46.6 | 59.1 / 56.2 |
| LIBERO-10 | 43.0 / 41.0 | 34.6 / 31.8 | 96.3 / 88.3 | 82.1 / 82.1 | 81.0 / 85.5 | 61.2 / 69.9 | 72.8 / 61.0 | 65.3 / 63.9 |
| **All** | 55.1 / 55.6 | 23.8 / 21.7 | 85.3 / 81.0 | 93.9 / 92.7 | 87.2 / 91.0 | 74.3 / 78.6 | 72.9 / 68.7 | **68.5 / 67.9** |

### Per-suite vs Joint checkpoint

Per-suite checkpoints (50k steps each) produced significantly lower scores on
Goal (45.8%) and Long (55.6%), likely due to insufficient training. The joint
checkpoint (300k steps) matches the paper's reported scores.

## Pipeline Notes

Key fix: **`quat_to_axisangle` antipodal normalization** — our implementation
normalized quaternions with `w < 0` by flipping the sign (antipodal mapping),
producing axis-angle values in `[0, π]`. The OFT reference (robosuite-style)
does not flip, producing values in `[0, 2π]`. Since training data was generated
with the robosuite convention, our antipodal version produced out-of-distribution
proprio states. Impact: Goal 83.4% → 97.4%, Long 55.8% → 95.4%.

This fix is OFT-specific (`quat_no_antipodal=True` in `get_observation_params`).
Other models (OpenVLA, Pi0, X-VLA) are unaffected — either they don't use
proprio state (OpenVLA) or they were reproduced successfully with the antipodal
version.

## Configuration Notes

- Joint checkpoint: single model for all 4 LIBERO suites, `unnorm_key` set per suite.
- `chunk_size=8` (matches `NUM_ACTIONS_CHUNK`; config previously said 10).
- `center_crop=True` handled internally by OFT's `prepare_images_for_vla()`.
- JPEG roundtrip + Lanczos3 resize also handled internally by OFT.
- `num_images_in_input=2` (3rd-person + wrist camera).
- `use_proprio=True` (8D state: pos3 + axisangle3 + gripper_qpos2).
- `env_seed=0` (matching OpenVLA/OFT reference).
