---
smoke_config: smolvla_libero.yaml
---

# DuoRT model server

Serves pretrained dual-system VLA checkpoints through [DuoRT](https://github.com/duort-project/duort)'s
C++ CUDA-Graph scheduler, paged KV / hidden-state temporal channel, and optional FP8 action-expert
quantization (`SM89+` Ada / Hopper / Blackwell GPUs).

## Usage

```bash
vla-eval serve -c configs/model_servers/duort/pi05_libero.yaml
```

The PEP 723 script compiles DuoRT's CUDA/C++ extension against the isolated script environment's
PyTorch on first launch; ensure a local CUDA toolkit (`nvcc`) is available on the model-server host.
If the host uses a system Python install without C headers (`Python.h`), set
`UV_PYTHON_PREFERENCE=only-managed` so `uv` uses its header-complete managed Python build.

## Configs & Supported Architectures

DuoRT auto-detects the model family and normalization metadata from the checkpoint directory or
HuggingFace Hub repo (`repo_id` or `repo_id:subpath`):

| Architecture | Config | Example Checkpoint | Status |
|---|---|---|---|
| `pi05` (π₀.₅) | `pi05_libero.yaml` | `lerobot/pi05_libero_finetuned` | smoke + single/batch parity verified (RTX 4090) |
| `smolvla` | `smolvla_libero.yaml` | `lerobot/smolvla_libero` | smoke + 10-session concurrency verified (RTX 4090) |
| `molmoact2` | `molmoact2_libero.yaml` | `allenai/MolmoAct2-LIBERO` | integrated (`embodiment_tag: libero`) |
| `gr00t` (N1.5 / N1.7) | `groot_n17_libero.yaml` | `nvidia/GR00T-N1.7-LIBERO:libero_object` | integrated (loads native HF subfolder directly without gated backbone access) |
| `xvla`, `lingbot`, `spirit` (v1.8), `lambda0`, `reki` | via `--args.checkpoint=...` | `lerobot/xvla-base`, `robbyant/lingbot-vla-v2-6b`, `Spirit-AI-robotics/Spirit-v1.8-Franka`, `lambda-humanoid/lambda0-midtrain-100k`, `kyutai/reki-2b-libero` | supported by `duort.Engine`; no benchmark-specific YAML shipped yet |

## Config Args

| Arg | Meaning |
|---|---|
| `checkpoint` | HuggingFace Hub repo id, `repo:subpath`, or local checkpoint directory |
| `image_keys` | Benchmark camera name → DuoRT processor camera key (auto-matched or mapped positionally when `null`) |
| `send_state` | Request proprioceptive state from the benchmark and pass it to DuoRT (default `true`) |
| `send_wrist_image` | Override multi-camera auto-detection in `get_observation_params()` (`null` = auto) |
| `quat_no_antipodal` | Request robosuite axis-angle without antipodal sign flip (default `false`) |
| `invert_gripper` | Map `[0, 1]` gripper output (`0=close, 1=open`) to `[-1, 1]` via `1 - 2 * g` (default `false`) |
| `device` | Default CUDA device index when `slow_devices` / `fast_devices` are unset (default `0`) |
| `slow_devices` | Explicit CUDA device list for Slow VLM replicas (`null` = `[device]`) |
| `fast_devices` | Explicit CUDA device list for Fast action-expert shards (`null` = `slow_devices`) |
| `precision` | Fast action-expert precision: `auto` (FP8 on SM89+, else BF16), `bf16`, or `fp8` |
| `mode` | `sync` (wait for Slow VLM on every chunk refill) or `async` (background Slow VLM refresh at `slow_hz`) |
| `num_streams` | Concurrent stream capacity compiled into DuoRT CUDA Graphs (default `8`) |
| `slow_hz` | Maximum background Slow VLM refresh rate per stream in `async` mode (default `5.0`) |
| `fast_hz` | Target Fast action-chunk rate per stream (default `20.0`) |
| `deadline_ms` | Fast scheduler batching deadline in milliseconds (default `35.0`) |
| `max_slice_ms` | Colocated Slow micro-slice budget in ms (`null` = `inf` in `sync` mode, `2.0` in `async` mode) |
| `embodiment_tag` | Embodiment or dataset normalization tag for multi-embodiment checkpoints (`null` = auto) |
| `embodiment_id` | Integer embodiment projector or domain id override (`null` = checkpoint default) |
| `discrete_state` | Override discrete VLM state prompt tokenization (`null` = checkpoint default) |
| `prompt_len` | Static prompt token capacity override per stream (`null` = checkpoint default) |
| `num_cameras` | Active camera count override for `duort.Engine` (`null` = checkpoint default) |
| `engine_chunk_size` | Denoised chunk length override (`>= 2`) for `duort.Engine` (`null` = checkpoint default) |
| `action_horizon` | Postprocessed action-chunk slice length (`null` = `chunk_size` or processor default) |
| `chunk_size` | Actions buffered per inference by `PredictModelServer` (`null` = resolved `action_horizon`) |
| `max_batch_size` | Maximum episodes coalesced per `predict_batch` call (default `8`) |
| `max_wait_time` | Coalescing window in seconds before dispatching a partial batch (default `0.01`) |
| `max_rows` | Maximum concurrent open episodes (`null` = unbounded in stateless `sync`, `num_streams` when stateful) |

## Batching & Concurrency

- **Stateless `sync` mode (default)**: single-observation-step policies (`pi05`, `smolvla`, `gr00t`,
  `molmoact2`, `xvla`, `lingbot`, `spirit`, `lambda0`) keep `max_rows` unbounded so 50+ sharded
  benchmark containers can connect simultaneously. `PredictModelServer` coalesces ready requests up
  to `max_batch_size` into batched `Engine.infer_batch(..., wait_slow=True)` calls (sub-batching in
  slices of `num_streams` if `max_batch_size > num_streams`).
- **Stateful / `async` mode**: when `mode: async` or when serving a policy with per-stream episode
  memory (`reki`'s `RegisterCache`), `max_rows` defaults to `num_streams` so each active episode
  exclusively owns stream `row.id` for its lifetime and resets it in `reset_episodes`.

## Verification & Warm Latency

Pinned to `duort` commit `e32023bc2527a5367001001b76c11afa01be7f59`. Full benchmark score
reproductions have not yet been run through this adapter; verified checks on 1× RTX 4090 (24 GB,
SM89, `precision: auto` → FP8 action expert + BF16 VLM, `mode: sync`, 2× `256×256` RGB views + 8-D
state):

| Checkpoint | `B=1` Warm Latency | `B=4` Warm Batch Latency | `B=4` Throughput | Peak VRAM |
|---|---:|---:|---:|---:|
| `lerobot/smolvla_libero` (`chunk_size: 1`) | 16.5 ms/chunk | 37.0 ms/batch | 108.1 chunks/s | 1.01 GiB |
| `lerobot/pi05_libero_finetuned` (`chunk_size: 10`) | 48.0 ms/chunk | 135.2 ms/batch | 29.6 chunks/s (295.8 act/s) | 6.79 GiB |
