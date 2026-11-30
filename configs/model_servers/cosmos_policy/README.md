---
smoke_config: robocasa.yaml
---

# Cosmos Policy

Video-diffusion policy fine-tuned from Cosmos-Predict2-2B. [Paper](https://arxiv.org/abs/2601.16163) | [GitHub](https://github.com/NVlabs/cosmos-policy)

## Configs

| File | Benchmark | Checkpoint |
|------|-----------|------------|
| `robocasa.yaml` | RoboCasa (24 atomic tasks) | `nvidia/Cosmos-Policy-RoboCasa-Predict2-2B` |

cosmos-policy ships prebuilt flash-attn and Transformer Engine wheels for
CPython 3.10 only, so the server runs inference in a worker on cosmos-policy's
own locked environment, built once with `uv sync --extra cu128` in the assets
cache (about 12 GB). The server asks the benchmark for the inputs of the
upstream RoboCasa evaluation: left, right and wrist cameras at 224 px, the
world-frame end-effector pose with gripper state, and 10 zero actions after
each reset.

RoboCasa instructions not in the bundled T5 embeddings are encoded on the fly with T5-11B;
`preload_text_encoder` (default true) loads it before the server reports ready, since
the first such query otherwise takes minutes.
