# /// script
# requires-python = "~=3.11"
# dependencies = [
#     "vla-eval",
#     "openpi",
#     "numpy>=1.24",
#     "pyarrow<26",  # 26 requires numpy>=2 at import; openpi holds numpy<2
#     "pytest",  # not declared in openpi's deps but imported by openpi.models_pytorch
#     "chex",    # not declared in openpi's deps but imported by openpi.models
# ]
#
# [tool.uv.sources]
# vla-eval = { path = "../../..", editable = true }
# openpi = { git = "https://github.com/Physical-Intelligence/openpi.git", rev = "981483dca0fd9acba698fea00aa6e52d56a66c58" }
#
# [tool.uv]
# exclude-newer = "2026-11-02T00:20:00Z"
#
# [tool.ty.rules]  # ty checks scripts on their own, against the host env without their deps
# unresolved-import = "ignore"
# ///
"""π₀ / π₀.₅ (OpenPI, JAX) executed as action chunks under a frozen inference latency: sync hold, async queue.

The policy and its input mapping are ``pi0.py``'s; the execution loop is ``ChunkControlServer``.  OpenPI's JAX
policies take no RTC conditioning, so ``control: rtc`` is refused.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from vla_eval.model_servers.base import Row
from vla_eval.model_servers.chunk_control import ChunkControlServer, Control, EmptyAction
from vla_eval.model_servers.pi0 import load_openpi_policy, openpi_observation
from vla_eval.specs import IMAGE_RGB, LANGUAGE, RAW, DimSpec
from vla_eval.types import Observation

logger = logging.getLogger(__name__)


class Pi0RealtimeServer(ChunkControlServer):
    """OpenPI policy under ``ChunkControlServer`` (see there for ``control``, ``chunk_size``, ``latency_s``, ...).

    Args:
        config_name / checkpoint / image_key / wrist_image_key / state_key / state_dim / image_resolution: as
            ``pi0.py``.
        warmup: Run one inference at start-up, so JIT compilation is done before the first episode.
    """

    def __init__(
        self,
        config_name: str = "pi05_libero",
        checkpoint: str | None = None,
        image_key: str = "observation/image",
        wrist_image_key: str | None = "observation/wrist_image",
        state_key: str | None = "observation/state",
        state_dim: int = 8,
        image_resolution: int | None = 224,
        *,
        control: Control = "async",
        chunk_size: int = 4,
        latency_s: float = 0.0,
        threshold: float = 0.5,
        old_weight: float = 0.3,
        empty_action: EmptyAction | None = None,
        hold_on_underflow: bool = True,
        action_dim: int = 7,
        record_steps: bool = True,
        warmup: bool = True,
        max_rows: int | None = None,
    ) -> None:
        super().__init__(
            control=control,
            chunk_size=chunk_size,
            latency_s=latency_s,
            threshold=threshold,
            old_weight=old_weight,
            empty_action=empty_action,
            hold_on_underflow=hold_on_underflow,
            action_dim=action_dim,
            record_steps=record_steps,
            max_rows=max_rows,
        )
        self._keys: dict[str, Any] = {
            "image_key": image_key,
            "wrist_image_key": None if wrist_image_key in (None, "None", "none") else wrist_image_key,
            "state_key": None if state_key in (None, "None", "none") else state_key,
            "state_dim": state_dim,
            "image_resolution": image_resolution,
        }
        self._policy = load_openpi_policy(config_name, checkpoint)
        if warmup:
            image = np.zeros((224, 224, 3), np.uint8)
            dummy = {
                "images": {"agentview": image, "wrist": image},
                "states": np.zeros(state_dim),
                "task_description": "",
            }
            self._policy.infer(openpi_observation(dummy, **self._keys))
            logger.info("warm-up inference done")

    def get_observation_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if self._keys["wrist_image_key"]:
            params["send_wrist_image"] = True
        if self._keys["state_key"]:
            params["send_state"] = True
        return params

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {"actions": RAW}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        spec: dict[str, DimSpec] = {"image": IMAGE_RGB}
        if self._keys["state_key"]:
            spec["state"] = RAW
        spec["language"] = LANGUAGE
        return spec

    def predict_chunk(
        self,
        obs: Observation,
        row: Row,
        *,
        prev_chunk_left_over: np.ndarray | None = None,
        inference_delay_steps: int | None = None,
    ) -> np.ndarray:
        return np.asarray(self._policy.infer(openpi_observation(obs, **self._keys))["actions"])


if __name__ == "__main__":
    from vla_eval.model_servers.serve import run_server

    run_server(Pi0RealtimeServer)
