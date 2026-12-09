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
"""π₀ / π₀-FAST model server.

Loads an OpenPI policy checkpoint directly and runs inference
in-process.  No external server required.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from vla_eval.specs import IMAGE_RGB, LANGUAGE, RAW, DimSpec
from vla_eval.types import Action, Observation

from vla_eval.model_servers.base import Row
from vla_eval.model_servers.predict import PredictModelServer

logger = logging.getLogger(__name__)


def _droid_jointpos_config() -> Any:
    """``pi05_droid_jointpos`` as in Physical-Intelligence/openpi@aa64205 src/openpi/training/config.py
    (the openpi LADDER v1.0.0 vendors); the pinned openpi lacks it."""
    import dataclasses

    from openpi import transforms
    from openpi.models.model import ModelType
    from openpi.policies import droid_policy
    from openpi.training import config as _config

    base = _config.get_config("pi05_droid")
    data = dataclasses.replace(
        base.data,
        data_transforms=lambda model: transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
            outputs=[transforms.AbsoluteActions(transforms.make_bool_mask(7, -1)), droid_policy.DroidOutputs()],
        ),
    )
    return dataclasses.replace(base, name="pi05_droid_jointpos", data=data)


def load_openpi_policy(config_name: str, checkpoint: str | None = None) -> Any:
    """An OpenPI policy for ``config_name`` (default checkpoint: ``gs://openpi-assets/checkpoints/<config_name>``)."""
    from openpi.policies import policy_config
    from openpi.training import config as _config

    logger.info("Loading OpenPI config: %s", config_name)
    cfg = _droid_jointpos_config() if config_name == "pi05_droid_jointpos" else _config.get_config(config_name)
    ckpt = checkpoint if checkpoint is not None else f"gs://openpi-assets/checkpoints/{config_name}"
    logger.info("Loading policy from checkpoint: %s", ckpt)
    policy = policy_config.create_trained_policy(cfg, ckpt)
    logger.info("π₀ policy loaded successfully.")
    return policy


def _resize(img: np.ndarray, resolution: int | None) -> np.ndarray:
    """Bilinear resize to ``resolution`` square if set and the size differs."""
    if resolution is None or img.shape[:2] == (resolution, resolution):
        return img
    from PIL import Image

    pil = Image.fromarray(img).resize((resolution, resolution), Image.Resampling.BILINEAR)
    return np.asarray(pil)


def openpi_observation(
    obs: Observation,
    *,
    image_key: str,
    wrist_image_key: str | None,
    state_key: str | None,
    gripper_key: str | None = None,
    state_dim: int = 8,
    image_resolution: int | None = None,
) -> dict[str, Any]:
    """A vla-eval observation as an OpenPI policy input: the first image, the second as wrist, prompt and state."""
    openpi_obs: dict[str, Any] = {}

    images_dict = obs.get("images", {})
    img_list = list(images_dict.values()) if isinstance(images_dict, dict) else []
    base_img = np.asarray(img_list[0], dtype=np.uint8) if img_list else np.zeros((256, 256, 3), dtype=np.uint8)
    base_img = _resize(base_img, image_resolution)
    openpi_obs[image_key] = base_img

    if wrist_image_key:
        wrist_img = np.asarray(img_list[1], dtype=np.uint8) if len(img_list) > 1 else np.zeros_like(base_img)
        openpi_obs[wrist_image_key] = _resize(wrist_img, image_resolution)

    openpi_obs["prompt"] = obs.get("task_description", "")

    # LIBERO sends "states" (plural), other benchmarks may use "state" (singular)
    if state_key:
        raw_state = obs.get("states", obs.get("state"))
        state = np.asarray(raw_state, dtype=np.float64) if raw_state is not None else np.zeros(state_dim, np.float64)
        if gripper_key:  # DROID: the gripper is its own input, the last state dim
            openpi_obs[state_key], openpi_obs[gripper_key] = state[:-1], state[-1:]
        else:
            openpi_obs[state_key] = state
    return openpi_obs


class Pi0ModelServer(PredictModelServer):
    """π₀ / π₀-FAST model server using OpenPI direct inference."""

    def __init__(
        self,
        config_name: str = "pi05_libero",
        checkpoint: str | None = None,
        image_key: str = "observation/image",
        wrist_image_key: str | None = "observation/wrist_image",
        state_key: str | None = "observation/state",
        gripper_key: str | None = None,
        state_dim: int = 8,
        image_resolution: int | None = None,
        *,
        chunk_size: int = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(chunk_size=chunk_size, **kwargs)
        self.config_name = config_name
        self.checkpoint = checkpoint
        self.image_key = image_key
        # CLI passes the string "None" when disabling; normalize to actual None
        self.wrist_image_key = None if wrist_image_key in (None, "None", "none") else wrist_image_key
        self.state_key = None if state_key in (None, "None", "none") else state_key
        self.gripper_key = None if gripper_key in (None, "None", "none") else gripper_key
        self.state_dim = state_dim
        self.image_resolution = image_resolution

        self._policy = load_openpi_policy(config_name, checkpoint)

    def _maybe_resize(self, img: np.ndarray) -> np.ndarray:
        return _resize(img, self.image_resolution)

    def get_observation_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if self.wrist_image_key:
            params["send_wrist_image"] = True
        if self.state_key:
            params["send_state"] = True
        return params

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {"actions": RAW}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        spec: dict[str, DimSpec] = {"image": IMAGE_RGB}
        if self.state_key:
            spec["state"] = RAW
        spec["language"] = LANGUAGE
        return spec

    def predict(self, obs: Observation, row: Row) -> Action:
        result = self._policy.infer(
            openpi_observation(
                obs,
                image_key=self.image_key,
                wrist_image_key=self.wrist_image_key,
                state_key=self.state_key,
                gripper_key=self.gripper_key,
                state_dim=self.state_dim,
                image_resolution=self.image_resolution,
            )
        )
        return {"actions": result["actions"]}


if __name__ == "__main__":
    from vla_eval.model_servers.serve import run_server

    run_server(Pi0ModelServer)
