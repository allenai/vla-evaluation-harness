# /// script
# requires-python = "~=3.11"
# dependencies = [
#     "vla-eval",
#     "gr00t",
#     "torch>=2.2,<2.8",
#     "numpy>=1.24",
#     "pyarrow<26",  # 26 requires numpy>=2 at import; gr00t pins numpy 1.26
#     "pillow>=9.0",
# ]
#
# [tool.uv.sources]
# vla-eval = { path = "../../..", editable = true }
# gr00t = { git = "https://github.com/NVIDIA/Isaac-GR00T.git", rev = "e29d8fc50b0e4745120ae3fb72447986fe638aa6" }
#
# [tool.uv]
# exclude-newer = "2026-11-02T00:20:00Z"
# no-build-isolation-package = ["flash-attn"]
#
# [tool.ty.rules]  # ty checks scripts on their own, against the host env without their deps
# unresolved-import = "ignore"
# ///
"""GR00T N1.6 model server.

Uses NVIDIA Isaac-GR00T ``Gr00tPolicy`` for inference with the
nvidia/GR00T-N1.6-3B foundation model (or fine-tuned checkpoints).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

from vla_eval.specs import (
    GRIPPER_01,
    GRIPPER_CLOSE_POS,
    IMAGE_RGB,
    LANGUAGE,
    POSITION_DELTA,
    RAW,
    ROTATION_AA,
    ROTATION_EULER,
    DimSpec,
)
from vla_eval import columns
from vla_eval.types import Batch

from vla_eval.model_servers.base import Rows
from vla_eval.model_servers.predict import PredictModelServer

logger = logging.getLogger(__name__)

# How each embodiment's benchmark state maps onto its statistics.json layout;
# unlisted tags pass state through unchanged.
_STATE_LAYOUTS = {"OXE_GOOGLE": "simpler", "OXE_WIDOWX": "simpler", "LIBERO_PANDA": "libero"}


class GR00TModelServer(PredictModelServer):
    """GR00T N1.6 model server using Isaac-GR00T Gr00tPolicy."""

    def __init__(
        self,
        model_path: str = "nvidia/GR00T-N1.6-3B",
        embodiment_tag: str = "GR1",
        video_key: str | None = None,
        action_keys: list[str] | None = None,
        invert_gripper: bool = False,
        image_resolution: int | tuple[int, int] | None = None,
        bridge_rotation: bool = False,
        observation_params: str | dict | None = None,
        *,
        chunk_size: int = 16,
        **kwargs: Any,
    ) -> None:
        super().__init__(chunk_size=chunk_size, **kwargs)
        self.model_path = model_path
        self.embodiment_tag = embodiment_tag
        self._layout = _STATE_LAYOUTS.get(str(embodiment_tag).rsplit(".", 1)[-1].upper(), "passthrough")
        logger.info("GR00T embodiment %s: %s state layout", embodiment_tag, self._layout)
        self._dim_warned = False
        self.video_key = video_key  # None = auto-detect from modality config
        self.action_keys = action_keys
        self.invert_gripper = invert_gripper
        if isinstance(image_resolution, int):
            image_resolution = (image_resolution, image_resolution) if image_resolution else None
        self.image_resolution = image_resolution  # (height, width)
        self.bridge_rotation = bridge_rotation
        self._extra_obs_params: dict[str, Any] = {}
        if observation_params:
            import json

            self._extra_obs_params = (
                json.loads(observation_params) if isinstance(observation_params, str) else observation_params
            )
        self._state_dims: dict[str, int] = {}

        self._init_policy()

    # Data files that Isaac-GR00T's pip package omits from Eagle backbone.
    _EAGLE_DATA_FILES = [
        "added_tokens.json",
        "chat_template.json",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "preprocessor_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.json",
    ]

    @classmethod
    def _ensure_eagle_data(cls) -> None:
        """Download missing Eagle backbone data files.

        Isaac-GR00T's pip package only ships ``.py`` files; the JSON/tokenizer
        data required by ``AutoProcessor`` / ``AutoConfig`` must be fetched
        from the GitHub repo on first use.
        """
        import gr00t.model.modules as _mod

        eagle_dir = os.path.join(
            os.path.dirname(_mod.__file__),
            "nvidia",
            "Eagle-Block2A-2B-v2",
        )
        missing = [f for f in cls._EAGLE_DATA_FILES if not os.path.isfile(os.path.join(eagle_dir, f))]
        if not missing:
            return
        import urllib.request

        base_url = (
            "https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/"
            "e29d8fc50b0e4745120ae3fb72447986fe638aa6/gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2/"
        )
        os.makedirs(eagle_dir, exist_ok=True)
        for fname in missing:
            url = base_url + fname
            dst = os.path.join(eagle_dir, fname)
            logger.info("Downloading missing Eagle data file: %s", fname)
            urllib.request.urlretrieve(url, dst)

    def _init_policy(self) -> None:
        from vla_eval.dirs import require_model_available

        require_model_available(self.model_path)

        import json

        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        from huggingface_hub import hf_hub_download

        self._ensure_eagle_data()

        tag = getattr(EmbodimentTag, self.embodiment_tag, self.embodiment_tag)
        logger.info("Loading GR00T from %s (embodiment=%s)", self.model_path, tag)

        self._policy = Gr00tPolicy(
            model_path=self.model_path,
            embodiment_tag=tag,
            device="cuda:0",
            strict=False,
        )
        self._modality_config = self._policy.get_modality_config()
        self._language_key = self._policy.language_key

        # Load state dimensions from statistics.json
        tag_value = tag.value if hasattr(tag, "value") else str(tag)
        stats_path = hf_hub_download(self.model_path, "statistics.json")
        with open(stats_path) as f:
            all_stats = json.load(f)
        state_stats = all_stats.get(tag_value, {}).get("state", {})
        self._state_dims = {k: len(v["mean"]) for k, v in state_stats.items()}

        logger.info(
            "GR00T model loaded. video_keys=%s, state_keys=%s (dims=%s), action_keys=%s",
            self._modality_config["video"].modality_keys,
            self._modality_config["state"].modality_keys,
            self._state_dims,
            self._modality_config["action"].modality_keys,
        )

    def get_observation_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "send_state": True,
            "success_mode": "accumulate",
            "deterministic_episodes": False,
        }
        if self._layout == "libero":
            # libero_panda trained on both views and robosuite's quat2axisangle (no antipodal flip).
            params.update(send_wrist_image=True, quat_no_antipodal=True)
        else:
            params["max_episode_steps"] = 300  # LIBERO caps steps per suite and rejects this
        params.update(self._extra_obs_params)
        return params

    def get_action_spec(self) -> dict[str, DimSpec]:
        gripper = GRIPPER_CLOSE_POS if self.invert_gripper else GRIPPER_01
        # libero_panda's roll/pitch/yaw keys actually hold axis-angle.
        rotation = ROTATION_AA if self._layout == "libero" else ROTATION_EULER
        return {"position": POSITION_DELTA, "rotation": rotation, "gripper": gripper}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        return {"image": IMAGE_RGB, "state": RAW, "language": LANGUAGE}

    _BRIDGE_DEFAULT_ROT = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])

    def predict_batch(self, obs: Batch, rows: Rows) -> Batch:
        obs_batch = columns.split(obs, len(rows))
        B = len(obs_batch)

        size = self.image_resolution
        if size:
            import cv2

        from vla_eval.rotation import quat_wxyz_to_xyzw

        if self.bridge_rotation:
            from vla_eval.rotation import matrix_to_euler_xyz, quat_to_matrix

        video_keys = self._modality_config["video"].modality_keys
        if self.video_key is not None:
            video_keys = [self.video_key]

        # Collect per-key image lists and language across batch
        per_key_imgs: dict[str, list[np.ndarray]] = {k: [] for k in video_keys}
        langs = []
        for obs in obs_batch:
            images_dict = obs.get("images", {})
            img_values = list(images_dict.values()) if isinstance(images_dict, dict) else []
            if len(img_values) < len(video_keys):
                # Never zero-pad a missing view: that silently ran LIBERO with a black wrist camera.
                raise RuntimeError(f"{self.embodiment_tag} needs views {video_keys}, got {len(img_values)} image(s)")
            for idx, vk in enumerate(video_keys):
                img = np.asarray(img_values[idx], dtype=np.uint8)
                if size and img.shape[:2] != size:
                    img = cv2.resize(img, (size[1], size[0]))
                if img.ndim == 3:
                    img = img[np.newaxis, ...]  # (T=1, H, W, C)
                per_key_imgs[vk].append(img)
            langs.append([obs.get("task_description", "")])

        # Stack into batched observation: video {key: (B, T=1, H, W, C)}, language (B, 1)
        observation: dict[str, Any] = {
            "video": {k: np.stack(v, axis=0) for k, v in per_key_imgs.items()},
            "state": {},
            "language": {self._language_key: langs},
        }

        # Initialize state arrays, then fill from observation if available
        state_keys = self._modality_config["state"].modality_keys
        for sk in state_keys:
            dim = self._state_dims.get(sk, 1)
            observation["state"][sk] = np.zeros((B, 1, dim), dtype=np.float32)
        expected_state_dim = sum(self._state_dims.get(sk, 1) for sk in state_keys)

        # Decompose flat state vector into per-key arrays
        for obs_idx, obs in enumerate(obs_batch):
            raw_state = obs.get("states", obs.get("state"))
            if raw_state is None:
                continue
            state_arr = np.asarray(raw_state, dtype=np.float32).flatten()

            # SimplerEnv eef_pos is [xyz, quat_wxyz, gripper_openness]; rewrite it to the checkpoint's layout.
            if self._layout == "simpler":
                if len(state_arr) != 8:
                    raise RuntimeError(f"{self.embodiment_tag} needs an 8-D eef_pos, got {len(state_arr)}")
                if self.bridge_rotation:
                    # WidowX: convert quaternion to bridge-frame euler angles
                    quat_xyzw = quat_wxyz_to_xyzw(state_arr[3:7])
                    rm = quat_to_matrix(quat_xyzw)
                    rpy = matrix_to_euler_xyz(rm @ self._BRIDGE_DEFAULT_ROT.T)
                    state_arr = np.array([*state_arr[:3], *rpy, 0.0, state_arr[7]], dtype=np.float32)
                else:
                    # Google Robot: reorder quaternion wxyz→xyzw, invert gripper
                    quat_xyzw = quat_wxyz_to_xyzw(state_arr[3:7])
                    gripper_closedness = 1.0 - state_arr[7]
                    state_arr = np.array([*state_arr[:3], *quat_xyzw, gripper_closedness], dtype=np.float32)

            # A mismatch zero-pads or shifts keys; fatal for verified layouts, warned once otherwise.
            if len(state_arr) != expected_state_dim:
                msg = f"{self.embodiment_tag} state has {len(state_arr)} dims, checkpoint expects {expected_state_dim}"
                if self._layout != "passthrough":
                    raise RuntimeError(msg)
                if not self._dim_warned:
                    logger.warning(msg)
                    self._dim_warned = True

            offset = 0
            for sk in state_keys:
                dim = self._state_dims.get(sk, 1)
                if offset + dim <= len(state_arr):
                    observation["state"][sk][obs_idx, 0, :] = state_arr[offset : offset + dim]
                offset += dim

        action_dict, _ = self._policy.get_action(observation)

        keys = self.action_keys or self._modality_config["action"].modality_keys
        outputs = []
        for i in range(B):
            parts = [action_dict[k][i] for k in keys if k in action_dict]
            actions = np.concatenate(parts, axis=-1) if parts else np.zeros((1, 7), dtype=np.float32)
            if self.invert_gripper:
                # Model outputs gripper in [0,1] (0=close, 1=open).
                # LIBERO expects [-1,1] (-1=open, +1=close).
                # Transform: normalize [0,1]→[-1,1] then invert sign.
                actions[..., -1] = 1.0 - 2.0 * actions[..., -1]
            outputs.append({"actions": actions})
        return columns.stack(outputs)

    def reset_episodes(self, rows: Rows) -> dict[int, Exception] | None:
        self._policy.reset()  # a no-op at the pinned rev (Gr00tPolicy keeps no state), so rows don't interfere
        return None


if __name__ == "__main__":
    from vla_eval.model_servers.serve import run_server

    run_server(GR00TModelServer)
