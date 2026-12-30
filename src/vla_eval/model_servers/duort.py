# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "vla-eval",
#     "duort[orbax]",
#     "huggingface-hub>=0.24",
#     "numpy>=1.24",
#     "setuptools>=77",
#     "tokenizers>=0.19,<1.0",
#     "torch>=2.5,<2.12",
#     "wheel",
# ]
#
# [tool.uv.sources]
# vla-eval = { path = "../../..", editable = true }
# duort = { git = "https://github.com/duort-project/duort.git", rev = "e32023bc2527a5367001001b76c11afa01be7f59" }
#
# [tool.uv]
# exclude-newer = "2026-12-30T00:00:00Z"
# no-build-isolation-package = ["duort"]
#
# [tool.ty.rules]  # ty checks scripts on their own, against the host env without their deps
# unresolved-import = "ignore"
# ///
"""DuoRT dual-system VLA model server.

Serves pretrained dual-system VLA checkpoints (pi0.5, GR00T N1.5 / N1.7, MolmoAct2,
SmolVLA, X-VLA, LingBot-VLA 2.0, Spirit-v1.8, Lambda0, and Reki) through
DuoRT's C++ CUDA-Graph scheduler and paged KV / hidden-state channel.

Batching and state ownership:
    In stateless synchronous mode (``mode="sync"`` on single-observation-step
    policies), ``max_rows`` remains unbounded so sharded benchmark workers can
    connect concurrently while ``PredictModelServer`` coalesces ready requests
    into batched ``Engine.infer_batch(..., wait_slow=True)`` calls and buffers
    returned action chunks per episode.

    When per-episode stream state persists across steps (``mode="async"`` or
    models with per-stream recurrent memory such as Reki's ``RegisterCache``),
    each active episode owns a dedicated engine stream ``row.id`` in
    ``[0, num_streams)`` and resets it in ``reset_episodes``.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from vla_eval import columns
from vla_eval.model_servers.base import Row, Rows
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.specs import IMAGE_RGB, LANGUAGE, RAW, DimSpec
from vla_eval.types import Action, Batch, Observation

logger = logging.getLogger(__name__)

_VALID_MODES = ("sync", "async")
_VALID_PRECISIONS = ("auto", "bf16", "fp8")
_LETTERBOX_TYPES = frozenset({"pi0", "pi05", "pi0_fast"})
_SCRUB_PROMPT = "manipulate the object"


def _resolve_pad_mode(config: dict[str, Any]) -> str | None:
    """Padding alignment for ``LeRobotPolicyProcessor`` non-square frames, or ``None``."""
    if config.get("resize_imgs_with_padding"):
        return "top_left"
    if str(config.get("type", "")) in _LETTERBOX_TYPES and bool(config.get("image_resolution")):
        return "center"
    return None


def _pad_geometry(
    src_hw: tuple[int, int],
    dst_hw: tuple[int, int],
    *,
    mode: str,
) -> tuple[int, int, int, int]:
    """``(height, width, top, left)`` of ``src_hw`` scaled uniformly to fit ``dst_hw``."""
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    if src_h * dst_w == src_w * dst_h:
        return dst_h, dst_w, 0, 0
    ratio = max(src_w / dst_w, src_h / dst_h)
    fit_h, fit_w = max(1, int(src_h / ratio)), max(1, int(src_w / ratio))
    if mode == "top_left":
        return fit_h, fit_w, dst_h - fit_h, dst_w - fit_w
    return fit_h, fit_w, (dst_h - fit_h) // 2, (dst_w - fit_w) // 2


class DuoRTModelServer(PredictModelServer):
    """Model server wrapping ``duort.Engine`` with native multi-episode batching."""

    def __init__(
        self,
        checkpoint: str,
        image_keys: dict[str, str] | None = None,
        send_state: bool = True,
        send_wrist_image: bool | None = None,
        quat_no_antipodal: bool = False,
        invert_gripper: bool = False,
        device: int = 0,
        slow_devices: list[int] | None = None,
        fast_devices: list[int] | None = None,
        precision: str = "auto",
        mode: str = "sync",
        num_streams: int = 8,
        slow_hz: float = 5.0,
        fast_hz: float = 20.0,
        deadline_ms: float = 35.0,
        max_slice_ms: float | None = None,
        embodiment_tag: str | None = None,
        embodiment_id: int | None = None,
        discrete_state: bool | None = None,
        prompt_len: int | None = None,
        num_cameras: int | None = None,
        engine_chunk_size: int | None = None,
        action_horizon: int | None = None,
        *,
        chunk_size: int | None = None,
        max_batch_size: int | None = 8,
        max_wait_time: float = 0.01,
        max_rows: int | None = None,
    ) -> None:
        """
        Args:
            checkpoint: HuggingFace Hub repo id, ``repo:subpath``, or local checkpoint path.
            image_keys: Mapping from benchmark camera name (key in ``obs["images"]``) to the
                policy processor's camera feature name. When ``None``, matching camera names
                pass through directly and remaining views map positionally (sorted).
            send_state: Request proprioceptive state from the benchmark and feed it to DuoRT.
            send_wrist_image: Override ``send_wrist_image`` in ``get_observation_params()``;
                ``None`` auto-enables it for multi-camera checkpoints.
            quat_no_antipodal: Request robosuite axis-angle without antipodal sign flip
                (used by LeRobot SmolVLA and GR00T LIBERO checkpoints).
            invert_gripper: Convert ``[0, 1]`` gripper output (``0=close, 1=open``) to
                ``[-1, 1]`` (``-1=open, +1=close``) via ``1 - 2 * g`` (used by GR00T LIBERO).
            device: Default CUDA device index when ``slow_devices`` / ``fast_devices`` are unset.
            slow_devices: Explicit CUDA device list for Slow VLM replicas.
            fast_devices: Explicit CUDA device list for Fast action-expert shards.
            precision: Fast action-expert precision: ``"auto"`` (FP8 on SM89+, else BF16),
                ``"bf16"``, or ``"fp8"``.
            mode: ``"sync"`` waits for a fresh Slow VLM pass on every chunk boundary (standard
                turn-based simulation); ``"async"`` refreshes Slow VLM in the background at
                ``slow_hz`` after each episode's initial synchronous step.
            num_streams: Concurrent stream slots compiled into ``duort.Engine`` CUDA Graphs.
            slow_hz: Maximum background Slow VLM refresh rate per stream in ``async`` mode.
            fast_hz: Target Fast action-chunk rate per stream.
            deadline_ms: Fast scheduler batching deadline in milliseconds.
            max_slice_ms: Colocated Slow micro-slice budget in ms (defaults to ``inf`` in
                ``sync`` mode and ``2.0`` in ``async`` mode).
            embodiment_tag: Optional embodiment or dataset normalization tag (e.g. ``"libero"``,
                ``"libero_sim"``, ``"LIBERO_PANDA"``).
            embodiment_id: Optional integer embodiment projector / domain id override.
            discrete_state: Optional override for discrete VLM state prompt tokenization.
            prompt_len: Optional static prompt token capacity override per stream.
            num_cameras: Optional active camera count override for ``duort.Engine``.
            engine_chunk_size: Optional denoised chunk length override for ``duort.Engine``.
            action_horizon: Optional postprocessed action-chunk slice length; defaults to
                ``chunk_size`` (if set) or the processor's ``default_action_horizon``.
            chunk_size: Actions buffered per inference by ``PredictModelServer``; ``None`` uses
                the resolved ``action_horizon``.
            max_batch_size: Maximum episodes coalesced per ``predict_batch`` call.
            max_wait_time: Coalescing window in seconds before dispatching a partial batch.
            max_rows: Maximum concurrent open episodes; ``None`` is unbounded in stateless
                ``sync`` mode and defaults to ``num_streams`` when per-episode stream state is active.
        """
        if not checkpoint or not checkpoint.strip():
            raise ValueError("checkpoint must be a non-empty Hub repo id or local path")
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if precision not in _VALID_PRECISIONS:
            raise ValueError(f"precision must be one of {_VALID_PRECISIONS}, got {precision!r}")
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        if not math.isfinite(slow_hz) or slow_hz <= 0:
            raise ValueError(f"slow_hz must be finite and > 0, got {slow_hz}")
        if not math.isfinite(fast_hz) or fast_hz <= 0:
            raise ValueError(f"fast_hz must be finite and > 0, got {fast_hz}")
        if not math.isfinite(deadline_ms) or deadline_ms <= 0:
            raise ValueError(f"deadline_ms must be finite and > 0, got {deadline_ms}")
        if max_slice_ms is not None and (math.isnan(max_slice_ms) or max_slice_ms <= 0):
            raise ValueError(f"max_slice_ms must be > 0, got {max_slice_ms}")
        if prompt_len is not None and prompt_len < 1:
            raise ValueError(f"prompt_len must be >= 1, got {prompt_len}")
        if num_cameras is not None and num_cameras < 1:
            raise ValueError(f"num_cameras must be >= 1, got {num_cameras}")
        if engine_chunk_size is not None and engine_chunk_size < 2:
            raise ValueError(f"engine_chunk_size must be >= 2, got {engine_chunk_size}")
        if action_horizon is not None and action_horizon < 1:
            raise ValueError(f"action_horizon must be >= 1, got {action_horizon}")
        if chunk_size is not None and chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if max_batch_size is not None and max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if not math.isfinite(max_wait_time) or max_wait_time < 0:
            raise ValueError(f"max_wait_time must be finite and >= 0, got {max_wait_time}")
        if max_rows is not None and max_rows < 1:
            raise ValueError(f"max_rows must be >= 1, got {max_rows}")

        super().__init__(
            chunk_size=chunk_size,
            max_batch_size=max_batch_size,
            max_wait_time=max_wait_time,
            max_rows=max_rows,
        )
        self.checkpoint = checkpoint
        self.send_state = send_state
        self.invert_gripper = invert_gripper
        self.mode = mode
        self._image_keys_arg = dict(image_keys) if image_keys else None
        if self._image_keys_arg:
            targets = list(self._image_keys_arg.values())
            if len(set(targets)) != len(targets):
                raise ValueError(f"image_keys maps multiple benchmark cameras to the same target: {image_keys}")
        self._send_wrist_image_override = send_wrist_image
        self._quat_no_antipodal = quat_no_antipodal
        self._logged_image_map = False
        self._closed = False

        # Initialize weights, FP8 calibration, and CUDA Graphs on the single model thread
        # that PredictModelServer uses for reset_episodes / predict / predict_batch.
        try:
            self._model_thread.submit(
                self._init_on_model_thread,
                device=device,
                slow_devices=slow_devices,
                fast_devices=fast_devices,
                precision=precision,
                num_streams=num_streams,
                slow_hz=slow_hz,
                fast_hz=fast_hz,
                deadline_ms=deadline_ms,
                max_slice_ms=max_slice_ms,
                embodiment_tag=embodiment_tag,
                embodiment_id=embodiment_id,
                discrete_state=discrete_state,
                prompt_len=prompt_len,
                num_cameras=num_cameras,
                engine_chunk_size=engine_chunk_size,
                action_horizon=action_horizon,
                requested_chunk_size=chunk_size,
            ).result()
        except Exception:
            self._model_thread.shutdown(wait=True)
            raise

    def _init_on_model_thread(
        self,
        *,
        device: int,
        slow_devices: list[int] | None,
        fast_devices: list[int] | None,
        precision: str,
        num_streams: int,
        slow_hz: float,
        fast_hz: float,
        deadline_ms: float,
        max_slice_ms: float | None,
        embodiment_tag: str | None,
        embodiment_id: int | None,
        discrete_state: bool | None,
        prompt_len: int | None,
        num_cameras: int | None,
        engine_chunk_size: int | None,
        action_horizon: int | None,
        requested_chunk_size: int | None,
    ) -> None:
        import torch
        from duort import Engine, LeRobotPolicyProcessor
        from duort.models.base import ModelRegistry
        from duort.models.hub import resolve_checkpoint

        if not torch.cuda.is_available():
            raise RuntimeError("DuoRTModelServer requires at least one NVIDIA CUDA GPU")

        self._torch = torch
        eff_slow = list(slow_devices) if slow_devices is not None else [int(device)]
        eff_fast = list(fast_devices) if fast_devices is not None else list(eff_slow)
        if not eff_slow or not eff_fast:
            raise ValueError("slow_devices and fast_devices must be non-empty")
        torch.cuda.set_device(eff_fast[0])

        cfg, ckpt_dir = resolve_checkpoint(self.checkpoint)
        processor = ModelRegistry.build_processor(
            ckpt_dir,
            config=cfg,
            discrete_state_override=discrete_state,
            embodiment_tag=embodiment_tag,
        )
        proc_cfg = getattr(processor, "cfg", None)
        n_obs = getattr(proc_cfg, "n_obs_steps", None) or cfg.get("n_obs_steps", 1) or 1
        if int(n_obs) > 1:
            raise ValueError(
                f"Checkpoint {self.checkpoint!r} has n_obs_steps={n_obs}; DuoRTModelServer supports "
                "single-observation-step policies so chunk buffering never skips observation history."
            )

        eff_prec = precision
        if eff_prec == "auto":
            min_cap = min(torch.cuda.get_device_capability(d) for d in eff_fast)
            eff_prec = "fp8" if min_cap >= (8, 9) else "bf16"

        proc_cls_name = type(processor).__name__
        is_smolvla = str(cfg.get("type", "")) == "smolvla" or proc_cls_name == "SmolVLAProcessor"
        raw_cam_keys = [str(k) for k in (processor.camera_keys or ())]
        if num_cameras is not None:
            n_cams = int(num_cameras)
            if proc_cls_name == "RekiProcessor" and n_cams != len(raw_cam_keys):
                raise ValueError(
                    f"Reki checkpoint declares {len(raw_cam_keys)} cameras ({raw_cam_keys}); "
                    f"num_cameras={n_cams} must match"
                )
            if proc_cls_name == "SpiritProcessor" and n_cams > len(raw_cam_keys):
                raise ValueError(
                    f"Spirit checkpoint declares {len(raw_cam_keys)} cameras; "
                    f"num_cameras={n_cams} exceeds available camera_keys"
                )

        model_kw: dict[str, Any] = dict(processor.model_init_kwargs())
        if embodiment_id is not None:
            model_kw["embodiment_id"] = int(embodiment_id)
        if prompt_len is not None:
            model_kw["prompt_len"] = int(prompt_len)
        elif is_smolvla and cfg.get("tokenizer_max_length") is not None:
            model_kw["prompt_len"] = int(cfg["tokenizer_max_length"])
        if engine_chunk_size is not None:
            model_kw["chunk_size"] = int(engine_chunk_size)
        if num_cameras is not None:
            model_kw["num_cameras"] = int(num_cameras)

        eff_slice_ms = (
            float(max_slice_ms) if max_slice_ms is not None else (float("inf") if self.mode == "sync" else 2.0)
        )

        logger.info(
            "Initializing DuoRT Engine for %s (mode=%s, precision=%s, streams=%d, slow=%s, fast=%s)",
            self.checkpoint,
            self.mode,
            eff_prec,
            num_streams,
            eff_slow,
            eff_fast,
        )
        runtime = Engine(
            str(ckpt_dir),
            num_streams=num_streams,
            slow_devices=eff_slow,
            fast_devices=eff_fast,
            slow_rate_hz=slow_hz,
            fast_rate_hz=fast_hz,
            deadline_ms=deadline_ms,
            max_slice_ms=eff_slice_ms,
            slow_batch_size=min(4, num_streams),
            fast_precision=eff_prec,
            rtc_inpaint=False,
            model_kwargs=model_kw or None,
        )
        runtime.start()

        self._duort = runtime
        self._processor = processor
        self._is_smolvla = is_smolvla
        self._is_spirit = proc_cls_name == "SpiritProcessor"
        self._pad_mode = _resolve_pad_mode(cfg) if isinstance(processor, LeRobotPolicyProcessor) else None
        slow_shape = runtime.slow_obs_shape
        eff_cams = int(slow_shape[0]) if len(slow_shape) == 4 else None
        if proc_cls_name == "Lambda0Processor" and eff_cams is not None:
            self._declared_camera_keys = [f"image{i}" for i in range(eff_cams)]
        elif self._is_spirit and eff_cams is not None:
            self._declared_camera_keys = raw_cam_keys[:eff_cams]
        else:
            self._declared_camera_keys = raw_cam_keys
        self._expected_camera_keys = (
            self._declared_camera_keys[:eff_cams]
            if (eff_cams is not None and eff_cams < len(self._declared_camera_keys))
            else list(self._declared_camera_keys)
        )

        try:
            if runtime.deployment is not None and runtime.deployment.channel.window_frames > 1:
                raise ValueError(
                    f"Checkpoint {self.checkpoint!r} uses window_frames={runtime.deployment.channel.window_frames}; "
                    "DuoRTModelServer supports single-frame temporal channels."
                )

            flexible_cam_proc = proc_cls_name in ("MolmoAct2Processor", "XVLAProcessor", "Lambda0Processor")
            if self._image_keys_arg:
                if eff_cams is not None:
                    if len(self._image_keys_arg) > eff_cams:
                        raise ValueError(
                            f"image_keys maps {len(self._image_keys_arg)} cameras, "
                            f"exceeding Engine camera count {eff_cams}"
                        )
                    if not flexible_cam_proc and len(self._image_keys_arg) < eff_cams:
                        raise ValueError(
                            f"image_keys maps {len(self._image_keys_arg)} cameras, but {proc_cls_name} "
                            f"requires all {eff_cams} policy cameras ({self._expected_camera_keys})"
                        )
                if self._declared_camera_keys:
                    full_to_norm = {ck: self._normalize_target_camera_key(ck) for ck in self._declared_camera_keys}
                    short_to_norms: dict[str, list[str]] = {}
                    for ck in self._declared_camera_keys:
                        short_k = ck.split(".")[-1].split("/")[-1]
                        norm_k = self._normalize_target_camera_key(ck)
                        bucket = short_to_norms.setdefault(short_k, [])
                        if norm_k not in bucket:
                            bucket.append(norm_k)
                    canonical_map: dict[str, str] = {}
                    for bench_k, target_k in self._image_keys_arg.items():
                        if target_k in full_to_norm:
                            canonical_map[bench_k] = full_to_norm[target_k]
                        elif target_k in short_to_norms:
                            cands = short_to_norms[target_k]
                            if len(cands) > 1:
                                raise ValueError(
                                    f"Ambiguous short camera target {target_k!r} in image_keys; "
                                    f"matches multiple policy cameras: {cands}"
                                )
                            canonical_map[bench_k] = cands[0]
                        else:
                            raise ValueError(
                                f"Unknown policy camera target {target_k!r} in image_keys "
                                f"(expected one of {self._declared_camera_keys})"
                            )
                else:
                    canonical_map = {
                        bench_k: self._normalize_target_camera_key(target_k)
                        for bench_k, target_k in self._image_keys_arg.items()
                    }
                norm_vals = list(canonical_map.values())
                if len(set(norm_vals)) != len(norm_vals):
                    raise ValueError(
                        f"image_keys resolves multiple benchmark cameras to the same policy key: {self._image_keys_arg}"
                    )
                self._image_keys_arg = canonical_map

            stg0 = runtime._slow_stage0_for_stream(0)
            self._slow_has_slot_state = bool(stg0 is not None and getattr(stg0, "accepts_slow_state", False))
            self._slow_requires_state = bool(
                processor.slow_state_input and not getattr(processor, "exclude_state", False)
            )
            self._slow_accepts_state = bool(processor.slow_state_input or self._slow_has_slot_state)
            self._fast_obs_is_noise = bool(runtime._fast_spec is not None and runtime._fast_spec.fast_obs_is_noise)
            fast_requires_state = bool(
                not self._fast_obs_is_noise
                and getattr(proc_cfg, "use_proprio", True)
                and getattr(proc_cfg, "use_state", True)
                and getattr(proc_cfg, "state_encoding", "") != "none"
                and not getattr(processor, "exclude_state", False)
            )
            if not self.send_state and (self._slow_requires_state or fast_requires_state):
                raise ValueError(
                    f"Checkpoint {self.checkpoint!r} requires proprioceptive state, so send_state=False is invalid"
                )

            max_h = int(runtime.horizon_steps)
            if processor.max_action_horizon is not None:
                max_h = min(max_h, int(processor.max_action_horizon))
            if max_h < 1:
                raise ValueError(f"Checkpoint resolved invalid max action horizon {max_h}")

            if action_horizon is not None:
                if not (1 <= int(action_horizon) <= max_h):
                    raise ValueError(f"action_horizon={action_horizon} must be in [1, {max_h}]")
                eff_horizon = int(action_horizon)
            elif requested_chunk_size is not None:
                if not (1 <= int(requested_chunk_size) <= max_h):
                    raise ValueError(f"chunk_size={requested_chunk_size} must be in [1, {max_h}]")
                eff_horizon = int(requested_chunk_size)
            elif processor.default_action_horizon is not None:
                def_h = int(processor.default_action_horizon)
                if def_h < 1:
                    raise ValueError(f"Processor resolved invalid default_action_horizon {def_h}")
                eff_horizon = min(def_h, max_h)
            else:
                eff_horizon = max_h

            if requested_chunk_size is not None and not (1 <= int(requested_chunk_size) <= eff_horizon):
                raise ValueError(
                    f"chunk_size={requested_chunk_size} must be in [1, {eff_horizon}] (resolved action_horizon)"
                )
            self._action_horizon = eff_horizon
            if self.chunk_size is None:
                self.chunk_size = eff_horizon

            has_stateful_fast = bool(
                runtime.deployment is not None
                and any(callable(getattr(fh, "reset_episode", None)) for fh in runtime.deployment.fast_shards)
            )
            self._stateful_streams = (self.mode == "async") or has_stateful_fast
            self._needs_slow_sync = [True] * runtime.num_streams
            self._last_prompt: list[str | None] = [None] * runtime.num_streams
            if self._stateful_streams:
                if self.max_rows is None:
                    self.max_rows = runtime.num_streams
                elif self.max_rows > runtime.num_streams:
                    raise ValueError(
                        f"max_rows={self.max_rows} exceeds num_streams={runtime.num_streams} "
                        "when per-episode stream state is active"
                    )
        except Exception:
            runtime.stop()
            raise

        logger.info(
            "DuoRT ready: slow_obs=%s fast_obs=%s horizon=%d chunk_size=%s stateful_streams=%s max_rows=%s",
            runtime.slow_obs_shape,
            runtime.fast_obs_shape,
            self._action_horizon,
            self.chunk_size,
            self._stateful_streams,
            self.max_rows,
        )

    def close(self) -> None:
        """Shut down the model thread and stop DuoRT background C++ scheduler threads."""
        if self._closed:
            return
        self._closed = True
        self._model_thread.shutdown(wait=True)
        self._duort.stop()

    # ------------------------------------------------------------------
    # Interface declarations
    # ------------------------------------------------------------------

    def get_observation_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if self.send_state:
            params["send_state"] = True
        if self._send_wrist_image_override is not None:
            if self._send_wrist_image_override:
                params["send_wrist_image"] = True
        else:
            slow_shape = self._duort.slow_obs_shape
            multi_cam = (
                (len(slow_shape) == 4 and slow_shape[0] > 1)
                or len(self._expected_camera_keys) > 1
                or len(self._image_keys_arg or {}) > 1
            )
            if multi_cam:
                params["send_wrist_image"] = True
        if self._quat_no_antipodal:
            params["quat_no_antipodal"] = True
        return params

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {"actions": RAW}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        spec: dict[str, DimSpec] = {"image": IMAGE_RGB, "language": LANGUAGE}
        if self.send_state:
            spec["state"] = RAW
        return spec

    # ------------------------------------------------------------------
    # Observation / action helpers
    # ------------------------------------------------------------------

    def _normalize_target_camera_key(self, key: str) -> str:
        return key.rsplit(".", 1)[-1] if self._is_spirit else key

    def _resolve_image_map(self, images: dict[str, Any]) -> dict[str, str]:
        if self._image_keys_arg:
            missing = [bench for bench in self._image_keys_arg if bench not in images]
            if missing:
                raise KeyError(
                    f"Configured image_keys cameras {missing} absent from observation (available: {sorted(images)})"
                )
            resolved = dict(self._image_keys_arg)
            dropped: list[str] = []
            unfed: list[str] = []
        elif self._expected_camera_keys:
            expected_targets = [self._normalize_target_camera_key(ck) for ck in self._expected_camera_keys]
            full_map = {ck: self._normalize_target_camera_key(ck) for ck in self._expected_camera_keys}
            short_candidates: dict[str, list[str]] = {}
            for ck in self._expected_camera_keys:
                short_k = ck.split(".")[-1].split("/")[-1]
                short_candidates.setdefault(short_k, []).append(self._normalize_target_camera_key(ck))

            resolved = {}
            claimed_targets: set[str] = set()
            unmatched_bench: list[str] = []
            for bench_k in sorted(images):
                if bench_k in full_map and full_map[bench_k] not in claimed_targets:
                    tgt = full_map[bench_k]
                    resolved[bench_k] = tgt
                    claimed_targets.add(tgt)
                else:
                    unmatched_bench.append(bench_k)

            still_unmatched: list[str] = []
            for bench_k in unmatched_bench:
                cands = [t for t in short_candidates.get(bench_k, ()) if t not in claimed_targets]
                if cands:
                    resolved[bench_k] = cands[0]
                    claimed_targets.add(cands[0])
                else:
                    still_unmatched.append(bench_k)

            remaining_targets = [t for t in expected_targets if t not in claimed_targets]
            for bench_k, tgt in zip(still_unmatched, remaining_targets):
                resolved[bench_k] = tgt
            dropped = still_unmatched[len(remaining_targets) :]
            unfed = remaining_targets[len(still_unmatched) :]
        else:
            slow_shape = self._duort.slow_obs_shape
            max_cams = int(slow_shape[0]) if len(slow_shape) == 4 else len(images)
            sorted_keys = sorted(images)
            kept_keys = sorted_keys[:max_cams]
            resolved = {k: k for k in kept_keys}
            dropped = sorted_keys[max_cams:]
            unfed = []

        if not self._logged_image_map:
            if dropped:
                logger.warning("Extra benchmark cameras not mapped to policy inputs: %s", dropped)
            if unfed:
                logger.warning("Expected policy camera inputs absent from observation: %s", unfed)
            logger.info("DuoRT image mapping (benchmark -> policy): %s", resolved)
            self._logged_image_map = True
        return resolved

    def _maybe_pad_frame(self, frame: Any) -> np.ndarray:
        arr = np.asarray(frame, dtype=np.uint8)
        slow_shape = self._duort.slow_obs_shape
        if self._pad_mode is None or arr.ndim != 3 or len(slow_shape) != 4:
            return arr
        dst_h, dst_w = int(slow_shape[2]), int(slow_shape[3])
        src_h, src_w = int(arr.shape[0]), int(arr.shape[1])
        if src_h * dst_w == src_w * dst_h:
            return arr
        fit_h, fit_w, top, left = _pad_geometry((src_h, src_w), (dst_h, dst_w), mode=self._pad_mode)
        torch = self._torch
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
        t = torch.nn.functional.interpolate(t, size=(fit_h, fit_w), mode="bilinear", align_corners=False)
        scaled = t.squeeze(0).permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()
        out = np.zeros((dst_h, dst_w, arr.shape[2]), dtype=np.uint8)
        out[top : top + fit_h, left : left + fit_w] = scaled
        return out

    def _preprocess_one(self, obs: Observation) -> Any:
        duort_obs: dict[str, Any] = {}
        raw_images = obs.get("images")
        if not isinstance(raw_images, dict) or not raw_images:
            raise ValueError("DuoRT requires camera observations in obs['images']")
        resolved = self._resolve_image_map(raw_images)
        duort_obs["images"] = {
            target_k: self._maybe_pad_frame(raw_images[bench_k]) for bench_k, target_k in resolved.items()
        }

        if self.send_state:
            raw_state = obs.get("state") if obs.get("state") is not None else obs.get("states")
            if raw_state is not None:
                if isinstance(raw_state, dict):
                    raw_state = {
                        (k.removeprefix("state.") if isinstance(k, str) else k): v
                        for k, v in raw_state.items()
                        if v is not None
                    }
                duort_obs["state"] = raw_state
            for k, v in obs.items():
                if isinstance(k, str) and k.startswith("state.") and v is not None:
                    duort_obs[k] = v

        raw_task = obs.get("task_description")
        prompt_text = str(raw_task) if raw_task is not None else ""
        if self._is_smolvla and not prompt_text.endswith("\n"):
            prompt_text = f"{prompt_text}\n"
        duort_obs["prompt"] = prompt_text

        proc = self._processor.preprocess_observation(
            duort_obs,
            slow_obs_shape=self._duort.slow_obs_shape,
            fast_obs_shape=self._duort.fast_obs_shape,
            fast_obs_is_noise=self._fast_obs_is_noise,
        )
        if proc.slow_obs is None:
            raise ValueError(
                f"Observation camera set {sorted(duort_obs['images'])} is incomplete; "
                f"expected policy cameras {self._expected_camera_keys or list(self._duort.slow_obs_shape[:1])}"
            )
        return proc

    def _postprocess_one(self, chunk: Any, proc: Any) -> np.ndarray:
        actions_t = self._processor.postprocess_actions(
            chunk,
            horizon=self._action_horizon,
            context=proc.context,
        )
        actions = actions_t.numpy().astype(np.float32, copy=False)
        if self.invert_gripper:
            actions = actions.copy()
            actions[..., -1] = 1.0 - 2.0 * actions[..., -1]
        return actions

    def _run_sub_batch(
        self,
        procs: list[Any],
        stream_ids: list[int],
        *,
        wait_slow: bool,
    ) -> list[np.ndarray]:
        torch = self._torch
        if any(p.slow_obs is None for p in procs):
            raise ValueError(f"Missing required policy camera observations (expected {self._expected_camera_keys})")

        slow_batch = torch.stack([p.slow_obs for p in procs], dim=0)
        prompts = [p.prompt if p.prompt is not None else "" for p in procs]

        states: list[Any] | None = None
        if self._slow_accepts_state:
            if self._slow_requires_state:
                if any(p.norm_state is None for p in procs):
                    raise ValueError("Checkpoint Slow stage requires proprioceptive state in observation")
                states = [p.norm_state for p in procs]
            elif any(p.norm_state is not None for p in procs):
                if not all(p.norm_state is not None for p in procs):
                    raise ValueError("Cannot mix stateful and stateless observations in one batch")
                states = [p.norm_state for p in procs]

        fast_batch: Any = None
        if not self._fast_obs_is_noise or any(p.fast_obs is not None for p in procs):
            if any(p.fast_obs is None for p in procs):
                raise ValueError("Checkpoint Fast stage requires proprioceptive state in observation")
            fast_batch = torch.stack([p.fast_obs for p in procs], dim=0)

        chunks = self._duort.infer_batch(
            slow_batch,
            fast_batch,
            prompts=prompts,
            states=states,
            stream_ids=stream_ids,
            wait_slow=wait_slow,
            cpu=True,
        )
        return [self._postprocess_one(chunks[i], procs[i]) for i in range(len(procs))]

    # ------------------------------------------------------------------
    # PredictModelServer hooks (all invoked on self._model_thread)
    # ------------------------------------------------------------------

    def reset_episodes(self, rows: Rows) -> dict[int, Exception] | None:
        if not self._stateful_streams:
            return None
        torch = self._torch
        deployment = self._duort.deployment
        for rid in rows.ids.tolist():
            sid = int(rid)
            if deployment is not None:
                for fh in deployment.fast_shards:
                    reset_fn = getattr(fh, "reset_episode", None)
                    if callable(reset_fn):
                        reset_fn(sid)
            if self._slow_has_slot_state:
                self._duort.set_prompt(
                    _SCRUB_PROMPT,
                    state=torch.zeros(1, dtype=torch.float32),
                    stream_id=sid,
                )
            elif self._last_prompt[sid] is not None or self._processor.slow_state_input:
                self._duort.set_prompt(_SCRUB_PROMPT, stream_id=sid)
            self._last_prompt[sid] = None
            self._needs_slow_sync[sid] = True
        return None

    def predict(self, obs: Observation, row: Row) -> Action:
        batch_out = self.predict_batch(
            columns.stack([obs]),
            Rows(
                np.asarray([row.id], dtype=np.int64),
                np.asarray([row.step], dtype=np.int64),
                np.asarray([row.episode], dtype=object),
                np.zeros(1, dtype=np.int64),
            ),
        )
        return {"actions": batch_out["actions"][0]}

    def predict_batch(self, obs: Batch, rows: Rows) -> Batch:
        obs_list = columns.split(obs, len(rows))
        procs = [self._preprocess_one(o) for o in obs_list]

        if not self._stateful_streams:
            outputs: list[dict[str, Any]] = []
            cap = self._duort.num_streams
            for start in range(0, len(procs), cap):
                sub = procs[start : start + cap]
                actions_sub = self._run_sub_batch(sub, list(range(len(sub))), wait_slow=True)
                outputs.extend({"actions": act} for act in actions_sub)
            return columns.stack(outputs)

        # Per-episode stream ownership (async mode or stateful FastHead such as Reki).
        sids = [int(rid) for rid in rows.ids.tolist()]
        if self.mode == "sync":
            actions_all = self._run_sub_batch(procs, sids, wait_slow=True)
            for i, sid in enumerate(sids):
                self._last_prompt[sid] = procs[i].prompt if procs[i].prompt is not None else ""
                self._needs_slow_sync[sid] = False
            return columns.stack([{"actions": act} for act in actions_all])

        sync_idx: list[int] = []
        async_idx: list[int] = []
        for i, sid in enumerate(sids):
            prev_prompt = self._last_prompt[sid]
            eff_prompt = procs[i].prompt if procs[i].prompt is not None else (prev_prompt or "")
            must_sync = bool(rows[i].is_first) or self._needs_slow_sync[sid] or (eff_prompt != prev_prompt)
            (sync_idx if must_sync else async_idx).append(i)

        results: dict[int, np.ndarray] = {}
        for indices, wait_slow in ((sync_idx, True), (async_idx, False)):
            if not indices:
                continue
            sub_procs = [procs[i] for i in indices]
            sub_sids = [sids[i] for i in indices]
            sub_acts = self._run_sub_batch(sub_procs, sub_sids, wait_slow=wait_slow)
            for idx, sid, proc, act in zip(indices, sub_sids, sub_procs, sub_acts):
                self._last_prompt[sid] = proc.prompt if proc.prompt is not None else (self._last_prompt[sid] or "")
                self._needs_slow_sync[sid] = False
                results[idx] = act

        return columns.stack([{"actions": results[i]} for i in range(len(procs))])


if __name__ == "__main__":
    from vla_eval.model_servers.serve import run_server

    run_server(DuoRTModelServer)
