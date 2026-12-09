"""LIBERO-Dynamic: LIBERO tasks whose target objects keep moving (arXiv 2610.24579).

The scene, its physics and the success check are the authors' evaluation package (``libero_dynamic_eval_supplement``,
``code/``), imported as-is: item enumeration, the reviewed-old-physics setup, the platform motion updated every
physics substep, the held-arm latency advance and the robot freeze.  This adapter only maps them onto vla-eval's step
contract.  Timing policy (when the model is asked, when its chunk lands, what plays while the queue is empty) lives
on the model server; see ``vla_eval.model_servers.chunk_control``.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from vla_eval.benchmarks.base import StepBenchmark, StepResult
from vla_eval.render import configure_mujoco_render
from vla_eval.specs import (
    GRIPPER_CLOSE_POS,
    IMAGE_RGB,
    LANGUAGE,
    POSITION_DELTA,
    ROTATION_AA,
    STATE_EEF_POS_AA_GRIP,
    DimSpec,
)
from vla_eval.types import Action, EpisodeResult, Observation, Task

# The image's paths (docker/Dockerfile.libero_dynamic); override for a local install.
DEFAULT_CODE_DIR = os.environ.get("LIBERO_DYNAMIC_EVAL_CODE", "/app/libero_dynamic_eval_supplement/code")
DEFAULT_CONFIG_DIR = os.environ.get("LIBERO_DYNAMIC_CONFIG_DIR", "/app/LIBERO-Dynamic/libero/libero/dynamic_configs")

# The authors' paper-aligned evaluator flags (scripts/run_pi05_*_eval.py and the package README), minus the
# controller and policy, which belong to the model server.  ``--reviewed-old-physics`` then sets: preview route for
# every target, static-support contact with 1 mm clearance, 80 settle + 40 platform-hold + 10 warm-up + 40 moving steps.
_EVALUATOR_FLAGS = [
    "--reviewed-old-physics",
    "--control-freq",
    "20",
    "--camera-size",
    "256",
    "--keep-static-support-contact",
    "--static-support-clearance-m",
    "0.001",
    "--stop-on-success",
]


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """robosuite's quat2axisangle as the authors' client applies it (no antipodal flip, float32 out)."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(float(den), 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((quat[:3] * 2.0 * math.acos(float(quat[3]))) / den).astype(np.float32)


def _set_alpha_mps(node: Any, speed: float) -> int:
    """Overwrite every ``alpha_mps`` (the authors' speed launchers patch the level YAMLs this way)."""
    count = 0
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "alpha_mps":
                node[key] = speed
                count += 1
            else:
                count += _set_alpha_mps(value, speed)
    elif isinstance(node, list):
        for value in node:
            count += _set_alpha_mps(value, speed)
    return count


class LIBERODynamicBenchmark(StepBenchmark):
    """LIBERO-Dynamic: 40 LIBERO tasks × 3 motion families × 5 trajectories = 600 items per target speed.

    One task per item (``name`` = item id ``{suite}_task{NN}__{level}__traj{NN}``), one episode each.  Every episode
    starts from LIBERO init state 0, runs the authors' setup, then hands control to the model at 20 Hz (25 MuJoCo
    substeps of 2 ms) for at most 600 steps, ending at the first BDDL success.

    Observation: ``agentview`` and ``wrist`` at 256×256, rotated 180°, uint8; ``states`` = eef position, eef
    axis-angle, two gripper joint positions (8-D); the task language.

    Action (one control step): ``actions`` 7-D delta EEF + gripper, applied raw (no gripper discretization, as the
    authors' runtime).  Two optional keys carry the execution policy's world effects:

    * ``wait_s``: before the action, advance the world this many seconds of physics (2 ms substeps plus one shorter
      remainder) with the robot and gripper joints held (sync inference latency, not rounded to control steps);
    * ``hold_robot``: restore the robot and gripper joints around every substep of this step, so the arm stays put
      while objects move (the authors' ``--freeze-robot-on-underflow``, applied on empty-queue steps).

    Metrics: ``success`` (BDDL), ``diagnostics_ok`` (the authors' physical checks, reported separately and never
    used to filter success), ``hold_robot`` steps before / after the first other step (the authors' startup / steady
    underflow when the server holds on every empty-queue step, as ``ChunkControlServer`` does by default) and the
    total held-arm latency.

    Args:
        speed_mps: Target speed, written into every ``alpha_mps`` (paper: 0.03, 0.06, 0.09).
        levels: Motion families: ``l1`` linear, ``l2`` curvilinear, ``l3`` zigzag.
        traj_indices: Reviewed trajectories per task and family.
        init_state_id: LIBERO init state of every episode.
        seed: ``env.seed`` (only LIBERO's placement samplers, which the init state then overwrites).
        code_dir / config_dir: The evaluation package's ``code/`` and the level YAMLs.
    """

    render_backends = frozenset({"gpu", "cpu"})
    step_dt = 0.05  # control_freq 20

    @classmethod
    def configure_render(cls, mode: str) -> dict[str, str]:
        return configure_mujoco_render(mode)

    def __init__(
        self,
        speed_mps: float = 0.03,
        levels: list[str] | None = None,
        traj_indices: list[int] | None = None,
        init_state_id: int = 0,
        seed: int = 0,
        max_steps: int = 600,
        code_dir: str = DEFAULT_CODE_DIR,
        config_dir: str = DEFAULT_CONFIG_DIR,
    ) -> None:
        super().__init__()
        if not (isinstance(speed_mps, (int, float)) and speed_mps > 0):
            raise ValueError(f"speed_mps must be positive, got {speed_mps!r}")
        self.speed_mps = float(speed_mps)
        self.levels = list(levels or ["l1", "l2", "l3"])
        self.traj_indices = [int(t) for t in (traj_indices if traj_indices is not None else range(5))]
        self.init_state_id = int(init_state_id)
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self.code_dir = code_dir
        self.config_dir = config_dir
        self._args: Any = None
        self._items: dict[str, dict[str, Any]] = {}
        self._scratch: Path | None = None
        self._env: Any = None
        self._episode: Any = None
        self._language = ""
        self._diag: Any = None
        self._success = False
        self._held = {"startup": 0, "steady": 0}
        self._acted = False
        self._wait_total = 0.0

    # -- the authors' package --------------------------------------------------------------------------------------

    def _init(self) -> None:
        """Import the package and enumerate items exactly as ``realtime_eval.runner.main`` does (once)."""
        if self._args is not None:
            return
        import yaml

        if self.code_dir not in sys.path:
            sys.path.insert(0, self.code_dir)
        os.environ.setdefault("LIBERO_DYNAMIC_AUTO_FINALIZE", "false")
        import eval_dynamic_libero_style as legacy
        from realtime_eval.runner import build_parser

        self._scratch = Path(tempfile.mkdtemp(prefix="libero-dynamic-"))
        speed_dir = self._scratch / "speed_configs"
        speed_dir.mkdir()
        for src in sorted(Path(self.config_dir).glob("libero_dynamic_l*.yaml")):
            data = yaml.safe_load(src.read_text(encoding="utf-8"))
            if not _set_alpha_mps(data, self.speed_mps):
                raise ValueError(f"{src} has no alpha_mps to set")
            (speed_dir / src.name).write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))

        out = self._scratch / "run"
        argv = [
            "--config-dir",
            str(speed_dir),
            "--output-dir",
            str(out),
            "--levels",
            *self.levels,
            "--traj-indices",
            *map(str, self.traj_indices),
            "--init-state-id",
            str(self.init_state_id),
            "--seed",
            str(self.seed),
            "--max-steps",
            str(self.max_steps),
            "--object-speed-mps",
            str(self.speed_mps),
            *_EVALUATOR_FLAGS,
        ]
        args = build_parser().parse_args(argv)
        legacy.apply_reviewed_old_physics_profile(args)
        args.output_dir = out.resolve()
        paths = legacy.write_effective_config_files(speed_dir, args.output_dir, args.levels, args)
        items = legacy.build_items(
            args.output_dir / "effective_dynamic_configs",
            args.levels,
            args.traj_indices,
            keep_static_support_contact=bool(args.keep_static_support_contact),
            static_support_clearance_m=float(args.static_support_clearance_m),
            config_path_by_level=paths,
        )
        self._items = {item["item_id"]: item for item in items}
        self._args = args

    def get_tasks(self) -> list[Task]:
        self._init()
        return [
            {
                "name": item_id,
                "suite": item["suite"],
                "task_id": item["task_id"],
                "level": item["level"],
                "traj_index": item["traj_index"],
                "speed_mps": self.speed_mps,
            }
            for item_id, item in self._items.items()
        ]

    # -- episode ---------------------------------------------------------------------------------------------------

    def cleanup(self) -> None:
        self._close_env()
        if self._scratch is not None:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch, self._args = None, None

    def _close_env(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None

    def reset(self, task: Task) -> Any:
        """A fresh env per item (its dynamic config is read at construction), then the authors' setup."""
        self._init()
        import eval_dynamic_libero_style as legacy
        from libero.libero.envs import OffScreenRenderEnv
        from realtime_eval.runtime import RealtimeEpisode

        self._close_env()
        item = self._items[task["name"]]
        args = self._args
        episode = RealtimeEpisode(item, args, worker_slot=0)
        episode._configure_env_selection()
        suite, libero_task, bddl = legacy.task_bddl(item["suite"], item["task_id"])
        init_states = suite.get_task_init_states(item["task_id"])
        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_heights=int(args.camera_size),
            camera_widths=int(args.camera_size),
            control_freq=int(args.control_freq),
        )
        self._env = env
        if args.seed is not None:
            env.seed(int(args.seed))
        obs, *_ = episode._setup_world(env, init_states[int(args.init_state_id)])
        self._episode = episode
        self._language = str(libero_task.language)
        self._diag = legacy.init_diag_state(env, args)
        self._success = False
        self._held = {"startup": 0, "steady": 0}
        self._acted = False
        self._wait_total = 0.0
        self._recorder.record_video(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        return obs

    def step(self, action: Action) -> StepResult:
        import eval_dynamic_libero_style as legacy
        from realtime_eval import runtime

        env, episode = self._env, self._episode
        assert env is not None and episode is not None
        raw = np.asarray(action.get("actions", action.get("action")), dtype=np.float32).reshape(-1)
        if raw.shape != (7,):
            raise ValueError(f"expected a 7-D action, got shape {raw.shape}")
        wait_s = float(action.get("wait_s") or 0.0)
        if not (math.isfinite(wait_s) and wait_s >= 0):
            raise ValueError(f"wait_s must be a finite non-negative number, got {wait_s!r}")
        hold = bool(action.get("hold_robot", False))
        if wait_s > 0:
            self._wait_total += episode._apply_sync_latency(env, wait_s)
        hold_state = runtime._capture_robot_hold_state(env) if hold else []
        if hold_state:
            obs, _reward, done, info = runtime._step_with_robot_hold(episode._step_env, env, raw, hold_state)
        else:
            obs, _reward, done, info = episode._step_env(env, raw)
        if hold:
            self._held["steady" if self._acted else "startup"] += 1
        else:
            self._acted = True
        self._success = bool(done) or bool(env.check_success())
        if episode.use_preview:
            legacy.update_preview_compatible_diagnostics(
                env, self._diag, episode.preview_states, episode.preview_elapsed
            )
        else:
            legacy.update_diagnostics(env, self._diag)
        self._recorder.record_video(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        self._recorder.record_step(
            success=self._success,
            action=raw,
            hold_robot=hold,
            wait_s=wait_s,
            state=self._state(obs).astype(np.float32),
        )
        return StepResult(obs=obs, reward=float(self._success), done=self._success, info=info)

    @staticmethod
    def _state(obs: dict[str, Any]) -> np.ndarray:
        return np.concatenate(
            (
                np.asarray(obs["robot0_eef_pos"]),
                _quat2axisangle(obs["robot0_eef_quat"]),
                np.asarray(obs["robot0_gripper_qpos"]),
            )
        )

    def make_obs(self, raw_obs: Any, task: Task) -> Observation:
        return {
            "images": {
                "agentview": np.ascontiguousarray(raw_obs["agentview_image"][::-1, ::-1]),
                "wrist": np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"][::-1, ::-1]),
            },
            "states": self._state(raw_obs),
            "task_description": self._language,
        }

    def get_step_result(self, step_result: StepResult) -> EpisodeResult:
        import eval_dynamic_libero_style as legacy

        diag = legacy.summarize_diagnostics(self._diag, self._args) if self._diag is not None else {}
        return {
            "success": self._success,
            "diagnostics_ok": bool(diag.get("ok", False)),
            "startup_hold_steps": self._held["startup"],
            "steady_hold_steps": self._held["steady"],
            "sync_latency_s": round(self._wait_total, 6),
        }

    def get_metric_keys(self) -> dict[str, str]:
        return {
            "success": "mean",
            "diagnostics_ok": "mean",
            "startup_hold_steps": "mean",
            "steady_hold_steps": "sum",
            "sync_latency_s": "mean",
        }

    def get_metadata(self) -> dict[str, Any]:
        return {"max_steps": self.max_steps, "max_episodes_per_task": 1, "speed_mps": self.speed_mps}

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {"position": POSITION_DELTA, "rotation": ROTATION_AA, "gripper": GRIPPER_CLOSE_POS}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        return {"agentview": IMAGE_RGB, "wrist": IMAGE_RGB, "state": STATE_EEF_POS_AA_GRIP, "language": LANGUAGE}
