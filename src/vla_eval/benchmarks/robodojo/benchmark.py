"""RoboDojo benchmark adapter (Isaac Lab, dual ARX-X5).

RoboDojo (https://github.com/RoboDojo-Benchmark/RoboDojo, arXiv:2607.04434) evaluates
bimanual manipulation policies on 42 simulation tasks across five capability dimensions.
This adapter drives RoboDojo's native ``EvalEnv`` (scene/reward/reset/observation managers)
directly and leaves model communication to vla-eval, following upstream's eval loop
(``src/eval_client/main.py`` at d419d61; line numbers below refer to it):

* A task's layouts ``Assets/Eval_Layout/RoboDojo/<config>/<seed>/<task>_<n>.json`` form a queue in id
  order. Between rounds, close the used scene. Reset onto the next ``min(num_envs, episodes still to
  count)`` ids, padding the rest with ``None`` (main.py:369-378, 487-492).
* Skip layouts that do not settle or become unstable (eval_env.py:286-316, 541-551). Refill PhysX-broken
  slots and rerun the round without reset-unstable siblings (main.py:443-478).
* Other batch exceptions count as zero for each assigned stable layout (eval_env.py:1022-1046).
  Infrastructure, result-store and scene close failures stop the current process (main.py:403-441, 472, 492).
* A round's episodes end together and score like ``run_eval()`` (eval_env.py:908-961): ``score`` is 1.0 on
  success, else the task's process score / 100. The queue running dry ends the remaining episodes uncounted.
* Sharded runs resume past layout IDs committed to SQLite. A fatal PhysX restart can replay unstable
  layouts from the interrupted round (unlike the native manifest, eval_env.py:805-840).

A task's episodes stay in one process (``task_exclusive``). Kit holds one EvalEnv, so the next task closes the last
one first; ``close()`` only works on the thread that built the env, so all Kit calls run on one process-wide thread.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import numpy as np
from websockets.exceptions import WebSocketException

from vla_eval import columns
from vla_eval.benchmarks.base import ScoredFailure, VectorBenchmarkAbort, VectorStepBenchmark
from vla_eval.benchmarks.video import head_wrists_frame
from vla_eval.recording import EpisodeRecorder
from vla_eval.runners.base import EnvUnusableError, EpisodeSkipped
from vla_eval.specs import EE_POSE_DUAL_WXYZ, IMAGE_RGB, LANGUAGE, STATE_EE_POSE_DUAL_WXYZ, STATE_JOINT, DimSpec
from vla_eval.types import Batch, EpisodeResult, Task

logger = logging.getLogger(__name__)

DEFAULT_TASKS = ["stack_blocks"]
# Dual ARX-X5 for all 42 tasks: left arm (6), left gripper (1), right arm (6), right
# gripper (1). The Franka in the three competition tasks is scripted, not policy-driven.
ACTION_DIMS = (6, 1, 6, 1)
ACTION_DIM = sum(ACTION_DIMS)
# action_type -> (action dims, EvalEnv arm key, action column, state column); gripper keys are shared.
ACTION_LAYOUTS = {
    "joint": (ACTION_DIMS, "arm_joint_state", "actions", "state"),
    "ee": ((7, 1, 7, 1), "ee_pose", "ee_pose", "ee_state"),  # pose [x, y, z, qw, qx, qy, qz] per arm
}
# Safety cap above the largest per-task ``step_lim`` (fasten_screws: 1900) so
# the harness never truncates an episode before RoboDojo's own limit ends it.
DEFAULT_MAX_STEPS = 2000
# Upstream caps ``*_random`` (clutter) tasks at ``sim.scene.clutter_env_limit`` envs (pipeline_utils.py:57-64).
RANDOM_TASK_MAX_ENVS = 5
# Planner config the policy arms' IK reads; every task drives dual X5 (the competition Franka has no planner).
CUROBO_CONFIG = Path("Assets") / "Robots" / "x5" / "curobo.yml"

_T = TypeVar("_T")


def _close_scene(env: Any) -> None:
    """Upstream closes the previous scene outside the next batch's failure handler."""
    try:
        env.close()
    except Exception as exc:
        raise VectorBenchmarkAbort(f"RoboDojo failed to close the previous scene: {exc}") from exc


def _is_infra_error(exc: Exception) -> bool:
    # main.py:_is_fatal_infra_error. ConnectionError and TimeoutError are OSError subclasses.
    return isinstance(exc, (ImportError, OSError, WebSocketException)) or type(exc).__name__ == "ResultStoreError"


class _Kit:
    """Process-wide: one SimulationApp, its PhysX monitor, the thread every Kit call runs on (``close()`` deadlocks
    off the env's creating thread), and the open EvalEnv of whichever instance built it last."""

    app: Any = None
    monitor: Any = None
    thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robodojo-env")
    env: Any = None


class _NoopModelClient:
    """Stand-in for RoboDojo's legacy WebSocket policy client.

    ``EvalEnv`` opens a policy connection during construction and pings it on
    every ``reset()``; vla-eval owns the model connection, so both become no-ops.
    """

    def __init__(self, **_: Any) -> None:
        pass

    def call(self, **_: Any) -> None:
        return None


class RoboDojoBenchmark(VectorStepBenchmark):
    """Run RoboDojo tasks, ``num_envs`` envs per ``EvalEnv``.

    Args:
        num_envs: Envs per round. Upstream runs 1 for policies whose ``deploy.yml`` sets
            ``eval_batch: false``, else ``sim_config.yml``'s 10; ``*_random`` tasks take at most 5.
        root: RoboDojo checkout inside the container.
        tasks: Task module names under ``task/RoboDojo/tasks``.
        env_config: Eval config basename under ``env_cfg`` (default ``arx_x5``).
        camera_names: Optional subset of RoboDojo camera keys to expose.
        send_state: Include concatenated proprioceptive state in observations.
        seed: Published ``Eval_Layout`` group.
        enable_planner: Build RoboDojo's cuRobo planners. Joint-space VLA
            evaluation never uses them (even the Franka competition arm replays
            pkl trajectories), and the public assets ship only ``curobo_tmp.yml``
            templates, so enabling this requires generating ``curobo.yml`` first.
            Forced on for ``action_type="ee"``, whose actions go through cuRobo IK.
        stream_upstream_videos: Keep RoboDojo's own per-camera ffmpeg episode
            streams (written under ``<root>/eval_result``). Off by default —
            vla-eval's recorder owns video capture.
        action_type: ``"joint"`` (14-D absolute joints) or ``"ee"`` (16-D end-effector
            poses), as XPolicyLab's ``action_type``.
    """

    partial_reset: ClassVar[bool] = False
    hard_exit: ClassVar[bool] = True  # Kit segfaults in interpreter teardown (omni.graph.core)
    task_exclusive: ClassVar[bool] = True
    _ALL_RECORD_FIELDS = frozenset({"reward", "done", "success"})

    def __init__(
        self,
        num_envs: int = 1,
        root: str = "/workspace/RoboDojo",
        tasks: list[str] | None = None,
        env_config: str = "arx_x5",
        camera_names: list[str] | None = None,
        send_state: bool = True,
        seed: int = 0,
        enable_planner: bool = False,
        stream_upstream_videos: bool = False,
        action_type: str = "joint",
    ) -> None:
        if action_type not in ACTION_LAYOUTS:
            raise ValueError(f"Invalid action_type: {action_type!r}")
        task_names = list(tasks or DEFAULT_TASKS)
        if num_envs > RANDOM_TASK_MAX_ENVS and any(name.endswith("_random") for name in task_names):
            if not all(name.endswith("_random") for name in task_names):
                raise ValueError("RoboDojo: list *_random tasks apart, they run at most 5 envs")
            logger.warning("RoboDojo: *_random tasks run %d envs, not %d (upstream)", RANDOM_TASK_MAX_ENVS, num_envs)
            num_envs = RANDOM_TASK_MAX_ENVS
        super().__init__(num_envs)
        self._root = Path(root).resolve()
        self._task_names = task_names
        self._env_config = env_config
        self._camera_names = camera_names
        self._send_state = send_state
        self._seed = int(seed)
        self._enable_planner = bool(enable_planner) or action_type == "ee"
        self._action_type = action_type
        self._action_dims, arm, self._action_key, self._state_key = ACTION_LAYOUTS[action_type]
        self._keys = (f"left_{arm}", "left_ee_joint_state", f"right_{arm}", "right_ee_joint_state")
        self._stream_upstream_videos = bool(stream_upstream_videos)
        self._env: Any = None
        self._scene_used = False  # reset since the env (re)launched its scene; see _fresh_scene
        self._task_name = ""
        self._eval_num = 0
        self._used: dict[str, set[int]] = {}  # task -> layouts counted or skipped before this process (resume)
        self._queue: list[int] = []  # the task's layouts not taken yet, in id order
        self._rerun: list[int | None] | None = None  # the round to rerun after a PhysX break
        # The running round: layout per env, slots, recorders, why a slot does not count, results at its end.
        self._seeds: list[int | None] = []
        self._slots: list[int] = []
        self._recorders: dict[int, EpisodeRecorder] = {}
        self._skips: dict[int, EpisodeSkipped] = {}
        self._results: dict[int, EpisodeResult | ScoredFailure] = {}
        self._obs: dict[int, Any] = {}  # latest raw observation per slot

    # -----------------------------------------------------------------
    # Isaac app + env construction
    # -----------------------------------------------------------------

    def _launch_app(self) -> None:
        if _Kit.app is not None:
            return
        # Both trees ship a top-level ``utils``; RoboDojo's must precede XPolicyLab's (subset
        # load_file). The image bakes PYTHONPATH=<root>, so force-reposition, don't skip-if-present.
        for import_root in (self._root / "XPolicyLab", self._root):
            path = str(import_root)
            if path in sys.path:
                sys.path.remove(path)
            sys.path.insert(0, path)
        # Upstream writes eval_result/ relative to the checkout; the harness output_dir
        # is already pinned absolute before benchmarks run (cli/main.py), so chdir is safe.
        os.chdir(self._root)
        # Isaac Lab swaps the root log handlers for a WARNING-level one at every sim launch; keep the
        # harness's INFO lines (episode progress, reset timing) on the handlers the CLI set up.
        harness_logger, root_handlers = logging.getLogger("vla_eval"), logging.getLogger().handlers
        if root_handlers and not harness_logger.handlers:
            for handler in root_handlers:
                harness_logger.addHandler(handler)
            harness_logger.propagate = False

        # Upstream's PhysX monitor tees stdout/stderr, so it starts before Kit (main.py:118-128); started for every
        # process, so any later task may use it, and only tasks with articulations read it, as upstream.
        from src.eval_client.physx_warning_monitor import get_monitor

        _Kit.monitor = get_monitor()
        _Kit.monitor.start(enabled=True)

        # AppLauncher must run before any module that imports Isaac/Omniverse.
        from isaaclab.app import AppLauncher

        from env.camera_manager.capture.render_sync import zero_delay_kit_args

        # Same kit extensions as upstream eval_policy.sh; naming them explicitly keeps Kit from consulting remote
        # registries at startup. Zero-delay settings make camera frames match physics, as main.py:131-133.
        kit_args = "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera " + zero_delay_kit_args()

        # Kit boots on a worker thread (the main thread would lose the harness asyncio loop),
        # and signal handlers register only on the main thread — mute Isaac's SIGINT hook.
        import signal
        import threading

        original_signal = signal.signal
        if threading.current_thread() is not threading.main_thread():
            setattr(signal, "signal", lambda *args, **kwargs: None)
        try:
            launcher = AppLauncher(headless=True, enable_cameras=True, kit_args=kit_args)
        finally:
            setattr(signal, "signal", original_signal)
        _Kit.app = launcher.app

    def _task_config_path(self, task_name: str) -> str:
        if not self._root.is_dir():
            raise FileNotFoundError(f"RoboDojo checkout not found: {self._root}")
        if str(self._root) not in sys.path:
            sys.path.insert(0, str(self._root))  # _launch_app orders it for good
        from env.global_configs import BENCHMARK, ROOT_DIR

        task_registry = __import__(f"task.{BENCHMARK}.task_registry", fromlist=["task_config_path"])
        return task_registry.task_config_path(str(Path(ROOT_DIR) / "task" / BENCHMARK / "config"), task_name)

    def _build_env(self, task_name: str) -> Any:
        import yaml

        task_cfg_path = self._task_config_path(task_name)
        # Upstream monitors PhysX for tasks whose config has articulations (main.py:91-105).
        monitor = bool((yaml.safe_load(Path(task_cfg_path).read_text()) or {}).get("Articulation"))
        self._launch_app()
        from omegaconf import OmegaConf

        from env.global_configs import ENV_CONFIG_PATH

        import src.eval_client.eval_env as eval_env_module
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization, resolve_random_task_num_envs

        # Mirror upstream src/eval_client/main.py::main() config assembly.
        config_path = Path(ENV_CONFIG_PATH)
        eval_cfg = load_yaml(str(config_path / f"{self._env_config}.yml"))
        eval_cfg.update(
            {
                "task_name": task_name,
                "num_envs": self.num_envs,
                "device_id": 0,
                "eval_batch": self.num_envs > 1,  # only picks run_eval's policy loop, which the harness replaces
                "policy_name": "vla_eval",
                "additional_info": "vla_eval",
                "seed": self._seed,
                "physx_monitor_enabled": monitor,
            }
        )
        cfg = OmegaConf.create(
            {
                "sim": load_yaml(str(config_path / "sim" / f"{eval_cfg['config']['sim']}.yml")),
                "scene": load_yaml(str(config_path / "scene" / f"{eval_cfg['config']['scene']}.yml")),
                "camera": load_yaml(str(config_path / "camera" / f"{eval_cfg['config']['camera']}.yml")),
                "robot": load_yaml(str(config_path / "robot" / f"{eval_cfg['config']['robot']}.yml")),
                "task_env": load_yaml(task_cfg_path),
                # EvalEnv requires a deploy section during construction; the
                # legacy client it configures is replaced with a no-op below.
                "deploy_cfg": {"port": 1, "host": "127.0.0.1", "policy_name": "vla_eval"},
                "eval_cfg": eval_cfg,
            }
        )
        if resolve_random_task_num_envs(task_name, self.num_envs, cfg.sim) != self.num_envs:
            raise ValueError(f"RoboDojo: {task_name} takes fewer than {self.num_envs} envs upstream")
        OmegaConf.update(cfg, "sim.scene.num_envs", self.num_envs, force_add=True)
        cfg = process_randomization(cfg)
        cfg, eval_num = process_config(cfg, task_name=task_name)
        if not self._enable_planner:
            for robot_cfg in cfg.robot.robots:
                robot_cfg["need_planner"] = False
        OmegaConf.update(
            cfg,
            "camera.default_frequency",
            eval_cfg.get("observation", {}).get("collect_freq", 0),
            force_add=True,
        )
        cfg.sim.seed = [0] * self.num_envs

        # Keep EvalEnv from opening its legacy policy connection while it is
        # being constructed; the harness connection is authoritative.
        eval_env_module.WsModelClient = _NoopModelClient
        self._check_utils_resolution()
        env = eval_env_module.create_eval_env(cfg, _Kit.app)
        env.model_client = _NoopModelClient()
        # Instance attributes shadow the methods. vla-eval's recorder owns capture: skip EvalEnv's own per-camera
        # ffmpeg streams, but keep the final frame is_episode_end() grabs for an env that just ended.
        stream = env._stream_vision if self._stream_upstream_videos else None

        def stream_vision(env_idx: int, frame: Any) -> None:
            if stream is not None:
                stream(env_idx, frame)
            if env.end_flag[env_idx]:
                self._obs[env_idx] = frame

        env._stream_vision = stream_vision
        if not self._stream_upstream_videos:
            env.save_video = lambda *args, **kwargs: None

        info = env.robot_action_dim_info
        actual_dims = tuple(dim for pair in zip(info["arm_dim"], info["ee_dim"]) for dim in pair)
        if actual_dims != ACTION_DIMS:
            raise RuntimeError(f"RoboDojo embodiment reports action dims {actual_dims}, expected {ACTION_DIMS}")
        used = self._used.get(task_name, set())
        self._queue = [i for i in env.seed_manager.seed_list if i not in used]
        self._eval_num = int(eval_num)
        logger.info(
            "RoboDojo env built: task=%s num_envs=%d step_lim=%s eval_num=%s layout_group=%s layouts left=%d/%d",
            task_name,
            self.num_envs,
            getattr(env, "step_lim", "?"),
            eval_num,
            self._seed,
            len(self._queue),
            len(env.seed_manager.seed_list),
        )
        return env

    def _check_utils_resolution(self) -> None:
        """Fail fast if ``utils.load_file`` resolved to the wrong tree.

        Both RoboDojo and XPolicyLab ship a ``utils`` namespace package;
        XPolicyLab's ``load_file`` is a subset (no load_object_metadata /
        load_desc_info / load_pkl) that produces confusing NameErrors deep in
        layout loading if it wins the sys.path race (see ``_launch_app``).
        """
        import utils.load_file as load_file_module

        expected = (self._root / "utils" / "load_file.py").resolve()
        actual = Path(getattr(load_file_module, "__file__", "")).resolve()
        if actual != expected:
            raise RuntimeError(
                f"utils.load_file resolved to {actual}, expected {expected}; "
                "sys.path ordering is broken (RoboDojo root must precede XPolicyLab)"
            )

    # -----------------------------------------------------------------
    # VectorStepBenchmark interface
    # -----------------------------------------------------------------

    def get_tasks(self) -> list[Task]:
        missing = [
            name
            for name in self._task_names
            if not (self._root / "task" / "RoboDojo" / "tasks" / f"{name}.py").is_file()
        ]
        if missing:
            raise FileNotFoundError(f"RoboDojo task modules not found under {self._root}: {missing}")
        if self._enable_planner:
            self._check_curobo_config()
        return [{"name": name, "suite": "robodojo"} for name in self._task_names]

    def _check_curobo_config(self) -> None:
        """Fail at run start, not after Isaac Sim boots, if ``curobo.yml`` is missing or made for another root."""
        import yaml

        path = self._root / CUROBO_CONFIG
        config = yaml.safe_load(path.read_text()) if path.is_file() else None
        urdf = (((config or {}).get("robot_cfg") or {}).get("kinematics") or {}).get("urdf_path")
        if not urdf or not Path(urdf).is_file():  # also catches a leftover ${ASSETS_PATH}
            raise FileNotFoundError(
                f"RoboDojo planner config {path} is missing or its urdf_path {urdf!r} does not exist; generate it "
                "from curobo_tmp.yml (see 'End-effector actions' in configs/benchmarks/robodojo/README.md)"
            )

    def resume(self, results: list[dict[str, Any]]) -> None:
        for r in results:
            metrics = r["metrics"]
            ids = metrics.get("layout_ids", [metrics["layout_id"]] if "layout_id" in metrics else [])
            self._used.setdefault(r["task_name"], set()).update(ids)

    def reset(self, slots: list[int], tasks: list[Task], recorders: list[EpisodeRecorder]) -> Batch | None:
        return self._on_env_thread_blocking(self._reset, slots, tasks, recorders)

    def step(self, slots: list[int], actions: Batch) -> tuple[Batch, np.ndarray]:
        return self._on_env_thread_blocking(self._step, slots, actions)

    def result(self, slot: int) -> EpisodeResult | ScoredFailure:
        if slot not in self._skips and slot not in self._results:  # max_steps cut the round: a failure
            self._on_env_thread_blocking(self._end_round, self._env)
        if slot in self._skips:
            raise self._skips[slot]
        return self._results[slot]

    # -- on the env thread ------------------------------------------------

    def _ensure_env(self, task_name: str) -> Any:
        if self._env is not None and task_name == self._task_name:
            return self._env
        if _Kit.env is not None:  # Kit holds one EvalEnv: close the last task's, as upstream closes between rounds
            started = time.monotonic()
            _close_scene(_Kit.env)
            _Kit.env = None
            logger.info(
                "RoboDojo closed %s's env in %.1fs", self._task_name or "another task", time.monotonic() - started
            )
        self._env, self._task_name = None, task_name
        self._scene_used, self._rerun = False, None
        self._env = _Kit.env = self._build_env(task_name)
        return self._env

    def _reset(self, slots: list[int], tasks: list[Task], recorders: list[EpisodeRecorder]) -> Batch | None:
        names = {str(task["name"]) for task in tasks}
        if len(names) != 1:
            raise RuntimeError(f"RoboDojo: one round runs one task, got {sorted(names)}")
        env = self._ensure_env(names.pop())
        if max(int(task.get("episode_idx", 0)) for task in tasks) >= self._eval_num:
            raise ValueError(f"RoboDojo: {self._task_name} counts {self._eval_num} episodes; lower episodes_per_task")
        self._slots, self._recorders = list(slots), dict(zip(slots, recorders))
        self._skips, self._results, self._obs = {}, {}, {}
        if self._rerun is None and not self._queue:
            raise EpisodeSkipped(f"{self._task_name} has no layout left", retry=False)
        self._fresh_scene(env)
        if self._rerun is not None:
            seeds, self._rerun = self._rerun, None
        else:  # upstream's seed_manager.get_seeds (seed_manager.py:66-81)
            taken, self._queue = self._queue[: len(slots)], self._queue[len(slots) :]
            seeds = [None] * self.num_envs
            for slot, layout in zip(sorted(slots), taken):
                seeds[slot] = layout
        self._seeds = seeds
        started = time.monotonic()
        if env.physx_monitor_enabled:
            _Kit.monitor.reset()
        try:
            env.reset(seed=seeds)
            # As run_eval() (eval_env.py:908-920): rewards, then the process-score checks (registered before
            # stepping, or they score 0), then the support arm's first move, then the policy loop's first check.
            env.run_reward()
            if hasattr(env, "get_score"):
                env.get_score()
            running = env.get_running_env_idx_list()
            if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
                for env_idx in running:
                    env.query_support_arm_traj(env_idx=env_idx)
            env.is_episode_end()
            raw = env.get_obs_batch(env.get_running_env_idx_list()) or env.get_obs_batch(slots)
        except Exception as exc:
            self._round_failed(exc)
            return None
        logger.info("RoboDojo round %s reset in %.1fs; running envs %s", seeds, time.monotonic() - started, running)
        # A slot not running (unsettled, or every env done already) still needs an observation.
        self._obs.update({o["env_idx"]: o for o in raw})
        for slot in slots:
            if seeds[slot] is None:
                # A PhysX rerun can leave a hole even with fresh layouts still queued.
                self._skips[slot] = EpisodeSkipped("no layout assigned", retry=bool(self._queue))
            elif slot not in running:  # not settled, or invalid (eval_env.py:770-780)
                self._skips[slot] = EpisodeSkipped(
                    f"layout {seeds[slot]} did not settle", metrics={"layout_ids": [seeds[slot]]}
                )
            else:
                self._recorders[slot].record_video(self._extract_frame(self._obs.get(slot)))
        return self._obs_batch(slots)

    def _step(self, slots: list[int], actions: Batch) -> tuple[Batch, np.ndarray]:
        env = self._env
        for slot in set(self._slots) - set(slots):  # the harness ended its episode (a model error): it stops here
            env.end_flag[slot], env.success[slot] = True, False
        self._slots = list(slots)
        rows = dict(zip(slots, columns.split(actions, len(slots))))
        live = [s for s in slots if not env.end_flag[s]]
        try:
            if live:
                env.take_action_batch([self._unflatten_action(rows[s].get(self._action_key)) for s in live], live)
            env.is_episode_end()
            raw = env.get_obs_batch(env.get_running_env_idx_list())
            done = all(env.end_flag)
            if done:
                self._end_round(env)
        except Exception as exc:
            self._round_failed(exc)
            return {}, np.ones(len(slots), dtype=bool)
        self._obs.update({o["env_idx"]: o for o in raw})
        for slot in live:
            success = bool(env.end_flag[slot] and env.success[slot])
            self._recorders[slot].record_video(self._extract_frame(self._obs[slot]))
            self._recorders[slot].record_step(reward=float(success), done=bool(env.end_flag[slot]), success=success)
        return self._obs_batch(slots), np.full(len(slots), done)

    def _obs_batch(self, slots: list[int]) -> Batch:
        """Each slot's latest observation; one without any shows another slot's (it is skipped anyway)."""
        fallback = next(iter(self._obs.values()))
        return columns.stack([self.make_obs(self._obs.get(s, fallback), {"name": self._task_name}) for s in slots])

    def _end_round(self, env: Any) -> None:
        """Count the round as ``run_eval()`` does (eval_env.py:935-961)."""
        scores = env.reward_manager.get_score() if hasattr(env, "get_score") else None
        for slot in self._slots:
            if slot in self._skips:
                continue
            layout = int(self._seeds[slot])  # type: ignore[arg-type]
            if slot in env.unstable_envs:
                self._skips[slot] = EpisodeSkipped(
                    f"layout {layout} flagged unstable mid-episode", metrics={"layout_ids": [layout]}
                )
                continue
            success = bool(env.end_flag[slot] and env.success[slot])
            score = 1.0 if success else (float(scores[slot]) / 100.0 if scores is not None else 0.0)
            self._results[slot] = {"success": success, "score": score, "layout_id": layout}

    def _round_failed(self, exc: Exception) -> None:
        """Return with per-slot results, or raise to skip the round, restart the shard or abort the run."""
        real = [s for s in self._seeds if s is not None]
        name = type(exc).__name__
        if name == "UnStableError":
            raise EpisodeSkipped(f"no layout of {real} settled", metrics={"layout_ids": real}) from exc
        if name == "ResultStoreError":
            raise VectorBenchmarkAbort(str(exc)) from exc

        monitor = _Kit.monitor if self._env.physx_monitor_enabled else None
        if name == "PhysXFatalError" or (monitor is not None and monitor.is_fatal()):
            raise EnvUnusableError(f"RoboDojo: PhysX died ({exc}); a fresh process redoes the round") from exc
        broken = getattr(exc, "broken_envs", None) if name == "PhysXBrokenError" else None
        if broken is None:
            broken = monitor.get_broken_envs() if monitor is not None else set()
        assigned = self._env.current_env_seed_map
        broken = set(broken).intersection(assigned)
        if broken:
            # Only replay layouts that reset actually assigned. Leave unstable siblings empty.
            rerun: list[int | None] = [None] * self.num_envs
            spent = []
            for slot, seed in sorted(assigned.items()):
                if slot in broken or seed in self._env.unstable_seeds:
                    spent.append(seed)
                    if slot in broken and self._queue:
                        rerun[slot] = self._queue.pop(0)
                else:
                    rerun[slot] = seed
            self._rerun = rerun if any(seed is not None for seed in rerun) else None
            raise EpisodeSkipped(
                f"PhysX broke envs {sorted(broken)}: layouts {spent} spent, rerun {self._rerun}",
                metrics={"layout_ids": spent},
            ) from exc
        if name == "PhysXBrokenError":
            raise EpisodeSkipped("PhysX break outside active slots", metrics={"layout_ids": real}) from exc
        if _is_infra_error(exc):
            raise VectorBenchmarkAbort(str(exc)) from exc

        logger.warning("RoboDojo round %s failed for %s", self._seeds, self._task_name, exc_info=exc)
        # record_batch_failure includes stable slots even if they finished before the exception.
        detail = f"{name}: {exc}"[:500]
        for slot in self._slots:
            seed = self._seeds[slot]
            if seed is None:
                self._skips[slot] = EpisodeSkipped("no layout assigned", retry=bool(self._queue))
            elif assigned.get(slot) != seed or slot in self._env.unstable_envs:
                self._skips[slot] = EpisodeSkipped(
                    f"layout {seed} unstable or unassigned", metrics={"layout_ids": [seed]}
                )
            else:
                self._results[slot] = ScoredFailure(detail, {"layout_id": seed})

    def _fresh_scene(self, env: Any) -> None:
        """Close a used scene so the next ``env.reset()`` relaunches it, as upstream does per round."""
        if not self._scene_used:
            self._scene_used = True
            return
        started = time.monotonic()
        _close_scene(env)
        logger.info("RoboDojo closed the used scene in %.1fs", time.monotonic() - started)

    def _unflatten_action(self, values: Any) -> dict[str, np.ndarray]:
        flat = np.asarray(values, dtype=np.float32).reshape(-1)
        if flat.size != sum(self._action_dims):
            raise ValueError(f"RoboDojo expects {sum(self._action_dims)} action values, got {flat.size}")
        return dict(zip(self._keys, np.split(flat, np.cumsum(self._action_dims)[:-1])))

    @staticmethod
    def _to_rgb(image: Any) -> np.ndarray:
        array = np.asarray(image)
        if array.dtype != np.uint8:
            if array.size and float(np.nanmax(array)) <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(array[..., :3])

    def _extract_frame(self, raw_obs: Any) -> np.ndarray | None:
        vision = (raw_obs.get("vision") or {}) if isinstance(raw_obs, dict) else {}
        frames = [vision.get(name) for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")]
        return head_wrists_frame(
            *(self._to_rgb(c["color"]) if isinstance(c, dict) and "color" in c else None for c in frames)
        )

    def make_obs(self, raw_obs: Any, task: Task) -> dict[str, Any]:
        vision = raw_obs.get("vision") or {}
        camera_names = self._camera_names or list(vision)
        images: dict[str, np.ndarray] = {}
        for name in camera_names:
            camera = vision.get(name)
            if isinstance(camera, dict) and "color" in camera:
                images[name] = self._to_rgb(camera["color"])
        if not images:
            raise RuntimeError(f"RoboDojo observation has no RGB cameras; available: {list(vision)}")
        obs: dict[str, Any] = {
            "images": images,
            "task_description": str(raw_obs.get("instruction") or str(task["name"]).replace("_", " ")),
        }
        if self._send_state and isinstance(raw_obs.get("state"), dict):
            obs[self._state_key] = self._pack_state(raw_obs["state"])
        return obs

    def _pack_state(self, state: dict[str, Any]) -> np.ndarray:
        """XPolicyLab's packing: [left arm joints (6) or pose (7), left gripper (1), right arm, right gripper (1)]."""
        keys = self._keys if self._action_type == "ee" or all(k in state for k in self._keys) else tuple(state)
        return np.concatenate([np.asarray(state[k], dtype=np.float32).reshape(-1) for k in keys])

    def get_metric_keys(self) -> dict[str, str]:
        return {"success": "mean", "score": "mean"}

    def get_error_metrics(self) -> dict[str, float]:
        return {"score": 0.0}

    def get_metadata(self) -> dict[str, Any]:
        return {
            "max_steps": DEFAULT_MAX_STEPS,
            "suite": "robodojo",
            "embodiment": self._env_config,
            "action_dim": sum(self._action_dims),
            "num_envs": self.num_envs,
        }

    def get_action_spec(self) -> dict[str, DimSpec]:
        if self._action_type == "ee":
            return {"ee_pose": EE_POSE_DUAL_WXYZ}
        return {
            "actions": DimSpec(
                "actions",
                ACTION_DIM,
                "absolute_joint_positions_with_grippers",
                description="left arm (6), left gripper (1), right arm (6), right gripper (1)",
            )
        }

    def get_observation_spec(self) -> dict[str, DimSpec]:
        spec = {"images": IMAGE_RGB, "language": LANGUAGE}
        if self._send_state:
            spec[self._state_key] = STATE_EE_POSE_DUAL_WXYZ if self._action_type == "ee" else STATE_JOINT
        return spec

    def cleanup(self) -> None:
        # Never close the SimulationApp (Kit teardown can hang; the process exits without it); a later task's
        # instance closes the env.
        self._env = None

    def render(self) -> np.ndarray | None:
        if not self._obs:
            return None
        return self._extract_frame(next(iter(self._obs.values())))

    def _on_env_thread_blocking(self, fn: Callable[..., _T], *args: Any) -> _T:
        try:
            return _Kit.thread.submit(fn, *args).result()
        except Exception as exc:
            # Construction, task switches and result collection also run on this thread.
            if _is_infra_error(exc):
                raise VectorBenchmarkAbort(str(exc)) from exc
            raise
