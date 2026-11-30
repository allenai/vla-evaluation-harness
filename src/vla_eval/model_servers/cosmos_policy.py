# /// script
# requires-python = "~=3.11"
# dependencies = [
#     "vla-eval",
# ]
#
# [tool.uv.sources]
# vla-eval = { path = "../../..", editable = true }
#
# [tool.uv]
# exclude-newer = "2026-11-29T00:00:00Z"
#
# [tool.ty.rules]  # ty checks scripts on their own, against the host env without their deps
# unresolved-import = "ignore"
# ///
"""Cosmos Policy server for the RoboCasa 24-task benchmark (left, right and wrist cameras, 9-D proprio).

cosmos-policy's prebuilt flash-attn / transformer-engine wheels exist for CPython 3.10 only, below
vla-eval's floor, so inference runs in a worker process on cosmos-policy's own locked environment
(``uv sync --extra cu128``, built once in the assets cache) and this server relays observations to it.
The worker calls cosmos-policy's ``get_model`` / ``get_action`` with the settings of its RoboCasa
evaluation (``ROBOCASA.md``); the first 16 of each 32-action chunk are executed open loop.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
from typing import IO, Any

import numpy as np

from vla_eval import dirs
from vla_eval.model_servers.base import Row
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.specs import GRIPPER_RAW, IMAGE_RGB, LANGUAGE, POSITION_DELTA, ROTATION_AA, DimSpec
from vla_eval.types import Action, Observation

logger = logging.getLogger(__name__)

REPO = "https://github.com/NVlabs/cosmos-policy.git"
REV = "18a2accadf4e7a3531e56754102af5a24d2316da"
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")

# Runs under cosmos-policy's interpreter with the checkout as cwd: reads one length-prefixed pickled
# request per query from stdin, answers on the original stdout (cosmos-policy prints go to stderr).
WORKER = r"""
import json, os, pickle, shutil, struct, sys, traceback
from types import SimpleNamespace
import ctypes, signal
ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: die with the server
if os.getppid() != int(os.environ["COSMOS_SERVER_PID"]):  # the server died before the signal was armed
    sys.exit(1)
out = os.fdopen(os.dup(1), "wb"); os.dup2(2, 1)
def send(x):
    b = pickle.dumps(x); out.write(struct.pack("<I", len(b)) + b); out.flush()
cfg = json.loads(sys.argv[1])
os.environ["DETERMINISTIC"] = "True"
from cosmos_policy.experiments.robot import cosmos_utils as cu
from cosmos_policy.utils.utils import set_seed_everywhere
set_seed_everywhere(cfg["seed"])
policy_cfg = SimpleNamespace(**cfg["policy"])
ck = cfg["ckpt"]  # a snapshot directory: the .pt weights beside the statistics and T5 embeddings
if not os.path.isdir(ck):
    from huggingface_hub import snapshot_download
    ck = snapshot_download(ck)  # the standard Hub cache (cosmos' own helper would re-download under $HF_HOME)
pts = sorted(f for f in os.listdir(ck) if f.endswith(".pt"))
assert len(pts) == 1, f"{ck} must hold exactly one .pt checkpoint, found {pts}"
policy_cfg.ckpt_path = os.path.join(ck, pts[0])
# Read the embeddings from a writable copy (cosmos locks beside the file) and never save new ones: each worker keeps
# them in memory, so replicas cannot overwrite each other's entries or the checkpoint.
import fcntl, hashlib
src = os.path.realpath(os.path.join(ck, "robocasa_t5_embeddings.pkl"))
st = os.stat(src)  # key the copy by the resolved file, so a new revision or replaced file gets a fresh copy
t5 = os.path.join(cfg["t5_cache_dir"], hashlib.sha1(f"{src}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest() + ".pkl")
os.makedirs(cfg["t5_cache_dir"], exist_ok=True)
with open(t5 + ".init.lock", "w") as lock:  # concurrent servers on one assets cache
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not os.path.exists(t5):
        shutil.copyfile(src, t5 + ".tmp"); os.replace(t5 + ".tmp", t5)
    cu.init_t5_text_embeddings_cache(t5)  # under our lock: cosmos' own lock gives up after 30 s with an empty cache
assert "close the left drawer" in cu.t5_text_embeddings_cache, f"bundled T5 embeddings did not load from {t5}"
cu.save_t5_text_embeddings_cache = lambda: None
bundled = set(cu.t5_text_embeddings_cache)
from collections import OrderedDict
recent = OrderedDict()
stats = cu.load_dataset_stats(os.path.join(ck, "robocasa_dataset_statistics.json"))
model, _ = cu.get_model(policy_cfg)
if cfg["preload_text_encoder"]:  # T5-11B now, not inside the first query whose instruction is not cached
    from cosmos_policy._src.predict2.inference.get_t5_emb import get_text_embedding
    get_text_embedding("warm up the text encoder")
import numpy as np
blank = np.zeros((224, 224, 3), np.uint8)  # warm up the inference path before taking timed queries
cu.get_action(policy_cfg, model, stats, {"primary_image": blank, "secondary_image": blank, "wrist_image": blank,
              "proprio": np.zeros(9)}, "close the left drawer", seed=cfg["seed"],
              num_denoising_steps_action=cfg["num_denoising_steps"], generate_future_state_and_value_in_parallel=False)
send("ready")
while True:
    head = sys.stdin.buffer.read(4)
    if len(head) < 4:
        break
    req = pickle.loads(sys.stdin.buffer.read(struct.unpack("<I", head)[0]))
    try:
        r = cu.get_action(policy_cfg, model, stats, req["obs"], req["task"], seed=cfg["seed"],
                          num_denoising_steps_action=cfg["num_denoising_steps"],
                          generate_future_state_and_value_in_parallel=False)  # actions only; skips image decoding
        send([a.tolist() for a in r["actions"]])
    except Exception:
        send({"error": traceback.format_exc()})
    recent[req["task"]] = None  # dict as an LRU of uncached instructions: an episode repeats its instruction
    recent.move_to_end(req["task"])
    while len(recent) > 64:
        k, _ = recent.popitem(last=False)
        if k not in bundled:
            cu.t5_text_embeddings_cache.pop(k, None)  # bounds GPU memory; re-encoded if it comes back
"""


def _with_deadline(fn: Any, timeout: float) -> tuple[bool, Any]:
    """``(True, fn())`` (or ``(True, the exception)``) if ``fn`` finishes within ``timeout`` s, else ``(False, None)``."""
    out: list[Any] = []

    def run() -> None:
        try:
            out.append(fn())
        except BaseException as exc:
            out.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    return (False, None) if thread.is_alive() else (True, out[0])


def _read(stream: IO[bytes]) -> Any:
    head = stream.read(4)
    if len(head) < 4:
        raise RuntimeError("cosmos-policy worker exited; see its stderr above")
    return pickle.loads(stream.read(struct.unpack("<I", head)[0]))


class CosmosPolicyRoboCasaModelServer(PredictModelServer):
    def __init__(
        self,
        checkpoint: str = "nvidia/Cosmos-Policy-RoboCasa-Predict2-2B",
        config: str = "cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference",
        *,
        chunk_size: int = 16,
        num_denoising_steps: int = 5,
        seed: int = 195,
        preload_text_encoder: bool = True,
        query_timeout: float = 600.0,
        startup_timeout: float = 3600.0,
        **kwargs: Any,
    ) -> None:
        if not 1 <= chunk_size <= 32:
            raise ValueError(f"chunk_size must be 1..32 (the checkpoint predicts 32 actions), got {chunk_size}")
        super().__init__(chunk_size=chunk_size, **kwargs)
        self.query_timeout = query_timeout
        self.startup_timeout = startup_timeout
        if os.path.isdir(checkpoint):  # absolute: the worker's cwd differs; Hub ids resolve in the worker
            checkpoint = os.path.abspath(checkpoint)
        repo = dirs.ensure_git_clone(f"cosmos-policy-{REV[:12]}", REPO, REV).resolve()  # the worker runs with cwd=repo
        venv = repo / ".venv"  # pinned: an inherited UV_PROJECT_ENVIRONMENT must not redirect the sync
        subprocess.check_call(
            ["uv", "sync", "--frozen", "--extra", "cu128", "--python", "3.10"],
            cwd=repo,
            env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv)},
        )
        worker_cfg = {
            "seed": seed,
            "num_denoising_steps": num_denoising_steps,
            "ckpt": checkpoint,
            "preload_text_encoder": preload_text_encoder,
            "t5_cache_dir": str(dirs.assets_cache("cosmos-policy-t5").resolve()),
            "policy": {
                "suite": "robocasa",
                "config": config,
                "ckpt_path": "",  # set by the worker from the resolved snapshot
                "config_file": "cosmos_policy/config/config.py",
                "use_third_person_image": True,
                "num_third_person_images": 2,
                "use_wrist_image": True,
                "num_wrist_images": 1,
                "use_proprio": True,
                "normalize_proprio": True,
                "unnormalize_actions": True,
                "use_variance_scale": False,
                "use_jpeg_compression": True,
                "trained_with_image_aug": True,
                "chunk_size": 32,
            },
        }
        self._worker_cmd = [str(venv / "bin" / "python"), "-u", "-c", WORKER, json.dumps(worker_cfg)]
        self._repo = repo
        self._ready = threading.Event()
        self._restarting = False
        self._restarts: queue.Queue[None] = queue.Queue()
        self._start_worker()
        self._ready.set()
        threading.Thread(target=self._launcher, daemon=True).start()
        logger.info("Cosmos Policy loaded from %s", checkpoint)

    def _start_worker(self) -> None:
        self._worker = subprocess.Popen(
            self._worker_cmd,
            cwd=self._repo,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            env={**os.environ, "PYTHONPATH": str(self._repo), "COSMOS_SERVER_PID": str(os.getpid())},
        )
        assert self._worker.stdin is not None and self._worker.stdout is not None
        self._send, self._recv = self._worker.stdin, self._worker.stdout
        ok, reply = _with_deadline(lambda: _read(self._recv), self.startup_timeout)
        if not ok or reply != "ready":
            self._worker.kill()
            self._worker.wait()
            raise RuntimeError(
                f"cosmos-policy worker did not start ({reply if ok else 'no ready within the deadline'})"
            )

    def _restart(self) -> None:
        """Replace the worker on the launcher thread; queries fail fast until it is ready."""
        self._ready.clear()
        self._restarting = True
        self._restarts.put(None)

    def _launcher(self) -> None:
        # One long-lived thread starts every replacement: the worker's PR_SET_PDEATHSIG fires when the thread that
        # forked it exits, so a short-lived thread would kill its worker at once.
        while True:
            self._restarts.get()
            try:
                self._start_worker()
                self._ready.set()
            except Exception:
                logger.exception("cosmos-policy worker restart failed; the next query retries it")
            finally:
                self._restarting = False

    def _exchange(self, payload: bytes) -> Any:
        """One request and its reply under one deadline. A stalled or dead worker fails this query and is replaced in
        the background; queries during the restart fail at once rather than wait."""
        if not self._ready.is_set():
            if not self._restarting:  # the last restart failed: try again
                self._restart()
            raise RuntimeError("cosmos-policy worker is restarting")
        if self._worker.poll() is not None:
            logger.error("cosmos-policy worker exited (code %s); restarting it", self._worker.returncode)
            self._restart()
            raise RuntimeError("cosmos-policy worker exited; restarting it")

        def io() -> Any:
            self._send.write(struct.pack("<I", len(payload)) + payload)
            self._send.flush()
            return _read(self._recv)

        ok, reply = _with_deadline(io, self.query_timeout)
        if not ok:
            self._worker.kill()  # unblocks the pipe I/O; a late reply must not answer the next request
            self._worker.wait()
            logger.error("cosmos-policy worker stalled for %.0f s; restarting it", self.query_timeout)
            self._restart()
            raise TimeoutError(f"cosmos-policy worker gave no reply in {self.query_timeout:.0f} s")
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def get_observation_params(self) -> dict[str, Any]:
        # Inputs only; protocol settings (settling steps, scene schedule) stay in robocasa/cosmos_policy.yaml.
        return {"camera_names": list(CAMERAS), "camera_size": 224, "send_state": True, "state_frame": "world"}

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {"position": POSITION_DELTA, "rotation": ROTATION_AA, "gripper": GRIPPER_RAW}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        return {
            **{cam: IMAGE_RGB for cam in CAMERAS},
            "state": DimSpec("state", 9, "world_frame_eef_pos3_quat4_gripper2"),
            "language": LANGUAGE,
        }

    def predict(self, obs: Observation, row: Row) -> Action:
        task = obs.get("task_description")
        if not isinstance(task, str) or not task:
            raise ValueError("Cosmos Policy needs task_description (the RoboCasa instruction)")
        images = obs["images"]
        state = np.asarray(obs["states"], dtype=np.float64)
        request = {
            "obs": {
                "primary_image": np.asarray(images[CAMERAS[0]], dtype=np.uint8),
                "secondary_image": np.asarray(images[CAMERAS[1]], dtype=np.uint8),
                "wrist_image": np.asarray(images[CAMERAS[2]], dtype=np.uint8),
                # Training proprio order: gripper qpos (2), eef pos (3), eef quat (4).
                "proprio": np.concatenate([state[7:9], state[0:3], state[3:7]]),
            },
            "task": task,
        }
        reply = self._exchange(pickle.dumps(request))
        if isinstance(reply, dict):
            raise RuntimeError(f"cosmos-policy get_action failed:\n{reply['error']}")
        return {"actions": np.asarray(reply, dtype=np.float32)[: self.chunk_size]}


if __name__ == "__main__":
    from vla_eval.model_servers.serve import run_server

    run_server(CosmosPolicyRoboCasaModelServer)
