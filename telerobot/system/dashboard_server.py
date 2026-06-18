"""SENTINEL dashboard server — Phase 1 (YOLO trigger + mock robot).

Flow:
    SCAN ─► detect 5 objects stable for 3s ─► DECIDE
                                                │
                                  ┌─ hazard? ──┤
                                  │             │
                                  ▼             ▼ no hazard
                                SKILL_1     (stay in SCAN)
                                  │
                                  ▼
                                SKILL_2 × N hazards (pick + place each)
                                  │
                                  ▼
                                SKILL_3 (close)
                                  │
                                  ▼
                                COMPLETE ─► SCAN

Robot is MOCKED: each skill just logs + sleeps. Real execution wired in Phase 2.

Run:
    poetry run python system/dashboard_server.py \\
        --yolo system/yolo11_cards-2/weights/best.pt \\
        --camera 4 --ws-port 8765

The HTML dashboard (sentinel.html) connects to ws://<host>:8765 and renders the
state updates + camera frames it receives.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import http.server
import json
import logging
import signal
import socketserver
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import websockets
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("dashboard")


def log_state(state: str, msg: str) -> None:
    """State-tagged log line — for entries inside the orchestrator FSM."""
    log.info(f"[{state}] {msg}")


def log_event(msg: str) -> None:
    """Untagged log line — startup/shutdown banners, raw infra events."""
    log.info(msg)


# ---------------------------------------------------------------------------
# Trajectory replay helpers (re-used from replay_pose.py logic, kept inline so
# the server doesn't depend on the project-root scripts).
# ---------------------------------------------------------------------------
def _bus_retry(fn, *, max_tries: int = 3, delay_s: float = 0.02):
    """Retry a Feetech bus operation on transient errors ('no status packet')."""
    last_err: Exception | None = None
    for attempt in range(max_tries):
        try:
            return fn()
        except (ConnectionError, OSError) as e:
            last_err = e
            if attempt < max_tries - 1:
                time.sleep(delay_s)
    raise last_err  # type: ignore[misc]


def _read_pose(arm) -> dict[str, float]:
    obs = _bus_retry(arm.get_observation)
    return {k: float(v) for k, v in obs.items() if isinstance(k, str) and k.endswith(".pos")}


def _lerp(a: dict[str, float], b: dict[str, float], t: float) -> dict[str, float]:
    return {k: a[k] + (b[k] - a[k]) * t for k in a}


def _ramp_to(arm, target: dict[str, float], seconds: float, hz: float = 30.0) -> None:
    """Smoothly interpolate from arm's current pose to `target` over `seconds`."""
    start = _read_pose(arm)
    target = {k: target[k] for k in start if k in target}
    n = max(1, int(seconds * hz))
    dt = seconds / n
    for i in range(1, n + 1):
        t = i / n
        _bus_retry(lambda step=_lerp(start, target, t): arm.send_action(step))
        time.sleep(dt)


def _load_robot_no_cameras(config_path: str) -> tuple[Any, dict[str, dict[str, float]]]:
    """Load a BiSOFollower (or SOFollower) from telerobot's config.yaml but
    skip camera setup — the dashboard server owns the cameras.

    Returns (robot, initial_poses) where initial_poses is
    `{side: {motor.pos: value}}` for each arm that has initial_pose configured.
    Robot is NOT connected yet — caller must call .connect().
    """
    # Make telerobot's `src/` package importable from this script.
    src_path = str(PROJECT_ROOT / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    from telerobot.config import load_config
    from lerobot.robots.so_follower import SOFollower
    from lerobot.robots.so_follower.config_so_follower import (
        SOFollowerConfig, SOFollowerRobotConfig,
    )
    from lerobot.robots.bi_so_follower.config_bi_so_follower import BiSOFollowerConfig
    from lerobot.robots.bi_so_follower.bi_so_follower import BiSOFollower

    cfg = load_config(config_path)
    arm_configs = {}
    initial_poses: dict[str, dict[str, float]] = {}
    # Note: direct SmolVLA creates its own full robot handle for SKILL_2.
    # Dashboard uses this no-camera handle for SKILL_1/SKILL_3 replay, where we
    # want NO clipping (trajectory steps are pre-recorded close-spaced poses).
    for name, arm in cfg.arms.items():
        arm_configs[name] = SOFollowerConfig(
            port=arm.port,
            use_degrees=arm.use_degrees,
            cameras={},  # ← cameras owned by CameraLoop, not the robot
        )
        if arm.initial_pose is not None:
            initial_poses[name] = {f"{m}.pos": float(v) for m, v in arm.initial_pose.items()}
    if len(arm_configs) == 1:
        arm_name, arm_cfg = next(iter(arm_configs.items()))
        robot = SOFollower(SOFollowerRobotConfig(
            port=arm_cfg.port,
            use_degrees=arm_cfg.use_degrees,
            cameras={},
            id=f"{cfg.id}_{arm_name}",
        ))
    else:
        robot = BiSOFollower(BiSOFollowerConfig(
            left_arm_config=arm_configs["left"],
            right_arm_config=arm_configs["right"],
            id=cfg.id,
        ))
    return robot, initial_poses

# ---------------------------------------------------------------------------
# YOLO class → dashboard concept
# ---------------------------------------------------------------------------
# Model classes (from best.pt): Battery, Explosive, Key Ring, Tape, Tissue.
HAZARD_CLASSES = {"Battery", "Explosive"}  # → drive Skill 2
# How the dashboard's static HAZARDS[] array keys map to YOLO labels.
YOLO_TO_DASH_KEY = {"Battery": "battery", "Explosive": "bomb"}
# Fixed slot assignment for the DETECTION ANALYSIS panel:
#   slot 0 = Battery, slot 1 = Explosive (Bomb)
# Mirrors the HAZARDS[] order in sentinel_kmu.html.
HAZARD_TO_SLOT = {"Battery": 0, "Explosive": 1}
EXPECTED_OBJECTS = 5  # tray scene = 5 known items
STABLE_SECONDS = 3.0  # objects must be present this long before deciding

# Mock skill timings (seconds).
T_SKILL1_OPEN = 3.0
T_SKILL2_PICK = 3.0
T_SKILL2_PLACE = 2.5
T_SKILL3_CLOSE = 3.0
T_COMPLETE_HOLD = 3.0

# Idle wait between full cycles (gives the user time to swap the tray).
T_IDLE_BETWEEN_CYCLES = 10.0
# SCAN visual choreography:
#   1) push "SCANNING..." state and hold for T_SCANNING_PREVIEW_S
#   2) run YOLO inference + push scan_result + push DETECTED/NO-THREAT state
#   3) hold the result on screen for YOLO_DISPLAY_DURATION_S before next step
T_SCANNING_PREVIEW_S = 1.0
YOLO_DISPLAY_DURATION_S = 5.0

# Real robot trajectory replay (used by SKILL_1 / SKILL_3).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SKILL_1_TRAJ = PROJECT_ROOT / "skill1_v2_traj.json"
SKILL_3_TRAJ = PROJECT_ROOT / "skill3_v2_traj.json"
REPLAY_RAMP_S = 0.5   # seconds to ramp from current pose to first sample
REPLAY_SPEED = 1.5    # >1 plays faster; affects sample-to-sample interval
# Fallback durations when robot is not connected (mock mode).
T_SKILL1_OPEN_MOCK = T_SKILL1_OPEN
T_SKILL3_CLOSE_MOCK = T_SKILL3_CLOSE

# YOLO ROI filter — drop detections whose bbox center lies above this Y ratio
# (0.0 = top of frame, 1.0 = bottom). The containment box sits in the upper
# portion of the top-cam view; only the tray (bottom) should be inspected.
YOLO_ROI_Y_MIN_RATIO = 0.40

# ---------------------------------------------------------------------------
# SmolVLA execution for SKILL_2 — in-process direct runner that mirrors the
# known-good `lerobot-record` policy loop. Dashboard CameraLoop keeps ownership
# of /dev/video* and injects RGB frames into the VLA observation.
# ---------------------------------------------------------------------------
SMOLVLA_POLICY_PATH = "outputs/vla_pick_v4_merged/checkpoints/050000/pretrained_model"
SMOLVLA_TASK_PROMPTS = {
    "Battery":   "Pick up the battery and put it in the box.",
    "Explosive": "Pick up the bomb and put it in the box.",
}
# Camera/port ownership for direct SmolVLA comes from config.yaml, matching the
# user's known-good command without rebuilding argv strings inside the server.
SMOLVLA_EPISODE_TIME_S = 55.0   # direct runner policy episode duration
SMOLVLA_FPS = 30
SMOLVLA_USE_AMP = True
SMOLVLA_EARLY_STOP_AFTER_S = 20.0
SMOLVLA_EARLY_STOP_TOLERANCE = 8.0   # motor wobble + model imprecision
SMOLVLA_EARLY_STOP_STABLE_FRAMES = 5
SMOLVLA_CAMERA_FRAME_SIZE = (320, 240)  # width, height expected by eval command
# Per-episode eval dataset repo (deleted and recreated each call, matching the
# user's standalone eval command).
SMOLVLA_EVAL_REPO = "kmg0620/eval_vla_pick_v4_merged"


# ---------------------------------------------------------------------------
# Shared state + broadcaster
# ---------------------------------------------------------------------------
@dataclass
class Hub:
    """Tiny pub/sub for outbound messages to all connected dashboard clients."""

    clients: set = field(default_factory=set)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def add(self, ws):
        async with self.lock:
            self.clients.add(ws)
        log.debug(f"client connected: {ws.remote_address} (total={len(self.clients)})")

    async def remove(self, ws):
        async with self.lock:
            self.clients.discard(ws)
        log.debug(f"client disconnected: {ws.remote_address} (total={len(self.clients)})")

    async def broadcast(self, message: dict):
        if not self.clients:
            return
        data = json.dumps(message)
        # Snapshot to avoid mutating-during-iter if a client drops.
        async with self.lock:
            targets = list(self.clients)
        results = await asyncio.gather(
            *(c.send(data) for c in targets), return_exceptions=True
        )
        for c, r in zip(targets, results):
            if isinstance(r, Exception):
                await self.remove(c)


# ---------------------------------------------------------------------------
# Camera worker — captures frames + encodes JPEG, NO inference here.
# ---------------------------------------------------------------------------
class CameraLoop:
    """Continuously grabs frames from the top camera and pushes them to the
    dashboard hub for live display.

    This loop does NOT run any model inference. The Orchestrator pulls the
    latest raw frame on demand at the (few) explicit SCAN points where YOLO
    is needed. That guarantees GPU is idle during streaming and during the
    SmolVLA inference phase later in Phase 2.
    """

    def __init__(
        self,
        camera_index: int,
        hub: "Hub",
        stream_name: str,
        frame_size: tuple[int, int] = (640, 480),
        loop_hz: float = 10.0,
    ):
        self.camera_index = camera_index
        self.hub = hub
        self.stream_name = stream_name  # "top" | "wrist" — keyed into payload
        self.frame_size = frame_size
        self.loop_dt = 1.0 / loop_hz

        self.cap: Optional[cv2.VideoCapture] = None
        self._stop = False
        self._paused = False  # when True, cap is released so another process can use the device
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._frame_lock = threading.Lock()

    def _open_camera(self):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_size[1])
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera /dev/video{self.camera_index}")
        return cap

    def stop(self):
        self._stop = True

    def pause(self):
        """Release the V4L device so the direct VLA robot can open it.
        Call resume() to re-acquire."""
        self._paused = True

    def resume(self):
        self._paused = False

    async def run(self):
        loop = asyncio.get_running_loop()
        self.cap = await loop.run_in_executor(None, self._open_camera)
        log_event(f"카메라 연결 — {self.stream_name} (/dev/video{self.camera_index})")
        try:
            while not self._stop:
                # Pause handling: release device and idle until resumed.
                if self._paused:
                    if self.cap is not None:
                        await loop.run_in_executor(None, self.cap.release)
                        self.cap = None
                        log_event(f"카메라 release (paused) — {self.stream_name}")
                    while self._paused and not self._stop:
                        await asyncio.sleep(0.1)
                    if self._stop:
                        break
                    self.cap = await loop.run_in_executor(None, self._open_camera)
                    log_event(f"카메라 재연결 — {self.stream_name} (/dev/video{self.camera_index})")
                    continue
                t0 = time.perf_counter()
                frame = await loop.run_in_executor(None, self._read_and_encode)
                if frame is not None:
                    payload, raw = frame
                    with self._frame_lock:
                        self._latest_frame = raw
                        self._latest_ts = time.time()
                    await self.hub.broadcast(payload)
                elapsed = time.perf_counter() - t0
                if elapsed < self.loop_dt:
                    await asyncio.sleep(self.loop_dt - elapsed)
        finally:
            if self.cap is not None:
                self.cap.release()
            log.info("camera loop stopped")

    def _read_and_encode(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        enc_ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        jpeg_b64 = base64.b64encode(buf).decode("ascii") if enc_ok else None
        payload = {
            "type": "camera_frame",
            "stream": self.stream_name,  # "top" | "wrist" — HTML routes by this
            "ts": time.time(),
            "jpeg_b64": jpeg_b64,
            "frame_w": frame.shape[1],
            "frame_h": frame.shape[0],
        }
        return payload, frame

    def latest_frame(self) -> Optional[np.ndarray]:
        """Raw BGR frame for one-shot YOLO at SCAN points."""
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def latest_frame_with_ts(self) -> tuple[Optional[np.ndarray], float]:
        """Raw BGR frame + capture time for external consumers like VLA."""
        with self._frame_lock:
            if self._latest_frame is None:
                return None, self._latest_ts
            return self._latest_frame.copy(), self._latest_ts

    def latest_frame_size(self) -> tuple[int, int]:
        with self._frame_lock:
            if self._latest_frame is None:
                return self.frame_size
            h, w = self._latest_frame.shape[:2]
        return (w, h)


# ---------------------------------------------------------------------------
# SmolVLA direct runner — calls infer.DirectSmolVLARunner in this process.
# Dashboard CameraLoops keep streaming; their latest frames are injected into
# the policy observation under the same camera names used by config.yaml.
# ---------------------------------------------------------------------------
class SmolVLADirectDashboardRunner:
    """Run one SmolVLA policy episode without spawning `lerobot-record`."""

    def __init__(
        self,
        dashboard_robot,
        robot_config_path: str,
        policy_path: str,
        top_camera,
        wrist_camera,
        episode_time_s: float = SMOLVLA_EPISODE_TIME_S,
        eval_repo: str = SMOLVLA_EVAL_REPO,
        early_stop_after_s: float | None = SMOLVLA_EARLY_STOP_AFTER_S,
        early_stop_tolerance: float = SMOLVLA_EARLY_STOP_TOLERANCE,
        early_stop_consecutive_frames: int = SMOLVLA_EARLY_STOP_STABLE_FRAMES,
    ):
        self.dashboard_robot = dashboard_robot
        self.robot_config_path = robot_config_path
        self.policy_path = policy_path
        self.top_camera = top_camera
        self.wrist_camera = wrist_camera
        self.episode_time_s = episode_time_s
        self.eval_repo = eval_repo
        self.early_stop_after_s = early_stop_after_s
        self.early_stop_tolerance = early_stop_tolerance
        self.early_stop_consecutive_frames = early_stop_consecutive_frames
        self.last_stop_reason: str | None = None

    def _wait_for_camera_frame(
        self,
        camera: CameraLoop | None,
        label: str,
        timeout_s: float = 2.0,
    ) -> np.ndarray:
        if camera is None:
            raise RuntimeError(f"VLA camera '{label}' is not configured")
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            frame, ts = camera.latest_frame_with_ts()
            if frame is not None and time.time() - ts <= timeout_s:
                return frame
            time.sleep(0.005)
        raise TimeoutError(f"Timed out waiting for fresh VLA camera frame: {label}")

    @staticmethod
    def _to_vla_rgb(frame_bgr: np.ndarray) -> np.ndarray:
        target_w, target_h = SMOLVLA_CAMERA_FRAME_SIZE
        if frame_bgr.shape[1] != target_w or frame_bgr.shape[0] != target_h:
            frame_bgr = cv2.resize(
                frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA
            )
        # LeRobot OpenCVCamera defaults to RGB; OpenCV capture gives BGR.
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def _camera_observation(self) -> dict[str, np.ndarray]:
        # NOTE: BiSOFollower.get_observation() prefixes everything with the arm
        # side ("left_*" / "right_*"). Since dashboard's robot has no cameras
        # attached (cameras={}), get_observation() returns ONLY motor keys, so
        # we must supply the camera keys here under the SAME prefixed names the
        # dataset expects:
        #   left_main           = "main" cam attached to left_arm in config.yaml
        #   right_right_wrist   = "right_wrist" cam attached to right_arm
        return {
            "left_main": self._to_vla_rgb(
                self._wait_for_camera_frame(self.top_camera, "main")
            ),
            "right_right_wrist": self._to_vla_rgb(
                self._wait_for_camera_frame(self.wrist_camera, "right_wrist")
            ),
        }

    def _make_direct_runner(self):
        # dashboard_server.py is executed from system/, so make project-root
        # modules (infer.py) and src/ package imports visible before importing.
        root_path = str(PROJECT_ROOT)
        src_path = str(PROJECT_ROOT / "src")
        for path in (root_path, src_path):
            if path not in sys.path:
                sys.path.insert(0, path)

        from infer import DirectSmolVLAConfig, DirectSmolVLARunner

        config = DirectSmolVLAConfig(
            checkpoint=self.policy_path,
            config=self.robot_config_path,
            dataset_repo_id=self.eval_repo,
            episode_time_s=self.episode_time_s,
            fps=SMOLVLA_FPS,
            num_episodes=1,
            device="cuda",
            use_amp=SMOLVLA_USE_AMP,
            push_to_hub=False,
            reset_dataset=True,
            early_stop_after_s=self.early_stop_after_s,
            # Explicitly skip the .json pose files so infer.py falls back to
            # DEFAULT_END_POSE_*_VALUES (= config.yaml initial_pose, where every
            # training episode actually ends). Otherwise it would read
            # skill1_end_*.json which is the wrong HOME pose.
            early_stop_left_pose=None,
            early_stop_right_pose=None,
            early_stop_tolerance=self.early_stop_tolerance,
            early_stop_consecutive_frames=self.early_stop_consecutive_frames,
        )
        return DirectSmolVLARunner(
            config,
            robot=self.dashboard_robot,
            camera_frame_provider=self._camera_observation,
        )

    async def execute(self, task_prompt: str) -> tuple[bool, float]:
        """Run one in-process inference episode.

        Returns (success, elapsed_s). success=True when direct rollout finishes.
        """
        loop = asyncio.get_running_loop()
        t_start = time.perf_counter()
        direct_runner = None
        direct_future = None
        success = False
        frames = 0
        self.last_stop_reason = None

        try:
            direct_runner = self._make_direct_runner()
            log_event(
                f"[SKILL_2] direct SmolVLA 시작 — {self.episode_time_s:.0f}s 에피소드 "
                "(dashboard camera stream 공유)"
            )
            direct_future = loop.run_in_executor(None, direct_runner.execute, task_prompt)
            try:
                success, _inner_elapsed, frames = await asyncio.shield(direct_future)
            except asyncio.CancelledError:
                # There is no cooperative stop yet; let the direct runner finish
                # cleanly before the dashboard shuts down around it.
                log.warning("[SKILL_2] cancel 요청 — direct VLA 종료 대기")
                success, _inner_elapsed, frames = await direct_future
                raise

            if not success and direct_runner.last_error is not None:
                log.error(f"[SKILL_2] direct SmolVLA 오류: {direct_runner.last_error}")
            if direct_runner.last_stop_reason:
                self.last_stop_reason = direct_runner.last_stop_reason
                log_event(f"[SKILL_2] 조기 종료 — {direct_runner.last_stop_reason}")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception(f"[SKILL_2] direct SmolVLA 실행 오류: {e}")

        elapsed = time.perf_counter() - t_start
        log_event(f"[SKILL_2] direct SmolVLA 완료 — frames={frames}, success={success}")
        return success, elapsed


# ---------------------------------------------------------------------------
# Orchestrator state machine — YOLO runs ONLY at explicit SCAN points.
# ---------------------------------------------------------------------------
class Orchestrator:
    """Event-driven cycle: IDLE → SCAN_1 → SKILL_1 → (SKILL_2 → SCAN_2)×N → SKILL_3 → IDLE.

    YOLO is called exactly N+1 times per executing cycle (once at SCAN_1 and
    once after each SKILL_2 invocation). When SCAN_1 finds nothing, only ONE
    inference happens before the cycle resets. This keeps YOLO from competing
    with the direct SmolVLA inference loop during SKILL_2.
    """

    def __init__(self, hub: Hub, camera: CameraLoop, yolo_weights: str,
                 conf_thresh: float = 0.5, robot: Optional[Any] = None,
                 extra_yolo_weights: Optional[list[str]] = None,
                 smolvla_runner: Optional[Any] = None,
                 initial_poses: Optional[dict[str, dict[str, float]]] = None):
        self.hub = hub
        self.camera = camera
        # Primary "hazard" model + any number of additional models (e.g. safe-object set).
        # All run on the same frame at every SCAN; results are combined.
        self.yolo_specs: list[tuple[str, str]] = [("hazard", yolo_weights)]
        if extra_yolo_weights:
            for i, w in enumerate(extra_yolo_weights):
                self.yolo_specs.append((f"safe{i if len(extra_yolo_weights) > 1 else ''}", w))
        self.conf_thresh = conf_thresh
        # source_name → YOLO model, populated lazily on first scan.
        self.models: dict[str, YOLO] = {}
        self.robot = robot  # BiSOFollower/SOFollower or None (mock mode)
        # SmolVLA runner for SKILL_2 (None → SKILL_2 stays mocked with sleep).
        self.smolvla_runner = smolvla_runner
        # config.yaml's initial_pose per arm — used to snap arms back to reset
        # pose after SKILL_2 (SmolVLA) finishes.
        self.initial_poses = initial_poses or {}
        # Gate that holds back the first cycle until the operator presses the
        # START button on the HTML dashboard.
        self.start_event = asyncio.Event()

    def trigger_start(self) -> None:
        """Called from the WebSocket client handler when the START button is
        pressed. Idempotent — only the first press matters."""
        if not self.start_event.is_set():
            log_event("START 신호 수신 — 사이클 시작")
            self.start_event.set()

    async def ramp_to_initial_pose(self, seconds: float = 0.5) -> None:
        """Quickly ramp both arms to config.yaml's initial_pose (the reset/[x]
        pose). Called after SmolVLA finishes SKILL_2 so the next phase starts
        from a known state."""
        if not self.initial_poses or self.robot is None:
            return
        loop = asyncio.get_running_loop()

        def _ramp_both() -> None:
            threads = []
            for side, target in self.initial_poses.items():
                arm = getattr(self.robot, f"{side}_arm", None)
                if arm is None:
                    continue
                threads.append(threading.Thread(
                    target=_ramp_to, args=(arm, target, seconds), daemon=True
                ))
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        await loop.run_in_executor(None, _ramp_both)

    # ---- helpers ----------------------------------------------------------
    async def push_state(self, **kwargs):
        msg = {"type": "state_update", "ts": time.time(), **kwargs}
        await self.hub.broadcast(msg)

    async def push_log(self, msg: str, cls: str = ""):
        await self.hub.broadcast({"type": "log", "msg": msg, "class": cls})

    async def push_flow(self, msg: str, cls: str = ""):
        await self.hub.broadcast({"type": "flow", "msg": msg, "class": cls})

    async def _flow(self, state: str, msg: str, cls: str = ""):
        """Push a state-tagged entry into the dashboard SYSTEM FLOW log.

        Format: '[STATE] msg' — these are the operator-visible state
        transition lines (HTML is the primary surface, not the terminal).
        """
        await self.push_flow(f"[{state}] {msg}", cls)

    async def push_scan_overlay(self, detections: list[dict], frame_w: int, frame_h: int):
        """Send YOLO detections as a one-shot overlay (HTML draws bboxes)."""
        await self.hub.broadcast({
            "type": "scan_result",
            "ts": time.time(),
            "detections": detections,
            "frame_w": frame_w,
            "frame_h": frame_h,
        })

    # ---- YOLO ----- ONE-SHOT inference on the latest captured frame -------
    async def yolo_scan(self) -> list[dict]:
        """Run every configured YOLO model once on the most recent camera frame.
        Returns the combined detection list (each item tagged with `source`)."""
        # Lazy-load any model that hasn't been loaded yet.
        for source, weights in self.yolo_specs:
            if source in self.models:
                continue
            log_event(f"YOLO 모델 로드 중 [{source}] — {weights}")
            loop = asyncio.get_running_loop()
            self.models[source] = await loop.run_in_executor(
                None, lambda w=weights: YOLO(w)
            )
            log_event(f"YOLO 모델 로드 완료 [{source}]")
            log.debug(f"YOLO classes [{source}]: {self.models[source].names}")

        frame = self.camera.latest_frame()
        if frame is None:
            log.warning("yolo_scan: no frame available yet")
            return []

        frame_h, frame_w = frame.shape[:2]
        roi_y_min = YOLO_ROI_Y_MIN_RATIO * frame_h
        detections: list[dict] = []
        dropped_by_roi = 0

        loop = asyncio.get_running_loop()
        for source, _ in self.yolo_specs:
            model = self.models[source]
            results = await loop.run_in_executor(
                None,
                lambda m=model: m.predict(frame, conf=self.conf_thresh, verbose=False),
            )
            r = results[0]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy().tolist()
            cls = r.boxes.cls.cpu().numpy().astype(int).tolist()
            names = model.names
            for (x1, y1, x2, y2), c, k in zip(xyxy, confs, cls):
                center_y = (y1 + y2) / 2
                if center_y < roi_y_min:
                    # Detection is in the (containment box) region above the
                    # tray ROI — items here are already quarantined; ignore.
                    dropped_by_roi += 1
                    continue
                label = names.get(int(k), str(k))
                # Crop the bbox (with small padding, clamped to frame) so the
                # dashboard slot can render a thumbnail of the actual object.
                pad = 8
                cx1 = max(0, int(x1) - pad)
                cy1 = max(0, int(y1) - pad)
                cx2 = min(frame_w, int(x2) + pad)
                cy2 = min(frame_h, int(y2) + pad)
                crop_b64 = None
                if cx2 > cx1 and cy2 > cy1:
                    crop = frame[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        ok, buf = cv2.imencode(
                            ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 75]
                        )
                        if ok:
                            crop_b64 = base64.b64encode(buf).decode("ascii")
                detections.append({
                    "label": label,
                    "source": source,  # "hazard" / "safe" / "safeN"
                    "confidence": float(c),
                    "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                    "crop_b64": crop_b64,
                })

        if dropped_by_roi:
            log.debug(f"yolo_scan dropped {dropped_by_roi} detection(s) above ROI")
        log.debug(f"yolo_scan total detections: {len(detections)} from "
                  f"{len(self.yolo_specs)} model(s)")
        w, h = self.camera.latest_frame_size()
        await self.push_scan_overlay(detections, w, h)
        return detections

    # ---- Trajectory replay (SKILL_1, SKILL_3) -----------------------------
    async def replay_trajectory(
        self,
        traj_path: Path,
        skill_state: str,
        ramp_s: float = REPLAY_RAMP_S,
        speed: float = 1.0,
        mock_duration_s: float = 3.0,
    ) -> bool:
        """Async wrapper around blocking trajectory replay.

        - If `self.robot` is None → mock mode: sleep `mock_duration_s`.
        - If trajectory file missing → log error to flow, sleep mock, return False.
        - Otherwise: run the blocking replay inside an executor so the asyncio
          loop (camera + WebSocket) keeps ticking.
        Returns True on successful real replay.
        """
        if not traj_path.exists():
            log_event(f"[ERROR] trajectory 파일 없음 — {traj_path.name}")
            await self._flow(skill_state, f"trajectory 파일 없음 ({traj_path.name})", "danger")
            await asyncio.sleep(mock_duration_s)
            return False

        if self.robot is None:
            await self._flow(skill_state, "(robot 미연결 · mock 재생)", "")
            await asyncio.sleep(mock_duration_s)
            return False

        try:
            record = json.loads(traj_path.read_text())
            samples = record.get("samples", [])
        except Exception as e:
            log.exception(f"trajectory 로드 실패: {e}")
            await self._flow(skill_state, f"trajectory 로드 실패: {e}", "danger")
            await asyncio.sleep(mock_duration_s)
            return False

        if not samples:
            log_event(f"⚠️  trajectory 비어있음 — {traj_path.name}")
            await self._flow(skill_state, "trajectory 비어있음", "danger")
            await asyncio.sleep(mock_duration_s)
            return False

        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(
                None, self._replay_blocking, samples, ramp_s, speed
            )
            return True
        except Exception as e:
            log.exception(f"trajectory 재생 실패: {e}")
            await self._flow(skill_state, f"재생 실패: {e}", "danger")
            return False

    def _replay_blocking(self, samples: list, ramp_s: float, speed: float) -> None:
        """Runs in an executor thread. Drives the connected arm(s) through
        the recorded sample sequence; left arm and right arm are commanded in
        parallel within the same loop iteration so timing stays synced."""
        arms = {}
        if hasattr(self.robot, "left_arm") and hasattr(self.robot, "right_arm"):
            arms["left"] = self.robot.left_arm
            arms["right"] = self.robot.right_arm
        else:
            arms["single"] = self.robot  # single-arm fallback

        first = samples[0]
        for side, arm in arms.items():
            if side in first:
                _ramp_to(arm, first[side], ramp_s)

        t_start = time.monotonic()
        for sample in samples:
            target_t = t_start + (sample["t"] / max(speed, 1e-3))
            now = time.monotonic()
            if target_t > now:
                time.sleep(target_t - now)
            for side, arm in arms.items():
                if side in sample:
                    arm.send_action(sample[side])

    def _select_hazards(self, detections: list[dict]) -> list[dict]:
        """Pick best-confidence per hazard class, in a deterministic order."""
        best: dict[str, dict] = {}
        for det in detections:
            if det["label"] in HAZARD_CLASSES:
                cur = best.get(det["label"])
                if cur is None or det["confidence"] > cur["confidence"]:
                    best[det["label"]] = det
        return [best[k] for k in ("Battery", "Explosive") if k in best]

    # ---- main loop --------------------------------------------------------
    async def run(self):
        log_event("상태 머신 시작 — START 버튼 대기 중")
        # Show idle UI immediately so the dashboard isn't blank at startup.
        await self._show_idle()
        await self._flow("IDLE", "START 버튼 대기 중")
        await self.start_event.wait()
        await self._flow("IDLE", "트레이 도착 대기 중")
        while True:
            try:
                await asyncio.sleep(T_IDLE_BETWEEN_CYCLES)
                await self._run_one_cycle()
                await self._flow("IDLE", "다음 트레이 대기 중")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.exception(f"[ERROR] 상태 머신 예외: {e}")
                await asyncio.sleep(1.0)

    async def _show_idle(self):
        await self.push_state(
            sid=0, arm1="IDLE", arm2="IDLE",
            slots=["empty", "empty"], focus=None, bbox=None,
            status_msg="SCANNING — AWAITING INPUT ON CONVEYOR",
            status_danger=False,
        )

    async def _scan_preview(self, *, arm1: str = "IDLE", arm2: str = "IDLE",
                            slots: list[str], status_msg: str, scan_label: str):
        """Visual preview shown before each YOLO call.

        Sequence (no YOLO during this phase): push 'SCANNING…' UI → hold for
        T_SCANNING_PREVIEW_S so the operator sees what's happening, then the
        caller fires `yolo_scan()`.
        """
        await self.push_state(
            sid=0, arm1=arm1, arm2=arm2,
            slots=slots, focus=None, bbox=None,
            status_msg=status_msg, status_danger=False,
        )
        await self.push_log(scan_label, "")
        await asyncio.sleep(T_SCANNING_PREVIEW_S)

    async def _run_one_cycle(self):
        # ---------------- SCAN_1: preview (1s) → YOLO → DETECTED display (5s) ----
        await self._flow("SCAN_1", "YOLO 1차 검사 시작")
        await self._scan_preview(
            slots=["empty", "empty"],
            status_msg="SCANNING — AI INSPECTION IN PROGRESS",
            scan_label="SCAN_1 · running YOLO",
        )
        detections = await self.yolo_scan()
        hazards = self._select_hazards(detections)

        if not hazards:
            await self._flow("SCAN_1", f"위험물 없음 — 트레이 통과 ({len(detections)} obj)", "ok")
            await self.push_state(
                sid=0, arm1="IDLE", arm2="IDLE",
                slots=["empty", "empty"], focus=None, bbox=None,
                status_msg=f"NO THREATS — {len(detections)} OBJECT(S) CLEAN",
                status_danger=False,
            )
            await asyncio.sleep(YOLO_DISPLAY_DURATION_S)
            return

        n_initial = len(hazards)
        hz_summary = ", ".join(
            f"{h['label']} ({h['confidence']*100:.1f}%)" for h in hazards
        )
        await self._flow("SCAN_1", f"위험물 {n_initial}개 감지 — {hz_summary}", "danger")

        # Build slot states by hazard TYPE (slot 0=Battery, slot 1=Explosive).
        # slot_confs + slot_images mirror the same indexing so the dashboard
        # can show per-slot confidence and a cropped thumbnail.
        slot_states = ["empty", "empty"]
        slot_confs: list[Optional[float]] = [None, None]
        slot_images: list[Optional[str]] = [None, None]
        for h in hazards:
            idx = HAZARD_TO_SLOT.get(h["label"])
            if idx is None:
                continue
            slot_states[idx] = "detected"
            slot_confs[idx] = h["confidence"]
            slot_images[idx] = h.get("crop_b64")
        first_focus = HAZARD_TO_SLOT.get(hazards[0]["label"], 0)

        await self.push_state(
            sid=0, arm1="IDLE", arm2="IDLE",
            slots=slot_states, slot_confs=slot_confs, slot_images=slot_images,
            focus=first_focus, bbox=first_focus,
            status_msg=f"THREAT DETECTED — {n_initial} OBJECT(S)",
            status_danger=True,
        )
        await asyncio.sleep(YOLO_DISPLAY_DURATION_S)

        # ---------------- SKILL_1: open lid (real replay) -----------
        await self._flow("SKILL_1", "뚜껑 열기 시작", "warn")
        await self.push_state(
            sid=1, arm1="OPENING", arm2="STANDBY",
            slots=slot_states, slot_confs=slot_confs, slot_images=slot_images,
            focus=first_focus, bbox=first_focus,
            status_msg="ARM#1 — OPENING CONTAINMENT BOX",
            status_danger=False,
        )
        await self.replay_trajectory(
            SKILL_1_TRAJ, skill_state="SKILL_1",
            ramp_s=REPLAY_RAMP_S, speed=REPLAY_SPEED,
            mock_duration_s=T_SKILL1_OPEN_MOCK,
        )
        # SKILL_1 끝난 직후 양팔 reset 자세로 빠르게 ramp (0.5s) — SmolVLA가
        # 학습 분포 시작점(initial_pose)에서 첫 chunk를 예측하게 만듦.
        await self.ramp_to_initial_pose(seconds=0.5)
        await self._flow("SKILL_1", "뚜껑 열기 완료", "warn")

        # ---------------- SKILL_2 loop + SCAN_2 each iteration ------
        processed = 0
        remaining = hazards
        while remaining:
            target = remaining[0]
            # Slot index is determined by hazard TYPE (Battery=0, Bomb=1).
            slot_idx = HAZARD_TO_SLOT.get(target["label"], 0)
            dash_key = YOLO_TO_DASH_KEY.get(target["label"], target["label"].lower())
            # SmolVLA prompt — use trained string for this hazard type.
            smolvla_prompt = SMOLVLA_TASK_PROMPTS.get(
                target["label"], f"Pick up the {dash_key} and put it in the box."
            )

            await self._flow(
                "SKILL_2",
                f"위험물 #{processed + 1} 처리 시작 — \"{smolvla_prompt}\" "
                f"({target['label']} {target['confidence']*100:.1f}%)",
                "warn",
            )
            slot_states_active = list(slot_states)
            slot_states_active[slot_idx] = "active"
            await self.push_state(
                sid=2, arm1="HOLD", arm2="PICKING",
                slots=slot_states_active, slot_confs=slot_confs, slot_images=slot_images,
                focus=slot_idx, bbox=slot_idx,
                status_msg=f"ARM#2 — EXECUTING SMOLVLA ({target['label'].upper()})",
                status_danger=False,
            )

            # Real SmolVLA via direct in-process runner — runs for fixed
            # episode_time_s. Dashboard releases robot + cameras, direct VLA
            # takes over, then we re-acquire.
            if self.smolvla_runner is not None:
                await self._flow(
                    "SKILL_2",
                    "격리 프로세스 개시",
                    "warn",
                )
                success, elapsed = await self.smolvla_runner.execute(
                    task_prompt=smolvla_prompt,
                )
                stop_reason = getattr(self.smolvla_runner, "last_stop_reason", None)
                if stop_reason:
                    await self._flow("SKILL_2", "격리 절차 정상 종료", "ok")
                else:
                    # 조기 종료 트리거 안 됨 = 최대 시간(episode_time_s) 도달.
                    # 모델이 reset 자세까지 못 갔으니 강제로 1.5초 ramp 해서
                    # 다음 SCAN_2 가 안정적인 자세에서 시작하도록.
                    await self._flow(
                        "SKILL_2",
                        "최대 시간 도달 — 초기 자세로 복귀 (1.5s)",
                        "warn",
                    )
                    await self.ramp_to_initial_pose(seconds=1.5)
                exit_reason = "정상 종료" if success else "오류 — 재시도 권장"
                await self._flow(
                    "SKILL_2",
                    f"위협 처리 완료 ({elapsed:.1f}s · {exit_reason})",
                    "warn",
                )
            else:
                await asyncio.sleep(T_SKILL2_PICK + T_SKILL2_PLACE)

            slot_states[slot_idx] = "removed"
            processed += 1
            await self._flow("SKILL_2", f"위험물 #{processed} 처리 완료", "warn")

            # ---------------- SCAN_2: preview (1s) → YOLO → result display (5s) ---
            await self._flow("SCAN_2", "YOLO 재검사 시작")
            await self._scan_preview(
                arm1="HOLD", arm2="IDLE",
                slots=slot_states,
                status_msg=f"RESCAN — VERIFYING TRAY (after {processed})",
                scan_label=f"SCAN_2 · YOLO (iteration {processed})",
            )
            detections = await self.yolo_scan()
            remaining = self._select_hazards(detections)

            # Refresh confidences + crop images for whatever is still on the
            # tray; leave already-removed slots' data intact (they stay shown
            # as "QUARANTINED" with their last captured thumbnail).
            for h in remaining:
                ridx = HAZARD_TO_SLOT.get(h["label"])
                if ridx is not None:
                    slot_confs[ridx] = h["confidence"]
                    if h.get("crop_b64"):
                        slot_images[ridx] = h["crop_b64"]

            if remaining:
                rem_summary = ", ".join(
                    f"{h['label']} ({h['confidence']*100:.1f}%)" for h in remaining
                )
                await self._flow("SCAN_2", f"남은 위험물 {len(remaining)}개 — {rem_summary}", "danger")
                next_focus = HAZARD_TO_SLOT.get(remaining[0]["label"], None)
                await self.push_state(
                    sid=0, arm1="HOLD", arm2="IDLE",
                    slots=slot_states, slot_confs=slot_confs, slot_images=slot_images,
                    focus=next_focus, bbox=next_focus,
                    status_msg=f"{len(remaining)} THREAT(S) STILL ON TRAY",
                    status_danger=True,
                )
            else:
                await self._flow("SCAN_2", "남은 위험물 없음", "ok")
                await self.push_state(
                    sid=0, arm1="HOLD", arm2="IDLE",
                    slots=slot_states, slot_confs=slot_confs, slot_images=slot_images,
                    focus=None, bbox=None,
                    status_msg="TRAY CLEAN — PROCEEDING TO SEAL",
                    status_danger=False,
                )
            await asyncio.sleep(YOLO_DISPLAY_DURATION_S)

        # ---------------- SKILL_3: close lid (real replay) ----------
        await self._flow("SKILL_3", "뚜껑 닫기 시작", "warn")
        # slot_states already reflects which slots were processed → keep as-is.
        await self.push_state(
            sid=4, arm1="CLOSING", arm2="IDLE",
            slots=slot_states, slot_confs=slot_confs, slot_images=slot_images,
            focus=None, bbox=None,
            status_msg="ARM#1 — SEALING CONTAINMENT BOX",
            status_danger=False,
        )
        await self.replay_trajectory(
            SKILL_3_TRAJ, skill_state="SKILL_3",
            ramp_s=REPLAY_RAMP_S, speed=REPLAY_SPEED,
            mock_duration_s=T_SKILL3_CLOSE_MOCK,
        )
        await self._flow("SKILL_3", "뚜껑 닫기 완료", "warn")

        # ---------------- COMPLETE → loop back to IDLE_WAIT ----------
        await self._flow("COMPLETE", f"격리 완료 — 처리 {processed}건", "ok")
        await self.push_state(
            sid=0, arm1="IDLE", arm2="IDLE",
            slots=["empty", "empty"], focus=None, bbox=None,
            status_msg="QUARANTINE COMPLETE — RESUMING SCAN",
            status_danger=False,
        )
        await asyncio.sleep(T_COMPLETE_HOLD)


# ---------------------------------------------------------------------------
# Static HTTP server (so the HTML can use getUserMedia, which requires http://)
# ---------------------------------------------------------------------------
def start_http_server(directory: Path, host: str, port: int) -> socketserver.TCPServer:
    """Serve `directory` over HTTP in a background daemon thread.

    Returns the server instance so the caller can shut it down. Browsers
    refuse `getUserMedia` from `file://` origins, so the HTML must be opened
    via http://localhost:<port>/ for the in-page cameras to work.
    """
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, fmt, *args):
            # Demote http access logs to debug; the websocket flow is noisier.
            log.debug("http: " + fmt % args)

    class ReusableServer(socketserver.ThreadingTCPServer):
        # Allow immediate rebind on Ctrl+C → restart (avoids TIME_WAIT lock).
        allow_reuse_address = True

    httpd = ReusableServer((host, port), Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, name="http", daemon=True)
    thread.start()
    log_event(f"HTTP 서버 시작 — http://{host}:{port}/  (root: {directory})")
    return httpd


# ---------------------------------------------------------------------------
# WebSocket entry points
# ---------------------------------------------------------------------------
MIROBOT_PUSH_SCRIPT = PROJECT_ROOT / "mirobot_push.py"
# mirobot_push.py needs `wlkata_mirobot` which is installed in SYSTEM python,
# NOT in the poetry venv. Always run with `/usr/bin/python3` (or whatever the
# user specifies via MIROBOT_PYTHON env var).
import os as _os
MIROBOT_PYTHON = _os.environ.get("MIROBOT_PYTHON", "/usr/bin/python3")
# Singleton lock so two operator clicks can't fire `mirobot_push.py` in parallel.
_dispatch_lock = asyncio.Lock()


async def _run_mirobot_push(hub: Hub) -> None:
    """Run the Mirobot push routine as a subprocess. Broadcasts start/finish
    so all dashboard clients can sync the DISPATCH button state."""
    if not MIROBOT_PUSH_SCRIPT.exists():
        log_event(f"[DISPATCH] script 없음 — {MIROBOT_PUSH_SCRIPT}")
        await hub.broadcast({"type": "dispatch_finished", "ts": time.time(), "ok": False})
        return
    if _dispatch_lock.locked():
        log_event("[DISPATCH] 이미 진행 중 — 중복 요청 무시")
        return
    async with _dispatch_lock:
        await hub.broadcast({"type": "dispatch_started", "ts": time.time()})
        log_event(f"[DISPATCH] Mirobot push 시작 — {MIROBOT_PUSH_SCRIPT.name}")
        ok = False
        try:
            proc = await asyncio.create_subprocess_exec(
                MIROBOT_PYTHON, str(MIROBOT_PUSH_SCRIPT),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )

            async def _drain():
                while True:
                    line = await proc.stdout.readline()
                    if not line:
                        break
                    text = line.decode(errors="replace").rstrip()
                    if text:
                        log.info(f"[mirobot] {text}")
            drain_task = asyncio.create_task(_drain())
            try:
                await asyncio.wait_for(proc.wait(), timeout=60.0)
                ok = (proc.returncode == 0)
            except asyncio.TimeoutError:
                log.warning("[DISPATCH] timeout — kill")
                proc.kill()
                await proc.wait()
            await drain_task
        except Exception as e:
            log.exception(f"[DISPATCH] subprocess 오류: {e}")
        log_event(f"[DISPATCH] Mirobot push 종료 (ok={ok})")
        await hub.broadcast({"type": "dispatch_finished", "ts": time.time(), "ok": ok})


async def handle_client(ws, hub: Hub, orchestrator: "Orchestrator"):
    await hub.add(ws)
    try:
        # Tell the client our current readiness so the START button can
        # render correctly even if it (re)connects after the cycle is running.
        await ws.send(json.dumps({
            "type": "hello",
            "ts": time.time(),
            "started": orchestrator.start_event.is_set(),
        }))
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            mtype = msg.get("type")
            if mtype == "start":
                orchestrator.trigger_start()
                # Echo back so the HTML can hide its overlay.
                await ws.send(json.dumps({"type": "started", "ts": time.time()}))
            elif mtype == "dispatch_tray":
                # Don't block the websocket reader on the subprocess.
                asyncio.create_task(_run_mirobot_push(hub))
    except websockets.ConnectionClosed:
        pass
    finally:
        await hub.remove(ws)


async def main_async(args):
    log_event("=== SENTINEL 시스템 시작 ===")
    hub = Hub()

    # ---- Optional real robot for SKILL_1 / SKILL_3 trajectory replay -------
    robot = None
    initial_poses: dict[str, dict[str, float]] = {}
    if args.robot_config:
        cfg_path = args.robot_config
        try:
            log_event(f"로봇 연결 중 — config: {cfg_path}")
            loop = asyncio.get_running_loop()
            robot, initial_poses = await loop.run_in_executor(
                None, _load_robot_no_cameras, cfg_path
            )
            await loop.run_in_executor(None, robot.connect)
            log_event(f"로봇 연결 완료 — {robot.name}")
            if initial_poses:
                log_event(f"초기 자세 로드 — {list(initial_poses.keys())}")
        except Exception as e:
            log.exception(f"[ERROR] 로봇 연결 실패: {e} — mock 모드로 진행")
            robot = None
    else:
        log_event("로봇 미설정 — SKILL_1/3는 mock으로 진행 (--robot-config로 활성화)")
    top_camera = CameraLoop(
        camera_index=args.camera_top,
        hub=hub,
        stream_name="top",
        loop_hz=args.camera_hz,
    )
    wrist_camera: Optional[CameraLoop] = None
    if args.camera_wrist is not None and args.camera_wrist >= 0:
        wrist_camera = CameraLoop(
            camera_index=args.camera_wrist,
            hub=hub,
            stream_name="wrist",
            loop_hz=args.camera_hz,
        )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)

    # Static HTTP server (so sentinel_kmu.html can be loaded over http:// and
    # use getUserMedia for live cameras). Serves from the same directory the
    # script lives in by default.
    static_dir = Path(args.serve_dir).resolve()
    httpd = start_http_server(static_dir, args.host, args.http_port)
    # Print the most likely entry URLs.
    html_files = sorted(p.name for p in static_dir.glob("*.html"))
    if html_files:
        from urllib.parse import quote
        log_event("브라우저에서 다음 중 하나를 여세요:")
        for f in html_files:
            log_event(f"  → http://localhost:{args.http_port}/{quote(f)}")

    top_task = asyncio.create_task(top_camera.run(), name="camera_top")
    wrist_task: Optional[asyncio.Task] = None
    if wrist_camera is not None:
        wrist_task = asyncio.create_task(wrist_camera.run(), name="camera_wrist")

    # SmolVLA runner — only enabled when robot is connected AND --no-smolvla not set.
    smolvla_runner: Optional[Any] = None
    if robot is not None and not args.no_smolvla:
        smolvla_runner = SmolVLADirectDashboardRunner(
            dashboard_robot=robot,
            robot_config_path=args.robot_config,
            policy_path=args.smolvla_policy,
            top_camera=top_camera,
            wrist_camera=wrist_camera,
            episode_time_s=args.smolvla_episode_time,
            early_stop_after_s=args.smolvla_early_stop_after,
            early_stop_tolerance=args.smolvla_early_stop_tolerance,
            early_stop_consecutive_frames=args.smolvla_early_stop_frames,
        )
        log_event(f"SmolVLA 활성화 (direct in-process) — policy: {args.smolvla_policy}")
    else:
        log_event("SmolVLA 비활성화 — SKILL_2는 mock으로 진행")

    # YOLO only ever runs on the TOP camera (where the tray is visible).
    orchestrator = Orchestrator(
        hub, top_camera, args.yolo, conf_thresh=args.conf, robot=robot,
        extra_yolo_weights=args.yolo_safe,
        smolvla_runner=smolvla_runner,
        initial_poses=initial_poses,
    )
    orchestrator_task = asyncio.create_task(orchestrator.run(), name="orchestrator")

    async def serve():
        async with websockets.serve(
            lambda ws: handle_client(ws, hub, orchestrator),
            args.host, args.ws_port,
        ):
            log_event(f"WebSocket 서버 시작 (port {args.ws_port})")
            await stop_event.wait()

    server_task = asyncio.create_task(serve(), name="ws_server")

    await stop_event.wait()
    log_event("종료 신호 감지")
    top_camera.stop()
    if wrist_camera is not None:
        wrist_camera.stop()
    httpd.shutdown()
    tasks = [server_task, orchestrator_task, top_task]
    if wrist_task is not None:
        tasks.append(wrist_task)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    log_event("카메라 release 완료")
    if robot is not None:
        try:
            await asyncio.get_running_loop().run_in_executor(None, robot.disconnect)
            log_event("로봇 disconnect 완료")
        except Exception as e:
            log.warning(f"로봇 disconnect 실패: {e}")
    log_event("=== SENTINEL 시스템 종료 ===")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yolo", required=True, help="path to primary (hazard) YOLO .pt weights")
    p.add_argument("--yolo-safe", nargs="*", default=[],
                   help="additional YOLO .pt weights (e.g. safe-object model) to run "
                        "in parallel on every scan; specify one or more paths")
    p.add_argument("--camera-top", type=int, default=0,
                   help="V4L camera index for the TOP/overview cam (used for YOLO + HTML)")
    p.add_argument("--camera-wrist", type=int, default=2,
                   help="V4L camera index for the WRIST cam (HTML only; -1 to disable)")
    p.add_argument("--conf", type=float, default=0.5, help="YOLO conf threshold")
    p.add_argument("--camera-hz", type=float, default=10.0,
                   help="camera capture/stream rate (no YOLO inside this loop)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--ws-port", type=int, default=8765)
    p.add_argument("--http-port", type=int, default=8080,
                   help="port for the built-in static HTTP server (for the HTML UI)")
    p.add_argument("--serve-dir", default=str(Path(__file__).parent),
                   help="directory to serve over HTTP (default: this script's dir)")
    p.add_argument("--robot-config", default=None,
                   help="path to config.yaml — if set, server connects to the robot "
                        "and replays SKILL_1/SKILL_3 trajectories for real. "
                        "Omit to stay in mock-only mode.")
    p.add_argument("--smolvla-policy", default=SMOLVLA_POLICY_PATH,
                   help=f"SmolVLA checkpoint path or HF repo (default: {SMOLVLA_POLICY_PATH}). "
                        "Requires --robot-config; otherwise SKILL_2 stays mocked.")
    p.add_argument("--smolvla-episode-time", type=float, default=SMOLVLA_EPISODE_TIME_S,
                   help=f"SmolVLA direct rollout duration in seconds "
                        f"(default: {SMOLVLA_EPISODE_TIME_S:.0f})")
    p.add_argument("--smolvla-early-stop-after", type=float,
                   default=SMOLVLA_EARLY_STOP_AFTER_S,
                   help="start checking skill1_end pose after this many seconds; "
                        "set negative to disable")
    p.add_argument("--smolvla-early-stop-tolerance", type=float,
                   default=SMOLVLA_EARLY_STOP_TOLERANCE,
                   help="max per-motor absolute position error for skill1_end detection")
    p.add_argument("--smolvla-early-stop-frames", type=int,
                   default=SMOLVLA_EARLY_STOP_STABLE_FRAMES,
                   help="consecutive in-tolerance frames required before early stop")
    # (--smolvla-stats removed — direct runner loads stats from the eval dataset metadata)
    p.add_argument("--no-smolvla", action="store_true",
                   help="disable SmolVLA execution even if robot is connected (SKILL_2 stays mocked)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="enable DEBUG-level logs (per-frame, WS client churn, etc.)")
    args = p.parse_args()
    if args.smolvla_early_stop_after < 0:
        args.smolvla_early_stop_after = None
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        log.setLevel(logging.DEBUG)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
