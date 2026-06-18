import argparse
import json
import sys
import termios
import threading
import time
import tty
from pathlib import Path
from queue import Queue, Empty

from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data  # noqa: F401 (imported conditionally)

from telerobot.config import load_robot
from telerobot.controller import build_controller
from telerobot.dataset import setup_dataset, end_active_episode, record_step, finalize_dataset, delete_episodes_from_dataset
from telerobot.logger import get_logger, log_message, maybe_log_loop_timing
from telerobot.server import setup_webxr_server, setup_websocket_server

# Resolve default config path relative to the project root (two levels up from this file)
PROJECT_ROOT = Path(__file__).parent.parent.parent
DEFAULT_CONFIG_PATH = str(PROJECT_ROOT / "config.yaml")

# Home pose files (loaded once at startup; missing files just disable the 'h' key).
HOME_POSE_LEFT_FILE = "skill1_end_left.json"
HOME_POSE_RIGHT_FILE = "skill1_end_right.json"

# How long the right arm takes to ramp back to home when [e] ends an episode.
# This window is recorded as part of the episode so every demo ends in the
# same right-arm pose, while the left arm keeps its current hold.
END_RETURN_DURATION = 2.0

# Fixed duration for the [h] / cancel home move. No adaptive calc — just always
# 2.5s ramp regardless of how far the arms are from home.
HOME_DURATION = 2.5


def _load_home_pose(filename: str) -> dict[str, float] | None:
    path = PROJECT_ROOT / filename
    if not path.exists():
        return None
    try:
        return {k: float(v) for k, v in json.loads(path.read_text()).items()}
    except Exception as e:
        print(f"⚠️  Failed to parse {path}: {e}")
        return None


HOME_POSE_LEFT = _load_home_pose(HOME_POSE_LEFT_FILE)
HOME_POSE_RIGHT = _load_home_pose(HOME_POSE_RIGHT_FILE)


def _read_pose(arm) -> dict[str, float]:
    obs = arm.get_observation()
    return {k: float(v) for k, v in obs.items() if isinstance(k, str) and k.endswith(".pos")}


def _format_arm_serial_buffers(arm, label: str) -> str:
    """Return a one-segment string like 'L: in=0 out=0' for the arm's serial port."""
    try:
        ser = arm.bus.port_handler.ser
        return f"{label}: in={ser.in_waiting} out={ser.out_waiting}"
    except Exception as e:
        return f"{label}:err({type(e).__name__})"


def log_serial_buffers(robot, logger) -> None:
    """Log one-line serial buffer state (bytes pending) for one or both arms."""
    segments = []
    if hasattr(robot, "left_arm"):
        segments.append(_format_arm_serial_buffers(robot.left_arm, "L"))
    if hasattr(robot, "right_arm"):
        segments.append(_format_arm_serial_buffers(robot.right_arm, "R"))
    if not segments and hasattr(robot, "bus"):
        segments.append(_format_arm_serial_buffers(robot, "arm"))
    log_message(logger, "📡 " + " | ".join(segments))


def _lerp(a: dict[str, float], b: dict[str, float], t: float) -> dict[str, float]:
    return {k: a[k] + (b[k] - a[k]) * t for k in a}


def _ramp_to(arm, target: dict[str, float], seconds: float, hz: float = 30.0) -> None:
    start = _read_pose(arm)
    target = {k: target[k] for k in start if k in target}
    n = max(1, int(seconds * hz))
    dt = seconds / n
    for i in range(1, n + 1):
        t = i / n
        arm.send_action(_lerp(start, target, t))
        time.sleep(dt)


def _initial_pose_with_pos(cfg, side: str) -> dict[str, float] | None:
    """Return {motor.pos: value} dict from cfg.arms[side].initial_pose, or None."""
    arm_cfg = cfg.arms.get(side)
    if arm_cfg is None or arm_cfg.initial_pose is None:
        return None
    return {f"{m}.pos": float(v) for m, v in arm_cfg.initial_pose.items()}


def record_both_arms_return(
    robot,
    dataset,
    cfg,
    target_left: dict[str, float] | None,
    target_right: dict[str, float] | None,
    duration: float,
) -> None:
    """Ramp BOTH arms simultaneously toward their targets while recording every step.

    Targets are `{motor.pos: value}` dicts. If a target is None for an arm, that
    arm holds its current pose (no movement, but still re-sent each tick).
    Frames match the (obs, action) shape produced by BiController so the data
    is consistent with the rest of the episode.
    """
    from telerobot.dataset import record_step  # local import: keep top imports clean

    fps = cfg.fps
    n = max(1, int(duration * fps))
    dt = duration / n

    def _start_pose(arm):
        obs0 = arm.get_observation()
        return {k: float(v) for k, v in obs0.items()
                if isinstance(k, str) and k.endswith(".pos")}

    left_start = _start_pose(robot.left_arm)
    right_start = _start_pose(robot.right_arm)

    # Resolve targets — None means "stay" (target equals start).
    left_tgt = (
        {k: float(target_left.get(k, left_start[k])) for k in left_start}
        if target_left else dict(left_start)
    )
    right_tgt = (
        {k: float(target_right.get(k, right_start[k])) for k in right_start}
        if target_right else dict(right_start)
    )

    for i in range(1, n + 1):
        t0 = time.perf_counter()
        alpha = i / n
        left_action = {
            k: left_start[k] + (left_tgt[k] - left_start[k]) * alpha for k in left_start
        }
        right_action = {
            k: right_start[k] + (right_tgt[k] - right_start[k]) * alpha for k in right_start
        }

        robot.left_arm.send_action(left_action)
        robot.right_arm.send_action(right_action)

        # Re-read both arms so the recorded observation reflects post-send state.
        left_obs = robot.left_arm.get_observation()
        right_obs = robot.right_arm.get_observation()

        combined_obs = {}
        combined_obs.update({f"left_{k}": v for k, v in left_obs.items()})
        combined_obs.update({f"right_{k}": v for k, v in right_obs.items()})
        full_obs = robot.get_observation()
        for key, val in full_obs.items():
            if key not in combined_obs:
                combined_obs[key] = val

        combined_action = {}
        combined_action.update({f"left_{k}": v for k, v in left_action.items()})
        combined_action.update({f"right_{k}": v for k, v in right_action.items()})

        record_step(dataset, cfg, combined_obs, combined_action)

        elapsed = time.perf_counter() - t0
        if elapsed < dt:
            time.sleep(dt - elapsed)


def record_right_arm_return(
    robot,
    dataset,
    cfg,
    target_right: dict[str, float],
    duration: float,
    left_pose_override: dict[str, float] | None = None,
) -> None:
    """Ramp ONLY the right arm to `target_right` while recording every step.

    Mirrors the (obs, action) shape that `BiController.process_vr_observation`
    feeds to `record_step`: motor keys are prefixed with the arm side, and
    camera observations from the full robot are merged in. The left arm is
    held at its current commanded position (we re-send its current pose every
    tick — idempotent on a Feetech bus, so the motor does not move).
    """
    from telerobot.dataset import record_step  # local import: keep top imports clean

    fps = cfg.fps
    n = max(1, int(duration * fps))
    dt = duration / n

    right_obs0 = robot.right_arm.get_observation()
    right_start = {
        k: float(v) for k, v in right_obs0.items()
        if isinstance(k, str) and k.endswith(".pos")
    }

    if left_pose_override is not None:
        # Caller (typically the [e] handler with home_hold_left active) wants the
        # left arm pinned to an exact pose rather than its current drifted reading.
        left_hold = {k: float(v) for k, v in left_pose_override.items()}
    else:
        left_obs0 = robot.left_arm.get_observation()
        left_hold = {
            k: float(v) for k, v in left_obs0.items()
            if isinstance(k, str) and k.endswith(".pos")
        }

    # Only interpolate motors that exist in BOTH start and target.
    target_filtered = {k: target_right[k] for k in right_start if k in target_right}

    for i in range(1, n + 1):
        t0 = time.perf_counter()
        alpha = i / n
        right_action = {
            k: right_start[k] + (target_filtered.get(k, right_start[k]) - right_start[k]) * alpha
            for k in right_start
        }

        robot.right_arm.send_action(right_action)
        robot.left_arm.send_action(left_hold)

        # Re-read both arms so the recorded observation reflects the post-send state.
        right_obs = robot.right_arm.get_observation()
        left_obs = robot.left_arm.get_observation()

        combined_obs = {}
        combined_obs.update({f"left_{k}": v for k, v in left_obs.items()})
        combined_obs.update({f"right_{k}": v for k, v in right_obs.items()})
        # Merge in camera frames (and anything else the robot exposes) without
        # overriding the side-prefixed motor keys we just built.
        full_obs = robot.get_observation()
        for key, val in full_obs.items():
            if key not in combined_obs:
                combined_obs[key] = val

        combined_action = {}
        combined_action.update({f"left_{k}": v for k, v in left_hold.items()})
        combined_action.update({f"right_{k}": v for k, v in right_action.items()})

        record_step(dataset, cfg, combined_obs, combined_action)

        # Maintain target dt.
        elapsed = time.perf_counter() - t0
        if elapsed < dt:
            time.sleep(dt - elapsed)


def go_home_both_arms(robot, duration: float = HOME_DURATION, controller=None) -> bool:
    """Move both arms (or single arm) to the loaded home pose(s) over a fixed
    duration (default HOME_DURATION = 2.5s). No adaptive calc.

    If `controller` is provided, rebuilds its VR processors at the end so the
    EEReferenceAndDelta latched reference resets to the new home pose. Without
    this, the next process_vr_observation tick can yank the arms back toward
    whatever pose was latched during the previous VR session.
    """
    has_left = hasattr(robot, "left_arm")
    has_right = hasattr(robot, "right_arm")
    is_dual = has_left and has_right

    moved = False
    if is_dual:
        if HOME_POSE_LEFT is None and HOME_POSE_RIGHT is None:
            return False
        print(f"🏠 Moving both arms to home pose over {duration:.1f}s...")
        threads = []
        if HOME_POSE_LEFT is not None:
            threads.append(threading.Thread(
                target=_ramp_to, args=(robot.left_arm, HOME_POSE_LEFT, duration), daemon=True))
        if HOME_POSE_RIGHT is not None:
            threads.append(threading.Thread(
                target=_ramp_to, args=(robot.right_arm, HOME_POSE_RIGHT, duration), daemon=True))
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        print("✓ Both arms at home pose. Ready to record.")
        moved = True
    else:
        # Single-arm robot: use whichever pose is loaded (prefer left, then right).
        pose = HOME_POSE_LEFT if HOME_POSE_LEFT is not None else HOME_POSE_RIGHT
        if pose is None:
            return False
        print(f"🏠 Moving arm to home pose over {duration:.1f}s...")
        _ramp_to(robot, pose, duration)
        print("✓ Arm at home pose. Ready to record.")
        moved = True

    if moved and controller is not None:
        # Reset VR processor latched reference so the next tick re-latches at home,
        # not at the previous session's pose (which would yank the arms back).
        controller._build_processors()

    return moved


# Keyboard mapping:
#   r → start_episode (record)
#   e → stop_episode (right arm auto-returns to home over 2s — recorded — then SAVE)
#   c → cancel_episode (discard current recording, reset arms, episode NOT saved)
#   x → reset only (return arms to initial pose, no save)
#   p → save_dataset (push to hub)
#   q → quit
#   h → move both arms to skill1_end home pose (3s ramp, blocks during motion)
#   1 → switch task prompt to "Remove the battery"
#   2 → switch task prompt to "Remove the bomb"
KEY_TO_ACTION = {
    "r": "start_episode",
    "e": "stop_episode",
    "c": "cancel_episode",
    "x": "reset",
    "p": "save_dataset",
    "q": "quit",
    "h": "go_home",
    "1": "task_battery",
    "2": "task_bomb",
}

TASK_PROMPTS = {
    "task_battery": "Remove the battery",
    "task_bomb": "Remove the bomb",
}


def keyboard_listener(action_queue: Queue, stop_event: threading.Event) -> None:
    """Reads single-key presses from stdin and pushes mapped actions to the queue."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not stop_event.is_set():
            # Use select-like polling so we can check stop_event regularly
            import select
            rlist, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not rlist:
                continue
            ch = sys.stdin.read(1).lower()
            if ch in KEY_TO_ACTION:
                action_queue.put(KEY_TO_ACTION[ch])
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def main():
    logger = get_logger()

    parser = argparse.ArgumentParser(description="Telerobot — VR teleoperation for SO-ARM101")
    subparsers = parser.add_subparsers(dest="command")

    # --- run (default) ---
    run_parser = subparsers.add_parser("run", help="Start the VR teleoperation loop")
    run_parser.add_argument(
        "-c", "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to YAML config file (default: {DEFAULT_CONFIG_PATH})",
    )

    # --- delete-episodes ---
    del_parser = subparsers.add_parser("delete-episodes", help="Delete episodes from a dataset")
    del_parser.add_argument(
        "--repo-id", required=True,
        help="Repository ID of the dataset (e.g. 'user/dataset-name')",
    )
    del_parser.add_argument(
        "--episodes", required=True,
        help='Episode indices to delete as a JSON list, e.g. "[0, 2, 5]"',
    )
    del_parser.add_argument(
        "--root", default=None,
        help="Optional root directory override for the dataset",
    )
    del_parser.add_argument(
        "--push-to-hub", action="store_true", default=False,
        help="Push the updated dataset to the Hugging Face Hub after deletion",
    )

    args = parser.parse_args()

    # Default to "run" when no subcommand is given (backward-compatible)
    if args.command is None:
        args = run_parser.parse_args()
        args.command = "run"

    if args.command == "delete-episodes":
        episode_indices = json.loads(args.episodes)
        if not isinstance(episode_indices, list) or not all(isinstance(i, int) for i in episode_indices):
            parser.error("--episodes must be a JSON list of integers, e.g. '[0, 2, 5]'")
        delete_episodes_from_dataset(
            repo_id=args.repo_id,
            episode_indices=episode_indices,
            root=args.root,
            push_to_hub=args.push_to_hub,
            logger=logger,
        )
        return

    # --- run command ---

    config_path = getattr(args, "config", DEFAULT_CONFIG_PATH)
    duo_robot, cfg = load_robot(config_path)

    camera_server = setup_webxr_server(duo_robot, logger, dataset_configured=cfg.dataset is not None)
    teleop_device = setup_websocket_server()

    controller = build_controller(duo_robot, cfg)
    dataset = setup_dataset(duo_robot, cfg, logger)

    # Connect to the robot
    duo_robot.connect()

    # Init rerun viewer (optional)
    if cfg.use_rerun:
        init_rerun(session_name="vr_lerobot_teleop")

    if not duo_robot.is_connected or not teleop_device.is_connected:
        raise ValueError("Robot or teleop is not connected!")

    controller.capture_initial_observations()

    recording = False
    finalized_dataset = False
    # When True, the main loop overrides left-arm commands with HOME_POSE_LEFT
    # every tick so the arm holds the home pose against gravity until the user
    # explicitly starts recording / resets / cancels.
    home_hold_left = False
    push_to_hub = cfg.dataset.push_to_hub if cfg.dataset else False

    log_message(logger, "Starting teleop loop. Connect your VR headset to teleoperate the robot...")
    log_message(logger, "Keyboard: [r] record  [e] end+save  [c] cancel  [x] reset  [p] push  [h] home  [q] quit")
    if cfg.dataset is not None:
        log_message(logger, "Task toggle: [1] Remove the battery  [2] Remove the bomb")
        log_message(logger, f"📝 Current task: '{cfg.dataset.single_task}'")
    home_loaded = []
    if HOME_POSE_LEFT is not None:
        home_loaded.append(f"left ({HOME_POSE_LEFT_FILE})")
    if HOME_POSE_RIGHT is not None:
        home_loaded.append(f"right ({HOME_POSE_RIGHT_FILE})")
    if home_loaded:
        log_message(logger, f"🏠 Home pose loaded: {', '.join(home_loaded)} — press [h] to move there.")
    else:
        log_message(
            logger,
            f"⚠️  No home pose files in {PROJECT_ROOT} "
            f"({HOME_POSE_LEFT_FILE} / {HOME_POSE_RIGHT_FILE}) — [h] key disabled."
        )

    keyboard_action_queue: Queue = Queue()
    keyboard_stop_event = threading.Event()
    keyboard_thread = threading.Thread(
        target=keyboard_listener, args=(keyboard_action_queue, keyboard_stop_event), daemon=True
    )
    keyboard_thread.start()

    loop_count = 0

    try:
        while True:
            t0 = time.perf_counter()
            t_control = t_rerun = t_dataset = None  # TODO: Remove timing debug

            # Get teleop action
            vr_obs = teleop_device.last_observation
            camera_frames = {}  # Populated by process_vr_observation if available

            # Keyboard action overrides VR action when present
            keyboard_action = None
            try:
                keyboard_action = keyboard_action_queue.get_nowait()
            except Empty:
                pass

            if keyboard_action == "quit":
                log_message(logger, "[keyboard] quit requested")
                break

            if vr_obs is None and keyboard_action is None:
                pass  # No observation received yet; cameras still streamed below
            else:
                action_str = keyboard_action if keyboard_action else (vr_obs.get('action', 'none') if vr_obs else 'none')

                if action_str == 'reset' and (keyboard_action == 'reset' or not controller.has_initial_position):
                    if keyboard_action == 'reset':
                        log_message(logger, "[keyboard] resetting arms to initial pose")
                    controller.reset()
                    home_hold_left = False
                elif action_str == 'go_home':
                    if recording:
                        log_message(
                            logger,
                            "⚠️  Cannot move to home pose while recording — end the episode first."
                        )
                    elif HOME_POSE_LEFT is None and HOME_POSE_RIGHT is None:
                        log_message(
                            logger,
                            f"⚠️  No home pose files found "
                            f"({HOME_POSE_LEFT_FILE} / {HOME_POSE_RIGHT_FILE}) — 'h' disabled."
                        )
                    else:
                        go_home_both_arms(duo_robot, controller=controller)
                        # Keep left arm clamped at home until user explicitly proceeds.
                        home_hold_left = HOME_POSE_LEFT is not None and hasattr(duo_robot, "left_arm")
                        if home_hold_left:
                            log_message(logger, "🔒 Left arm holding home pose (persists through recording; cleared on [e]/[c]/[x]).")
                        # Flush any keys mashed during the blocking home move.
                        while not keyboard_action_queue.empty():
                            try:
                                keyboard_action_queue.get_nowait()
                            except Empty:
                                break
                elif action_str in ('task_battery', 'task_bomb'):
                    if cfg.dataset is None:
                        log_message(logger, "⚠️  No dataset configured; task toggle has no effect.")
                    elif recording:
                        log_message(
                            logger,
                            "⚠️  Cannot change task mid-recording — end the episode first."
                        )
                    else:
                        cfg.dataset.single_task = TASK_PROMPTS[action_str]
                        log_message(logger, f"📝 Task: '{cfg.dataset.single_task}'")
                elif action_str == 'start_episode' and not recording:
                    # Begin a new recording episode (no-op if already recording)
                    if dataset is not None:
                        existing = dataset.num_episodes
                        next_idx = existing  # zero-indexed: next episode = current count
                        log_message(logger, "━" * 60)
                        log_message(
                            logger,
                            f"🔴 Recording episode #{next_idx}  (so far: {existing} saved)"
                        )
                        log_message(logger, f"📝 TASK PROMPT: '{cfg.dataset.single_task}'")
                        log_message(logger, "━" * 60)
                    else:
                        log_message(logger, "🔴 Recording episode (no dataset configured)...")
                    recording = True
                    finalized_dataset = False
                    # NOTE: home_hold_left intentionally NOT cleared here — for Skill 2
                    # we want the left arm to stay anchored at home throughout the
                    # episode. Hold only clears on [e]/[c]/[x] when the arm is moved.
                elif action_str == 'stop_episode' and recording:
                    # Both-arms auto return to initial_pose (recorded) before saving.
                    # Only enabled when we have a dual-arm robot + initial_pose configured
                    # for both arms + a dataset.
                    target_left_init = _initial_pose_with_pos(cfg, "left")
                    target_right_init = _initial_pose_with_pos(cfg, "right")
                    can_auto_return = (
                        target_left_init is not None
                        and target_right_init is not None
                        and hasattr(duo_robot, "right_arm")
                        and hasattr(duo_robot, "left_arm")
                        and dataset is not None
                    )
                    if can_auto_return:
                        log_message(
                            logger,
                            f"🏁 Ending episode — both arms returning to initial pose for "
                            f"{END_RETURN_DURATION:.1f}s..."
                        )
                        record_both_arms_return(
                            duo_robot, dataset, cfg,
                            target_left_init, target_right_init, END_RETURN_DURATION,
                        )
                        log_message(logger, "✓ Both arms at initial pose. Saving episode...")
                        end_active_episode(dataset, logger)
                        log_serial_buffers(duo_robot, logger)
                        recording = False
                        home_hold_left = False
                        # Arms already at initial_pose — reset() rebuilds VR processors
                        # so the next VR tick latches reference at the new pose.
                        controller.reset()
                        # Flush any keys mashed during the blocking return.
                        while not keyboard_action_queue.empty():
                            try:
                                keyboard_action_queue.get_nowait()
                            except Empty:
                                break
                    else:
                        # Fallback (no auto-return): reset first, then save.
                        controller.reset()
                        end_active_episode(dataset, logger)
                        log_serial_buffers(duo_robot, logger)
                        recording = False
                        home_hold_left = False
                elif action_str == 'cancel_episode' and recording:
                    # Discard the current episode buffer without saving
                    if dataset is not None and getattr(dataset, "episode_buffer", None) is not None:
                        n_frames = len(dataset.episode_buffer.get("frame_index", []))
                        dataset.episode_buffer = None
                        log_message(logger, f"🗑️  Cancelled episode (discarded {n_frames} frames)")
                    else:
                        log_message(logger, "🗑️  Cancelled episode (no frames recorded)")
                    controller.reset()
                    recording = False
                    home_hold_left = False
                elif action_str == 'save_dataset' and not finalized_dataset:
                    # Finalize and save the entire dataset
                    finalize_dataset(dataset, push_to_hub, logger)
                    recording = False
                    finalized_dataset = True
                    # Push blocks the loop for several seconds, leaving the camera/motor
                    # background threads in a stale state. Exit cleanly instead of crashing.
                    log_message(logger, "Push complete. Exiting (camera/motor threads cannot recover from long blocking).")
                    break
                else:
                    result = controller.process_vr_observation(vr_obs)
                    t_control = time.perf_counter()  # TODO: Remove timing debug

                    # If we're holding left at home, override whatever the VR
                    # processor just sent. This clamps the arm against gravity
                    # drift / latched-IK drift without disabling torque.
                    if home_hold_left and HOME_POSE_LEFT is not None:
                        duo_robot.left_arm.send_action(HOME_POSE_LEFT)

                    if result is not None:
                        obs, action = result

                        # When we override left-arm send_action, the recorded action
                        # must match — otherwise the policy will learn to emit the
                        # VR processor's commands while the motor actually got home pose.
                        if home_hold_left and HOME_POSE_LEFT is not None:
                            for k, v in HOME_POSE_LEFT.items():
                                action[f"left_{k}"] = v

                        # Collect camera frames from observation (avoids double camera read)
                        for cam_name in duo_robot.cameras:
                            if cam_name in obs:
                                camera_frames[cam_name] = obs[cam_name]

                        if cfg.use_rerun:
                            log_rerun_data(observation=obs, action=action)

                        t_rerun = time.perf_counter()  # TODO: Remove timing debug

                        if recording:
                            record_step(dataset, cfg, obs, action)

            # VR streaming disabled to reduce CPU load (recording still works)
            # for cam_name, cam in duo_robot.cameras.items():
            #     frame = camera_frames.get(cam_name) if camera_frames else cam.async_read()
            #     camera_server.update_camera_frame(cam_name, frame)

            t_camera = time.perf_counter()  # TODO: Remove timing debug

            loop_count += 1
            maybe_log_loop_timing(logger, loop_count, t0, t_control, t_rerun, t_camera)

            precise_sleep(max(1.0 / cfg.fps - (time.perf_counter() - t0), 0.0))

    except KeyboardInterrupt:
        log_message(logger, "\nStopping teleop...")
    finally:
        keyboard_stop_event.set()
        finalize_dataset(dataset, push_to_hub, logger)


if __name__ == "__main__":
    main()
