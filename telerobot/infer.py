"""Run SmolVLA inference in-process, matching the known-good lerobot-record call.

This is the direct Python equivalent of:

    rm -rf ~/.cache/huggingface/lerobot/kmg0620/eval_vla_pick_merged_200ep
    poetry run lerobot-record \
      --robot.type=bi_so_follower \
      --robot.id=duo_robot \
      --robot.left_arm_config.port=/dev/ttyACM_L_FOLLOWER \
      --robot.left_arm_config.use_degrees=true \
      --robot.left_arm_config.cameras='{"main": ...}' \
      --robot.right_arm_config.port=/dev/ttyACM_R_FOLLOWER \
      --robot.right_arm_config.use_degrees=true \
      --robot.right_arm_config.cameras='{"right_wrist": ...}' \
      --policy.path=outputs/vla_pick_merged_200ep/checkpoints/025000/pretrained_model \
      --policy.device=cuda \
      --policy.use_amp=true \
      --dataset.repo_id=kmg0620/eval_vla_pick_merged_200ep \
      --dataset.single_task="Pick up the battery and put it in the box." \
      --dataset.num_episodes=1 \
      --dataset.episode_time_s=50 \
      --dataset.fps=30 \
      --dataset.push_to_hub=false

The important part is that the policy path below mirrors LeRobot's
lerobot_record.record_loop:

    robot.get_observation()
    robot_observation_processor(...)
    build_dataset_frame(...)
    predict_action(...)
    make_robot_action(...)
    robot_action_processor(...)
    robot.send_action(...)
    dataset.add_frame(...)
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass, replace
from typing import Callable
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
from lerobot.datasets.pipeline_features import (
    aggregate_pipeline_dataset_features,
    create_initial_features,
)
from lerobot.datasets.utils import ACTION, OBS_STR, build_dataset_frame, combine_feature_dicts
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.utils import make_robot_action
from lerobot.processor import make_default_processors
from lerobot.processor.rename_processor import rename_stats
from lerobot.utils.control_utils import predict_action
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import get_safe_torch_device

from telerobot.config import load_robot


DEFAULT_CHECKPOINT = "outputs/vla_pick_merged_200ep/checkpoints/050000/pretrained_model"
DEFAULT_DATASET_REPO_ID = "kmg0620/eval_vla_pick_merged_200ep"
DEFAULT_TASK = "Pick up the battery and put it in the box."
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_END_POSE_LEFT = "skill1_end_left.json"
DEFAULT_END_POSE_RIGHT = "skill1_end_right.json"
# Early-stop target = config.yaml's initial_pose (where every recorded episode
# ENDS via record_both_arms_return). The model is trained to return to this
# pose at task completion, so seeing the left arm here = task done.
# Only LEFT arm is checked by default — right arm wobbles during task and can
# false-trigger; left is clamped at HOME during pick and only moves back at the
# very end, making it a reliable "done" signal.
# vla_pick_v4_merged (196ep) 학습 데이터의 마지막 frame action 평균 — pick_battery_best
# (옛 initial_pose) + pick_bomb (새 initial_pose) 가 섞여 있어서 평균값이 두 분포를
# 8° tolerance 안에서 동시에 커버.
DEFAULT_END_POSE_LEFT_VALUES = {
    "shoulder_pan.pos": -11.34,
    "shoulder_lift.pos": -102.06,
    "elbow_flex.pos": 99.87,
    "wrist_flex.pos": -1.11,
    "wrist_roll.pos": -4.42,
    "gripper.pos": 1.24,
}
DEFAULT_END_POSE_RIGHT_VALUES: dict[str, float] = {}  # disabled (oscillates during task)


@dataclass
class DirectSmolVLAConfig:
    """Config for an in-process rollout that mirrors lerobot-record defaults."""

    checkpoint: str = DEFAULT_CHECKPOINT
    config: str = "config.yaml"
    task: str = DEFAULT_TASK
    dataset_repo_id: str = DEFAULT_DATASET_REPO_ID
    dataset_root: str | None = None
    episode_time_s: float = 50.0
    fps: int = 30
    num_episodes: int = 1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True
    push_to_hub: bool = False
    reset_dataset: bool = True
    early_stop_after_s: float | None = 15.0
    early_stop_left_pose: str | None = DEFAULT_END_POSE_LEFT
    early_stop_right_pose: str | None = DEFAULT_END_POSE_RIGHT
    early_stop_tolerance: float = 8.0  # 모터 흔들림(±수도) 흡수 — 너무 빡빡하면 트리거 안 됨
    early_stop_consecutive_frames: int = 5

    # LeRobot DatasetRecordConfig defaults used by lerobot-record v0.4.4.
    vcodec: str = "libsvtav1"
    streaming_encoding: bool = False
    encoder_queue_maxsize: int = 30
    encoder_threads: int | None = None
    image_writer_processes: int = 0
    image_writer_threads_per_camera: int = 4
    video_encoding_batch_size: int = 1
    rename_map: dict[str, str] | None = None


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def json_dict(value: str) -> dict[str, str]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return parsed


def dataset_root(repo_id: str, root: str | None) -> Path:
    return Path(root) if root is not None else HF_LEROBOT_HOME / repo_id


def reset_dataset_dir(repo_id: str, root: str | None) -> None:
    path = dataset_root(repo_id, root)
    if path.exists():
        print(f"Removing existing eval dataset: {path}")
        shutil.rmtree(path)


def _normalize_pose_keys(raw_pose: dict) -> dict[str, float]:
    pose = {}
    for key, value in raw_pose.items():
        motor_key = str(key)
        if not motor_key.endswith(".pos"):
            motor_key = f"{motor_key}.pos"
        pose[motor_key] = float(value)
    return pose


def load_pose_file(path: str | None) -> dict[str, float] | None:
    if path is None:
        return None
    pose_path = Path(path)
    if not pose_path.is_absolute():
        pose_path = PROJECT_ROOT / pose_path
    if not pose_path.exists():
        print(f"Early-stop pose file not found: {pose_path}")
        return None
    try:
        raw_pose = json.loads(pose_path.read_text())
        if not isinstance(raw_pose, dict):
            raise ValueError("pose JSON must be an object")
        return _normalize_pose_keys(raw_pose)
    except Exception as e:
        print(f"Failed to load early-stop pose {pose_path}: {e}")
        return None


def load_early_stop_targets(args) -> dict[str, dict[str, float]]:
    targets = {}
    left_pose = load_pose_file(args.early_stop_left_pose) or DEFAULT_END_POSE_LEFT_VALUES
    right_pose = load_pose_file(args.early_stop_right_pose) or DEFAULT_END_POSE_RIGHT_VALUES
    if left_pose:
        targets["left"] = left_pose
    if right_pose:
        targets["right"] = right_pose
    return targets


def _obs_motor_value(obs: dict, side: str, motor_key: str):
    candidates = (
        f"{side}_{motor_key}",
        f"{side}_arm_{motor_key}",
        f"{side}.{motor_key}",
        motor_key,
    )
    for key in candidates:
        if key in obs:
            return obs[key]
    return None


def _pose_match_error(
    obs: dict,
    side: str,
    target_pose: dict[str, float],
) -> tuple[bool, float]:
    diffs = []
    for motor_key, target_value in target_pose.items():
        observed = _obs_motor_value(obs, side, motor_key)
        if observed is None:
            return False, float("inf")
        diffs.append(abs(float(observed) - target_value))
    if not diffs:
        return False, float("inf")
    return True, max(diffs)


def reached_early_stop_pose(
    obs: dict,
    targets: dict[str, dict[str, float]],
    tolerance: float,
) -> tuple[bool, float]:
    if not targets:
        return False, float("inf")
    errors = []
    for side, target_pose in targets.items():
        matched, error = _pose_match_error(obs, side, target_pose)
        if not matched:
            return False, float("inf")
        errors.append(error)
    max_error = max(errors) if errors else float("inf")
    return max_error <= tolerance, max_error


def make_dataset_features(robot, teleop_action_processor, robot_observation_processor) -> dict:
    """Build features the same way lerobot-record does for policy evaluation."""
    return combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=True,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=True,
        ),
    )


def create_eval_dataset(args, robot, dataset_features) -> LeRobotDataset:
    return LeRobotDataset.create(
        repo_id=args.dataset_repo_id,
        fps=args.fps,
        root=args.dataset_root,
        robot_type=robot.name,
        features=dataset_features,
        use_videos=True,
        image_writer_processes=args.image_writer_processes,
        image_writer_threads=args.image_writer_threads_per_camera * len(robot.cameras),
        batch_encoding_size=args.video_encoding_batch_size,
        vcodec=args.vcodec,
        streaming_encoding=args.streaming_encoding,
        encoder_queue_maxsize=args.encoder_queue_maxsize,
        encoder_threads=args.encoder_threads,
    )


def load_policy(args, dataset: LeRobotDataset):
    policy_cfg = PreTrainedConfig.from_pretrained(args.checkpoint)
    policy_cfg.pretrained_path = args.checkpoint
    policy_cfg.device = args.device
    policy_cfg.use_amp = args.use_amp

    policy = make_policy(policy_cfg, ds_meta=dataset.meta)
    policy.to(torch.device(args.device))
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=args.checkpoint,
        dataset_stats=rename_stats(dataset.meta.stats, args.rename_map or {}),
        preprocessor_overrides={
            "device_processor": {"device": args.device},
            "rename_observations_processor": {"rename_map": args.rename_map or {}},
        },
    )
    return policy, preprocessor, postprocessor


def run_episode(
    *,
    robot,
    dataset: LeRobotDataset,
    policy,
    preprocessor,
    postprocessor,
    robot_action_processor,
    robot_observation_processor,
    task: str,
    fps: int,
    episode_time_s: float,
    early_stop_targets: dict[str, dict[str, float]] | None = None,
    early_stop_after_s: float | None = None,
    early_stop_tolerance: float = 3.0,
    early_stop_consecutive_frames: int = 5,
    camera_frame_provider: Callable[[], dict[str, np.ndarray]] | None = None,
) -> tuple[int, str | None]:
    """Run one policy-controlled episode, matching lerobot-record's action path."""
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    frame_count = 0
    stable_end_pose_frames = 0
    early_stop_reason = None
    start_episode_t = time.perf_counter()
    timestamp = 0.0

    while timestamp < episode_time_s:
        start_loop_t = time.perf_counter()
        elapsed_episode_s = start_loop_t - start_episode_t

        obs = robot.get_observation()
        if camera_frame_provider is not None:
            obs.update(camera_frame_provider())

        if (
            early_stop_targets
            and early_stop_after_s is not None
            and elapsed_episode_s >= early_stop_after_s
        ):
            reached, pose_error = reached_early_stop_pose(
                obs, early_stop_targets, early_stop_tolerance
            )
            if reached:
                stable_end_pose_frames += 1
                if stable_end_pose_frames >= max(1, early_stop_consecutive_frames):
                    early_stop_reason = (
                        f"end pose reached after {elapsed_episode_s:.1f}s "
                        f"(max error={pose_error:.2f}, stable_frames={stable_end_pose_frames})"
                    )
                    break
            else:
                stable_end_pose_frames = 0

        obs_processed = robot_observation_processor(obs)
        observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)

        action_values = predict_action(
            observation=observation_frame,
            policy=policy,
            device=get_safe_torch_device(policy.config.device),
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            use_amp=policy.config.use_amp,
            task=task,
            robot_type=robot.robot_type,
        )

        action_for_robot = make_robot_action(action_values, dataset.features)
        robot_action_to_send = robot_action_processor((action_for_robot, obs))
        robot.send_action(robot_action_to_send)

        action_frame = build_dataset_frame(dataset.features, action_for_robot, prefix=ACTION)
        dataset.add_frame({**observation_frame, **action_frame, "task": task})

        frame_count += 1
        dt_s = time.perf_counter() - start_loop_t
        if dt_s > 1.0 / fps:
            print(
                f"Warning: loop slower than target ({1.0 / dt_s:.1f} Hz < {fps} Hz). "
                "Policy inference, camera capture, or CPU load may be the bottleneck."
            )
        precise_sleep(max(1.0 / fps - dt_s, 0.0))
        timestamp = time.perf_counter() - start_episode_t

    return frame_count, early_stop_reason


class DirectSmolVLARunner:
    """Reusable in-process SmolVLA runner for CLI and dashboard integration.

    It intentionally creates its own full LeRobot robot from config.yaml on
    each execute() call. That matches the old device handoff model: the
    dashboard releases serial/camera devices, this runner owns them for one
    policy episode, then everything is closed again.
    """

    def __init__(
        self,
        config: DirectSmolVLAConfig,
        robot=None,
        camera_frame_provider: Callable[[], dict[str, np.ndarray]] | None = None,
    ):
        self.config = config
        self.robot = robot
        self.camera_frame_provider = camera_frame_provider
        self.last_error: Exception | None = None
        self.last_stop_reason: str | None = None

    def execute(self, task: str | None = None) -> tuple[bool, float, int]:
        args = self.config if task is None else replace(self.config, task=task)
        if args.rename_map is None:
            args = replace(args, rename_map={})

        t_start = time.perf_counter()
        total_frames = 0
        robot = None
        dataset = None
        should_disconnect_robot = False
        self.last_error = None
        self.last_stop_reason = None

        try:
            if args.reset_dataset:
                reset_dataset_dir(args.dataset_repo_id, args.dataset_root)

            early_stop_targets = {}
            if args.early_stop_after_s is not None:
                early_stop_targets = load_early_stop_targets(args)
                if early_stop_targets:
                    print(
                        "Early stop enabled: "
                        f"after {args.early_stop_after_s:.1f}s, "
                        f"tolerance={args.early_stop_tolerance:.2f}, "
                        f"stable_frames={args.early_stop_consecutive_frames}"
                    )
                else:
                    print("Early stop disabled: no end-pose targets loaded.")

            teleop_action_processor, robot_action_processor, robot_observation_processor = (
                make_default_processors()
            )

            print(f"Loading robot from {args.config}")
            feature_robot, _cfg = load_robot(args.config)
            robot = self.robot if self.robot is not None else feature_robot
            dataset_features = make_dataset_features(
                feature_robot, teleop_action_processor, robot_observation_processor
            )
            dataset = create_eval_dataset(args, feature_robot, dataset_features)

            print(f"Loading policy: {args.checkpoint}")
            policy, preprocessor, postprocessor = load_policy(args, dataset)

            print("Connecting robot")
            if not robot.is_connected:
                robot.connect()
                should_disconnect_robot = True

            with VideoEncodingManager(dataset):
                for episode_idx in range(args.num_episodes):
                    print(
                        f"Episode {episode_idx + 1}/{args.num_episodes}: "
                        f"{args.episode_time_s:.1f}s @ {args.fps} FPS"
                    )
                    frames, stop_reason = run_episode(
                        robot=robot,
                        dataset=dataset,
                        policy=policy,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        task=args.task,
                        fps=args.fps,
                        episode_time_s=args.episode_time_s,
                        early_stop_targets=early_stop_targets,
                        early_stop_after_s=args.early_stop_after_s,
                        early_stop_tolerance=args.early_stop_tolerance,
                        early_stop_consecutive_frames=args.early_stop_consecutive_frames,
                        camera_frame_provider=self.camera_frame_provider,
                    )
                    total_frames += frames
                    if stop_reason:
                        self.last_stop_reason = stop_reason
                        print(f"Early stop: {stop_reason}")
                    print(f"Saving episode ({frames} frames)")
                    dataset.save_episode()
                    if stop_reason:
                        break

            success = True
        except Exception as e:
            self.last_error = e
            print(f"Direct SmolVLA failed: {e}")
            success = False
        finally:
            if dataset is not None:
                try:
                    dataset.finalize()
                    if args.push_to_hub:
                        dataset.push_to_hub()
                except Exception as e:
                    self.last_error = e
                    success = False
                    print(f"Dataset finalization failed: {e}")
            if should_disconnect_robot and robot is not None and robot.is_connected:
                try:
                    robot.disconnect()
                except Exception as e:
                    self.last_error = e
                    success = False
                    print(f"Robot disconnect failed: {e}")

        return success, time.perf_counter() - t_start, total_frames


def config_from_args(args) -> DirectSmolVLAConfig:
    return DirectSmolVLAConfig(
        checkpoint=args.checkpoint,
        config=args.config,
        task=args.task,
        dataset_repo_id=args.dataset_repo_id,
        dataset_root=args.dataset_root,
        episode_time_s=args.episode_time_s,
        fps=args.fps,
        num_episodes=args.num_episodes,
        device=args.device,
        use_amp=args.use_amp,
        push_to_hub=args.push_to_hub,
        reset_dataset=args.reset_dataset,
        early_stop_after_s=args.early_stop_after_s,
        early_stop_left_pose=args.early_stop_left_pose,
        early_stop_right_pose=args.early_stop_right_pose,
        early_stop_tolerance=args.early_stop_tolerance,
        early_stop_consecutive_frames=args.early_stop_consecutive_frames,
        vcodec=args.vcodec,
        streaming_encoding=args.streaming_encoding,
        encoder_queue_maxsize=args.encoder_queue_maxsize,
        encoder_threads=args.encoder_threads,
        image_writer_processes=args.image_writer_processes,
        image_writer_threads_per_camera=args.image_writer_threads_per_camera,
        video_encoding_batch_size=args.video_encoding_batch_size,
        rename_map=args.rename_map,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a one-episode SmolVLA rollout without spawning lerobot-record."
    )
    parser.add_argument("--checkpoint", "--policy-path", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--episode-time-s", type=float, default=50.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-amp", type=str_to_bool, default=True)
    parser.add_argument("--push-to-hub", type=str_to_bool, default=False)
    parser.add_argument(
        "--reset-dataset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete the eval dataset directory before starting, matching the rm -rf command.",
    )
    parser.add_argument(
        "--early-stop-after-s",
        type=float,
        default=15.0,
        help="Start checking the CLI skill1_end pose after this many seconds; "
             "use a negative value to disable.",
    )
    parser.add_argument("--early-stop-left-pose", default=DEFAULT_END_POSE_LEFT)
    parser.add_argument("--early-stop-right-pose", default=DEFAULT_END_POSE_RIGHT)
    parser.add_argument(
        "--early-stop-tolerance",
        type=float,
        default=3.0,
        help="Max per-motor absolute position error allowed for end-pose detection.",
    )
    parser.add_argument(
        "--early-stop-consecutive-frames",
        type=int,
        default=5,
        help="Number of consecutive in-tolerance frames required before stopping.",
    )

    # LeRobot DatasetRecordConfig defaults used by lerobot-record v0.4.4.
    parser.add_argument("--vcodec", default="libsvtav1")
    parser.add_argument("--streaming-encoding", type=str_to_bool, default=False)
    parser.add_argument("--encoder-queue-maxsize", type=int, default=30)
    parser.add_argument("--encoder-threads", type=int, default=None)
    parser.add_argument("--image-writer-processes", type=int, default=0)
    parser.add_argument("--image-writer-threads-per-camera", type=int, default=4)
    parser.add_argument("--video-encoding-batch-size", type=int, default=1)
    parser.add_argument("--rename-map", type=json_dict, default={})
    args = parser.parse_args()
    if args.early_stop_after_s is not None and args.early_stop_after_s < 0:
        args.early_stop_after_s = None
    return args


def main():
    args = parse_args()
    runner = DirectSmolVLARunner(config_from_args(args))
    success, elapsed, frames = runner.execute()
    print(f"Done. success={success} elapsed={elapsed:.1f}s frames={frames}")
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
