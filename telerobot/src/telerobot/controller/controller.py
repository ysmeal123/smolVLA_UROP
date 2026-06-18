"""VR teleop controllers for single- and dual-arm follower robots."""

import copy
import time
from abc import ABC, abstractmethod

from lerobot.processor import RobotAction, RobotObservation
from lerobot.robots.robot import Robot
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.robots.bi_so_follower.bi_so_follower import BiSOFollower

from telerobot.config import ArmConfig, RobotConfig
from telerobot.controller.vr_processor import build_vr_to_arm_processor
from telerobot.controller.kinematics import build_kinematics


class Controller(ABC):
    """Base class for VR teleop controllers that manage processors and arm dispatch."""

    def __init__(self, robot: Robot, cfg: RobotConfig):
        self.robot = robot
        self.cfg = cfg
        self.has_initial_position = True

    def _read_obs_with_retry(self, arm, side: str, max_retries: int = 3, delay_s: float = 0.05):
        """Read arm observation with retries to recover from transient serial bus glitches.

        After heavy operations (push, video encoding, reset), the Feetech serial buffer
        can briefly fail with 'no status packet'. A short retry usually clears it.
        """
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                return arm.get_observation()
            except (ConnectionError, OSError) as err:
                last_err = err
                print(f"[{side}] obs read failed (attempt {attempt + 1}/{max_retries}): {err}")
                time.sleep(delay_s)
        # All retries exhausted — re-raise the last exception
        raise last_err  # type: ignore[misc]

    def _build_processor(self, motor_names: list[str], arm_cfg: ArmConfig):
        """Create a kinematics solver and VR-to-arm processor pipeline."""
        kinematics_solver = build_kinematics(
            arm_type=arm_cfg.type,
            motor_names=motor_names,
            regularization=arm_cfg.regularization,
        )
        return build_vr_to_arm_processor(
            motor_names=motor_names,
            kinematics_solver=kinematics_solver,
            end_effector_step_sizes=arm_cfg.end_effector_step_sizes,
            end_effector_bounds=arm_cfg.end_effector_bounds,
            max_ee_step_m=arm_cfg.max_ee_step_m,
            gripper_speed_factor=arm_cfg.gripper_speed_factor,
        )

    @abstractmethod
    def _build_processors(self) -> None:
        """Create VR-to-arm processor pipelines."""

    @abstractmethod
    def capture_initial_observations(self) -> None:
        """Capture the initial arm observations used for reset."""

    @abstractmethod
    def reset(self) -> None:
        """Reset the robot to its initial position and rebuild processors."""

    @abstractmethod
    def get_arm_observations(self) -> dict[str, RobotObservation]:
        """Return per-arm observations keyed by arm name."""

    @abstractmethod
    def process_vr_observation(self, vr_obs: dict) -> tuple[RobotObservation, RobotAction] | None:
        """Dispatch a VR observation to the appropriate arms.

        Returns:
            A (observation, action) tuple for dataset recording, or None.
        """


class SingleController(Controller):
    """Controller for a single SOFollower arm."""

    def __init__(self, robot: Robot, cfg: RobotConfig):
        super().__init__(robot, cfg)
        self.arm_name = next(iter(cfg.arms))  # "left" or "right" — matches VR controller side
        self._build_processors()

    def _build_processors(self) -> None:
        arm_cfg = self.cfg.arms[self.arm_name]
        self.processor = self._build_processor(
            list(self.robot.bus.motors.keys()),
            arm_cfg=arm_cfg,
        )

    def capture_initial_observations(self) -> None:
        current_obs = self.robot.get_observation()
        arm_cfg = self.cfg.arms[self.arm_name]
        if arm_cfg.initial_pose is None:
            self.initial_obs = current_obs
        else:
            obs = dict(current_obs)
            for motor, pos in arm_cfg.initial_pose.items():
                obs[f"{motor}.pos"] = float(pos)
            self.initial_obs = obs

    def reset(self) -> None:
        print("Resetting robot to initial position...")
        self.robot.send_action(self.initial_obs)
        self._build_processors()
        self.has_initial_position = True

    def get_arm_observations(self) -> dict[str, RobotObservation]:
        return {self.arm_name: self.robot.get_observation()}

    def process_vr_observation(self, vr_obs: dict) -> tuple[RobotObservation, RobotAction] | None:
        controller_obs = copy.deepcopy(vr_obs[self.arm_name])

        if controller_obs["enabled"]:
            self.has_initial_position = False
            # print(f"{self.arm_name.capitalize()} Arm VR Position: {controller_obs['pos']}")
        # else:
            # print(f"{self.arm_name.capitalize()} controller not enabled.")

        obs = self.robot.get_observation()
        joint_action = self.processor((controller_obs, obs))
        self.robot.send_action(joint_action)
        return obs, joint_action


class BiController(Controller):
    """Controller for a BiSOFollower (dual-arm) robot."""

    def __init__(self, robot: Robot, cfg: RobotConfig):
        super().__init__(robot, cfg)
        self._build_processors()

    def _build_processors(self) -> None:
        self.processors = {
            "left": self._build_processor(
                list(self.robot.left_arm.bus.motors.keys()),
                arm_cfg=self.cfg.arms["left"],
            ),
            "right": self._build_processor(
                list(self.robot.right_arm.bus.motors.keys()),
                arm_cfg=self.cfg.arms["right"],
            ),
        }

    def capture_initial_observations(self) -> None:
        self.initial_left_obs = self._initial_obs_for_arm("left", self.robot.left_arm)
        self.initial_right_obs = self._initial_obs_for_arm("right", self.robot.right_arm)

    def _initial_obs_for_arm(self, side: str, arm) -> RobotObservation:
        """Return fixed pose from config if provided, otherwise capture current pose."""
        arm_cfg = self.cfg.arms[side]
        current_obs = arm.get_observation()
        if arm_cfg.initial_pose is None:
            return current_obs
        # Replace motor positions with configured values; keep camera frames as-is.
        obs = dict(current_obs)
        for motor, pos in arm_cfg.initial_pose.items():
            obs[f"{motor}.pos"] = float(pos)
        print(f"Using fixed initial pose for {side} arm: {arm_cfg.initial_pose}")
        return obs

    def reset(self) -> None:
        print("Resetting robot to initial position (smooth)...")
        self._smooth_reset_dual(steps=20, dt=0.05)
        self._build_processors()
        self.has_initial_position = True

    def _smooth_reset_dual(self, steps: int = 20, dt: float = 0.05) -> None:
        """Interpolate both arms from current pose to initial pose over `steps` ticks.

        steps=20, dt=0.05 → 1 second total reset, ~20Hz motor commands.
        Slower commands give the serial bus and motors time to settle, which avoids
        the 'no status packet' errors after rapid reset+record cycles.
        """
        # Read current positions for both arms
        left_curr = self.robot.left_arm.get_observation()
        right_curr = self.robot.right_arm.get_observation()

        # Build per-step interpolated actions
        for i in range(1, steps + 1):
            alpha = i / steps
            left_step = self._interpolate_pose(left_curr, self.initial_left_obs, alpha)
            right_step = self._interpolate_pose(right_curr, self.initial_right_obs, alpha)
            self.robot.left_arm.send_action(left_step)
            self.robot.right_arm.send_action(right_step)
            time.sleep(dt)

    @staticmethod
    def _interpolate_pose(curr: dict, target: dict, alpha: float) -> dict:
        """Linearly interpolate motor positions from curr→target by alpha (0..1)."""
        out = {}
        for key, t_val in target.items():
            if not (isinstance(key, str) and key.endswith(".pos")):
                continue
            c_val = curr.get(key, t_val)
            try:
                out[key] = float(c_val) + (float(t_val) - float(c_val)) * alpha
            except (TypeError, ValueError):
                out[key] = t_val
        return out

    def get_arm_observations(self) -> dict[str, RobotObservation]:
        return {
            "left": self.robot.left_arm.get_observation(),
            "right": self.robot.right_arm.get_observation(),
        }

    def process_vr_observation(self, vr_obs: dict) -> tuple[RobotObservation, RobotAction] | None:
        combined_obs: RobotObservation = {}
        combined_action: RobotAction = {}

        for side in ("right", "left"):
            arm = getattr(self.robot, f"{side}_arm")
            controller_obs = copy.deepcopy(vr_obs[side])

            if controller_obs["enabled"]:
                self.has_initial_position = False
                print(f"{side.capitalize()} Arm VR Position: {controller_obs['pos']}")
            else:
                print(f"{side.capitalize()} controller not enabled.")

            obs = self._read_obs_with_retry(arm, side)
            joint_action = self.processors[side]((controller_obs, obs))
            arm.send_action(joint_action)

            combined_obs.update({f"{side}_{k}": v for k, v in obs.items()})
            combined_action.update({f"{side}_{k}": v for k, v in joint_action.items()})

        # Add camera observations from the full robot
        full_obs = self.robot.get_observation()
        for key in full_obs:
            if key not in combined_obs:
                combined_obs[key] = full_obs[key]

        return combined_obs, combined_action


def build_controller(robot: Robot, cfg: RobotConfig) -> Controller:
    """Create the appropriate controller based on the robot type."""
    if isinstance(robot, SOFollower):
        return SingleController(robot, cfg)
    if isinstance(robot, BiSOFollower):
        return BiController(robot, cfg)
    raise TypeError(f"Unsupported robot type: {type(robot).__name__}")
