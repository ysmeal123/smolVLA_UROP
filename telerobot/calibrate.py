"""Calibrate SO101 follower arms with all 6 motors (including wrist_roll)."""

import argparse

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode


def calibrate(port: str, arm_id: str):
    bus = FeetechMotorsBus(
        port=port,
        motors={
            "shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES),
            "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
            "elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES),
            "wrist_flex": Motor(4, "sts3215", MotorNormMode.DEGREES),
            "wrist_roll": Motor(5, "sts3215", MotorNormMode.DEGREES),
            "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
        },
    )
    bus.connect()
    bus.disable_torque()

    for motor in bus.motors:
        bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)

    input(f"[{arm_id}] Move arm to the middle of its range of motion and press ENTER...")
    homing_offsets = bus.set_half_turn_homings()

    print(
        "Move ALL 6 joints sequentially through their entire ranges of motion.\n"
        "Recording positions. Press ENTER to stop..."
    )
    range_mins, range_maxes = bus.record_ranges_of_motion()

    calibration = {}
    for motor, m in bus.motors.items():
        calibration[motor] = MotorCalibration(
            id=m.id,
            drive_mode=0,
            homing_offset=homing_offsets[motor],
            range_min=range_mins[motor],
            range_max=range_maxes[motor],
        )

    bus.write_calibration(calibration)

    # Save to so_follower directory (where telerobot reads from)
    import json
    from pathlib import Path

    save_dir = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{arm_id}.json"

    data = {
        name: {
            "id": cal.id,
            "drive_mode": cal.drive_mode,
            "homing_offset": cal.homing_offset,
            "range_min": cal.range_min,
            "range_max": cal.range_max,
        }
        for name, cal in calibration.items()
    }
    with open(save_path, "w") as f:
        json.dump(data, f, indent=4)

    print(f"Calibration saved to {save_path}")
    bus.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate SO101 arm (all 6 motors)")
    parser.add_argument("--port", required=True, help="Serial port (e.g. /dev/ttyACM_L_FOLLOWER)")
    parser.add_argument("--id", required=True, help="Arm ID (e.g. duo_robot_left)")
    args = parser.parse_args()
    calibrate(args.port, args.id)
