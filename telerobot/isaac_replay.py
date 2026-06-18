"""Replay trajectory.json on dual SO-101 setup in our Isaac Sim scene.

USD scene: /TableEnv/so101_robot_1, /TableEnv/so101_robot_2
(robot_1 is the "1st arm" on the right side; robot_2 is in front of the box.)

If left/right mapping looks swapped, swap LEFT_ARM_PRIM and RIGHT_ARM_PRIM.

Run in Isaac Sim → Window → Script Editor.
"""

import json
import math
from pathlib import Path

import numpy as np
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation

# =================== CONFIG ===================

TRAJECTORY_PATH = "/home/delivery/team5/telerobot/trajectory.json"

# trajectory.json "left"/"right" → our scene prims
# Swap if videos look mirrored.
LEFT_ARM_PRIM  = "/TableEnv/so101_robot_2"   # robot_2 (in front of box)
RIGHT_ARM_PRIM = "/TableEnv/so101_robot_1"   # robot_1 (1st arm)

# Motor base names (without any namespace prefix). The script will
# match dof_names by suffix, so namespaces like "robot_1_shoulder_pan"
# are handled automatically.
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]

# Motors whose stored values are in degrees and need rad conversion.
DEG_TO_RAD_MOTORS = set(MOTORS)

RAMP_SECONDS = 2.0
SIM_DT_SUBSTEPS = 6
SPEED = 1.0

# ==============================================


def load_trajectory(path: str) -> dict:
    return json.loads(Path(path).read_text())


def get_articulation(prim_path: str, name: str) -> SingleArticulation:
    art = SingleArticulation(prim_path=prim_path, name=name)
    art.initialize()
    return art


def value_to_rad(motor: str, val_deg: float) -> float:
    return math.radians(val_deg) if motor in DEG_TO_RAD_MOTORS else val_deg


def match_motor_to_dof(motor: str, dof_names: list) -> str | None:
    """Match a motor (e.g. 'shoulder_pan') to a dof_name regardless of namespace.
    Picks the dof_name that equals motor or endswith '_'+motor."""
    for dn in dof_names:
        if dn == motor or dn.endswith("_" + motor) or dn.endswith("/" + motor):
            return dn
    return None


def build_motor_to_index(dof_names: list) -> dict:
    """Return dict: motor_base_name -> index in dof_names."""
    out = {}
    for motor in MOTORS:
        dn = match_motor_to_dof(motor, dof_names)
        if dn is None:
            print(f"  ⚠️  no dof matches motor '{motor}'  (dof_names: {dof_names})")
            continue
        out[motor] = dof_names.index(dn)
    return out


def sample_to_q(sample_side: dict, motor_idx: dict, n_dof: int) -> np.ndarray:
    q = np.zeros(n_dof, dtype=np.float32)
    for motor, idx in motor_idx.items():
        key = f"{motor}.pos"
        if key in sample_side:
            q[idx] = value_to_rad(motor, float(sample_side[key]))
    return q


def main():
    world = World.instance() if World.instance() is not None else World()
    if not world.is_playing():
        world.play()
    world.step(render=True)

    left = get_articulation(LEFT_ARM_PRIM, "so101_left")
    right = get_articulation(RIGHT_ARM_PRIM, "so101_right")
    print(f"✅ left  prim={LEFT_ARM_PRIM}")
    print(f"   dof_names = {left.dof_names}")
    print(f"✅ right prim={RIGHT_ARM_PRIM}")
    print(f"   dof_names = {right.dof_names}")

    left_idx = build_motor_to_index(left.dof_names)
    right_idx = build_motor_to_index(right.dof_names)
    print(f"   left  motor->idx = {left_idx}")
    print(f"   right motor->idx = {right_idx}")

    traj = load_trajectory(TRAJECTORY_PATH)
    samples = traj["samples"]
    interval = traj["interval_s"] / max(SPEED, 1e-3)
    print(f"📂 {len(samples)} samples, interval={interval:.3f}s (speed={SPEED}x)")

    sides = {
        "left":  (left,  left_idx,  len(left.dof_names)),
        "right": (right, right_idx, len(right.dof_names)),
    }

    # --- Ramp from current pose to first sample ---
    print(f"🪜 Ramping to first sample over {RAMP_SECONDS:.1f}s...")
    first = samples[0]
    start_q = {s: a.get_joint_positions() for s, (a, _, _) in sides.items()}
    target_q = {s: sample_to_q(first[s], idx, n) for s, (_, idx, n) in sides.items()}
    n_ramp = max(1, int(RAMP_SECONDS * 60))
    for k in range(1, n_ramp + 1):
        t = k / n_ramp
        for s, (a, _, _) in sides.items():
            q = start_q[s] + (target_q[s] - start_q[s]) * t
            a.set_joint_position_targets(q)
        world.step(render=True)

    # --- Stream samples ---
    print(f"▶️  Playing {len(samples)} samples...")
    prev_q = {s: target_q[s] for s in sides}
    for i in range(1, len(samples)):
        sample = samples[i]
        next_q = {s: sample_to_q(sample[s], idx, n) for s, (_, idx, n) in sides.items()}
        for k in range(1, SIM_DT_SUBSTEPS + 1):
            t = k / SIM_DT_SUBSTEPS
            for s, (a, _, _) in sides.items():
                q = prev_q[s] + (next_q[s] - prev_q[s]) * t
                a.set_joint_position_targets(q)
            world.step(render=True)
        prev_q = next_q
        if i % 10 == 0:
            print(f"  ▶ {i}/{len(samples)-1}  t={sample['t']:6.2f}s")

    print("✅ Done.")


main()