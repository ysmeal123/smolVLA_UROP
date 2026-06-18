"""Robot 객체 구조 탐색"""

import argparse
from telerobot.config import load_robot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_bomb.yaml")
    args = parser.parse_args()

    robot, cfg = load_robot(args.config)
    robot.connect()

    print("=" * 70)
    print("ROBOT OBJECT STRUCTURE")
    print("=" * 70)
    print(f"\nRobot type: {type(robot).__name__}")
    print(f"\nRobot attrs: {[a for a in dir(robot) if not a.startswith('_')]}")

    print("\n" + "=" * 70)
    print("LEFT ARM (SOFollower)")
    print("=" * 70)
    left = robot.left_arm
    print(f"Type: {type(left).__name__}")
    attrs = [a for a in dir(left) if not a.startswith('_')]
    print(f"Attrs: {attrs}")

    # bus 객체 확인
    if hasattr(left, 'bus'):
        print(f"\nbus type: {type(left.bus).__name__}")
        bus_attrs = [a for a in dir(left.bus) if not a.startswith('_')]
        print(f"bus attrs: {bus_attrs}")
        
        # motor name 후보들
        for cand in ['motor_names', 'motors_dict', 'motor_ids', 'ids', 'names']:
            if hasattr(left.bus, cand):
                print(f"  bus.{cand}: {getattr(left.bus, cand)}")
        
        # serial 객체
        for cand in ['serial', 'port_handler', 'ser', 'port']:
            if hasattr(left.bus, cand):
                obj = getattr(left.bus, cand)
                print(f"  bus.{cand}: {type(obj).__name__}")

    # observation 한 번 읽어보기
    print("\n" + "=" * 70)
    print("OBSERVATION TEST")
    print("=" * 70)
    obs = robot.get_observation()
    if isinstance(obs, dict):
        for k, v in obs.items():
            shape = getattr(v, 'shape', None) or (len(v) if hasattr(v, '__len__') else 'scalar')
            print(f"  {k}: shape={shape}, sample={str(v)[:100]}")

    robot.disconnect()


if __name__ == "__main__":
    main()