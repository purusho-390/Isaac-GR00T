"""
ELLOBOT-CARRIER closed-loop rollout script.

Connects GR00T policy server to CARRIER's navigation + lift stack.

Usage:
    # Terminal 1
    uv run python gr00t/eval/run_gr00t_server.py \
        --embodiment-tag ELLOBOT_CARRIER \
        --model-path /path/to/carrier_checkpoint

    # Terminal 2
    uv run python examples/ELLOBOT-CARRIER/rollout.py \
        --instruction "move pallet from dock 2 to zone B shelf 3"
"""

import argparse
import time

import numpy as np

from gr00t.policy.server_client import PolicyClient


def get_depth_front() -> np.ndarray:
    # TODO: subscribe to /camera/depth_front/image_raw
    return np.zeros((480, 640, 3), dtype=np.uint8)


def get_depth_rear() -> np.ndarray:
    # TODO: subscribe to /camera/depth_rear/image_raw
    return np.zeros((480, 640, 3), dtype=np.uint8)


def get_carrier_state() -> dict:
    # TODO: subscribe to /odometry, /load_cells, /lift_encoder
    return {
        "pose_x":         np.array([0.0]),
        "pose_y":         np.array([0.0]),
        "yaw":            np.array([0.0]),
        "load_weight_kg": np.array([0.0]),
        "lift_height_m":  np.array([0.0]),
        "dock_proximity": np.array([1.0]),
        "belt_engaged":   np.array([0.0]),
        "battery_soc":    np.array([1.0]),
    }


def send_carrier_command(action: np.ndarray) -> None:
    vx, vy, yaw_rate, lift_delta = action
    # TODO: publish Twist to /cmd_vel + Float32 to /lift/cmd
    print(f"[CARRIER] vx={vx:.3f}  vy={vy:.3f}  yaw={yaw_rate:.3f}  lift_Δ={lift_delta:.4f}")


def rollout(client: PolicyClient, instruction: str, max_steps: int = 400, hz: float = 10.0) -> None:
    dt = 1.0 / hz
    print(f"[CARRIER] Task: '{instruction}'\n")

    for step in range(max_steps):
        t0 = time.monotonic()

        obs = {
            "video": {
                "depth_front": get_depth_front()[None],
                "depth_rear":  get_depth_rear()[None],
            },
            "state": get_carrier_state(),
            "annotation.human.task_description": instruction,
        }

        result = client.get_action(obs)
        send_carrier_command(result["action"][0])

        elapsed = time.monotonic() - t0
        time.sleep(max(0.0, dt - elapsed))

        if step % 50 == 0:
            print(f"[CARRIER] Step {step}/{max_steps} — latency {elapsed*1000:.1f}ms")

    send_carrier_command(np.zeros(4))
    print("[CARRIER] Task complete.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--instruction", default="transport pallet to zone A dock 1")
    p.add_argument("--max-steps", type=int, default=400)
    args = p.parse_args()

    rollout(PolicyClient(args.host, args.port), args.instruction, args.max_steps)


if __name__ == "__main__":
    main()
