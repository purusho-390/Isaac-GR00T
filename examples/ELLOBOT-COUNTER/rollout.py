"""
ELLOBOT-COUNTER closed-loop rollout (aerial inventory counting drone).

Usage:
    uv run python gr00t/eval/run_gr00t_server.py \
        --embodiment-tag ELLOBOT_COUNTER --model-path /path/to/checkpoint
    uv run python examples/ELLOBOT-COUNTER/rollout.py \
        --instruction "count inventory in aisle 3 racks R1 to R8"
"""

import argparse
import time

import numpy as np

from gr00t.policy.server_client import PolicyClient

# Safety: auto-land if battery below threshold
BATTERY_LAND_THRESHOLD_V = 14.4   # 4S LiPo ~3.6V/cell minimum


def get_drone_state() -> dict:
    # TODO: subscribe to /mavros/local_position/odom, /mavros/battery
    return {
        "pos_x": np.array([0.0]), "pos_y": np.array([0.0]), "pos_z": np.array([2.5]),
        "vel_x": np.array([0.0]), "vel_y": np.array([0.0]), "vel_z": np.array([0.0]),
        "roll":  np.array([0.0]), "pitch": np.array([0.0]), "yaw":   np.array([0.0]),
        "altitude_m":        np.array([2.5]),
        "battery_v":         np.array([16.0]),
        "scan_progress_pct": np.array([0.0]),
    }


def send_thrust_command(action: np.ndarray) -> None:
    tfl, tfr, trl, trr, yaw_rate, alt_delta = action
    # TODO: publish mavros_msgs/RCOverride or actuator_control
    print(f"[COUNTER] thrust=[{tfl:.2f},{tfr:.2f},{trl:.2f},{trr:.2f}]  "
          f"yaw={yaw_rate:.3f}  alt_Δ={alt_delta:.3f}")


def rollout(client: PolicyClient, instruction: str, max_steps: int = 600, hz: float = 20.0) -> None:
    dt = 1.0 / hz
    print(f"[COUNTER] Scan task: '{instruction}'\n")

    for step in range(max_steps):
        t0 = time.monotonic()

        state = get_drone_state()

        # Battery safety: initiate auto-land
        if state["battery_v"][0] < BATTERY_LAND_THRESHOLD_V:
            print("[COUNTER] Low battery — initiating auto-land.")
            break

        obs = {
            "video": {
                "downward_camera": np.zeros((1, 720, 1280, 3), dtype=np.uint8),
                "forward_camera":  np.zeros((1, 720, 1280, 3), dtype=np.uint8),
            },
            "state": state,
            "annotation.human.task_description": instruction,
        }

        result = client.get_action(obs)
        send_thrust_command(result["action"][0])

        elapsed = time.monotonic() - t0
        time.sleep(max(0.0, dt - elapsed))

        if step % 100 == 0:
            print(f"[COUNTER] Step {step}/{max_steps} — latency {elapsed*1000:.1f}ms")

    # Auto-land: descend at -0.2 m/s
    print("[COUNTER] Landing sequence started.")
    for _ in range(50):
        send_thrust_command(np.array([0.5, 0.5, 0.5, 0.5, 0.0, -0.2]))
        time.sleep(0.05)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--instruction", default="count all inventory items in aisle 3")
    p.add_argument("--max-steps", type=int, default=600)
    args = p.parse_args()
    rollout(PolicyClient(args.host, args.port), args.instruction, args.max_steps)


if __name__ == "__main__":
    main()
