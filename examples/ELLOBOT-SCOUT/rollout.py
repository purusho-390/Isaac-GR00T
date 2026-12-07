"""
ELLOBOT-SCOUT closed-loop rollout script.

Connects the GR00T policy server to the SCOUT's ROS 2 navigation stack
via the ELLORA fleet controller interface (MQTT + gRPC).

Usage:
    # Terminal 1 — start GR00T policy server
    uv run python gr00t/eval/run_gr00t_server.py \
        --embodiment-tag ELLOBOT_SCOUT \
        --model-path /path/to/scout_checkpoint

    # Terminal 2 — run this rollout
    uv run python examples/ELLOBOT-SCOUT/rollout.py \
        --host localhost --port 5555 \
        --instruction "patrol zone A and B, report anomalies"
"""

import argparse
import time
from typing import Any

import numpy as np

from gr00t.policy.server_client import PolicyClient


# ── sensor mock helpers (replace with real ROS 2 subscribers) ─────────────

def get_stereo_frame() -> np.ndarray:
    """Returns latest stereo-left camera frame (H, W, 3) uint8."""
    # TODO: replace with `rospy.wait_for_message("/camera/color/image_raw", Image)`
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def get_stereo_right_frame() -> np.ndarray:
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def get_thermal_frame() -> np.ndarray:
    """Returns latest thermal camera frame (H, W, 3) uint8."""
    # TODO: replace with thermal camera ROS topic
    return np.zeros((120, 160, 3), dtype=np.uint8)


def get_robot_state() -> dict[str, np.ndarray]:
    """Returns current robot state dict matching modality config keys."""
    # TODO: replace with odometry + IMU subscribers
    return {
        "pose_x":  np.array([0.0]),
        "pose_y":  np.array([0.0]),
        "pose_z":  np.array([0.0]),
        "roll":    np.array([0.0]),
        "pitch":   np.array([0.0]),
        "yaw":     np.array([0.0]),
    }


def send_velocity_command(action: np.ndarray) -> None:
    """Send [vx, vy, vz, yaw_rate] to the motor controller via ROS 2."""
    vx, vy, vz, yaw_rate = action
    # TODO: publish geometry_msgs/Twist to /cmd_vel
    print(f"[CMD] vx={vx:.3f}  vy={vy:.3f}  vz={vz:.3f}  yaw={yaw_rate:.3f}")


# ── main rollout loop ──────────────────────────────────────────────────────

def build_observation(instruction: str) -> dict[str, Any]:
    """Build the observation dict expected by GR00T policy server."""
    return {
        "video": {
            "stereo_left":  get_stereo_frame()[None],   # (1, H, W, 3)
            "stereo_right": get_stereo_right_frame()[None],
            "thermal":      get_thermal_frame()[None],
        },
        "state": get_robot_state(),
        "annotation.human.task_description": instruction,
    }


def rollout(
    client: PolicyClient,
    instruction: str,
    max_steps: int = 500,
    control_hz: float = 10.0,
) -> None:
    dt = 1.0 / control_hz
    print(f"[SCOUT] Starting patrol — instruction: '{instruction}'")
    print(f"[SCOUT] Running {max_steps} steps @ {control_hz:.0f} Hz\n")

    for step in range(max_steps):
        t0 = time.monotonic()

        obs = build_observation(instruction)
        result = client.get_action(obs)

        # result["action"] shape: (action_horizon, action_dim) = (8, 4)
        action_chunk = result["action"]
        # Execute first action of the chunk (receding horizon)
        send_velocity_command(action_chunk[0])

        elapsed = time.monotonic() - t0
        sleep_time = max(0.0, dt - elapsed)
        time.sleep(sleep_time)

        if step % 50 == 0:
            print(f"[SCOUT] Step {step}/{max_steps} — policy latency: {elapsed*1000:.1f}ms")

    print("[SCOUT] Rollout complete. Sending zero velocity.")
    send_velocity_command(np.zeros(4))


def main() -> None:
    parser = argparse.ArgumentParser(description="ELLOBOT-SCOUT closed-loop rollout")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument(
        "--instruction",
        default="patrol the warehouse and report any anomalies or obstacles",
    )
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--control-hz", type=float, default=10.0)
    args = parser.parse_args()

    client = PolicyClient(host=args.host, port=args.port)
    rollout(
        client=client,
        instruction=args.instruction,
        max_steps=args.max_steps,
        control_hz=args.control_hz,
    )


if __name__ == "__main__":
    main()
