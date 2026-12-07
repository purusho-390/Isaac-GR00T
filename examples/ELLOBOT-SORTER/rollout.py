"""
ELLOBOT-SORTER closed-loop rollout (high-speed conveyor delta robot).

Latency budget: <8ms total from camera frame to motor command.
Control rate: 60 Hz (one action every 16.7ms; 4-step chunk = 67ms lookahead).

Usage:
    uv run python gr00t/eval/run_gr00t_server.py \
        --embodiment-tag ELLOBOT_SORTER --model-path /path/to/checkpoint
    uv run python examples/ELLOBOT-SORTER/rollout.py
"""

import argparse
import time

import numpy as np

from gr00t.policy.server_client import PolicyClient

# Delta robot workspace limits (metres from centre)
WORKSPACE_LIMIT = 0.20


def get_sorter_state() -> dict:
    # TODO: /conveyor/state (belt speed, item pose from vision)
    return {
        "belt_speed_ms": np.array([0.4]),
        "item_pos_x":    np.array([0.0]),
        "item_pos_y":    np.array([0.0]),
        "item_pos_z":    np.array([0.05]),
        "item_class_id": np.array([0.0]),   # class index (normalised)
        "item_weight_g": np.array([500.0]),
    }


def send_delta_command(action: np.ndarray) -> None:
    dx, dy, dz = action
    dx = np.clip(dx, -WORKSPACE_LIMIT, WORKSPACE_LIMIT)
    dy = np.clip(dy, -WORKSPACE_LIMIT, WORKSPACE_LIMIT)
    dz = np.clip(dz, -WORKSPACE_LIMIT, WORKSPACE_LIMIT)
    # TODO: publish geometry_msgs/Point to /delta_robot/cartesian_cmd
    print(f"[SORTER] Δx={dx:.4f}  Δy={dy:.4f}  Δz={dz:.4f}")


def rollout(client: PolicyClient, max_steps: int = 1200, hz: float = 60.0) -> None:
    dt = 1.0 / hz
    instruction = "sort items by class to the correct chute"
    print(f"[SORTER] Running at {hz:.0f} Hz — {max_steps} steps\n")

    latencies = []
    for step in range(max_steps):
        t0 = time.monotonic()

        obs = {
            "video": {
                "overhead_camera_a": np.zeros((1, 720, 1280, 3), dtype=np.uint8),
                "overhead_camera_b": np.zeros((1, 720, 1280, 3), dtype=np.uint8),
            },
            "state": get_sorter_state(),
            "annotation.human.task_description": instruction,
        }

        result = client.get_action(obs)
        # action shape: (4, 3) — execute first step of 4-step chunk
        send_delta_command(result["action"][0])

        elapsed = time.monotonic() - t0
        latencies.append(elapsed * 1000)
        time.sleep(max(0.0, dt - elapsed))

        if step % 120 == 0 and latencies:
            p99 = np.percentile(latencies, 99)
            print(f"[SORTER] Step {step} — p99 latency: {p99:.1f}ms "
                  f"(target <8ms)")
            latencies.clear()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--max-steps", type=int, default=1200)
    args = p.parse_args()
    rollout(PolicyClient(args.host, args.port), args.max_steps)


if __name__ == "__main__":
    main()
