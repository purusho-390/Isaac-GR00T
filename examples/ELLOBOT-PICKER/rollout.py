"""
ELLOBOT-PICKER closed-loop rollout script.

Connects GR00T policy server to the PICKER's 6-DOF arm control stack.
Requires Jetson AGX Orin as compute platform.

Usage:
    # Terminal 1
    uv run python gr00t/eval/run_gr00t_server.py \
        --embodiment-tag ELLOBOT_PICKER \
        --model-path /path/to/picker_checkpoint

    # Terminal 2
    uv run python examples/ELLOBOT-PICKER/rollout.py \
        --instruction "pick the blue box from bin A3-R2-L4"
"""

import argparse
import time

import numpy as np

from gr00t.policy.server_client import PolicyClient

# Force/torque safety limits (N, N·m)
FT_FORCE_LIMIT_N  = 50.0
FT_TORQUE_LIMIT_NM = 5.0

# Joint velocity safety limit (rad/s per joint)
JOINT_VEL_LIMIT = 0.5


def get_wrist_rgb() -> np.ndarray:
    # TODO: /camera/wrist/color/image_raw
    return np.zeros((480, 640, 3), dtype=np.uint8)


def get_wrist_depth() -> np.ndarray:
    # TODO: /camera/wrist/depth/image_raw (encode as 3-ch for consistency)
    return np.zeros((480, 640, 3), dtype=np.uint8)


def get_base_camera() -> np.ndarray:
    # TODO: /camera/base/color/image_raw
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def get_overhead_camera() -> np.ndarray:
    # TODO: /camera/overhead/color/image_raw
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def get_picker_state() -> dict:
    # TODO: subscribe to /joint_states, /ft_sensor, /gripper/state
    return {
        "joint_0": np.array([0.0]), "joint_1": np.array([0.0]),
        "joint_2": np.array([0.0]), "joint_3": np.array([0.0]),
        "joint_4": np.array([0.0]), "joint_5": np.array([0.0]),
        "joint_6": np.array([0.0]),
        "gripper_aperture": np.array([0.08]),  # metres
        "vacuum_pressure":  np.array([0.0]),
        "ft_fx": np.array([0.0]), "ft_fy": np.array([0.0]),
        "ft_fz": np.array([0.0]), "ft_tx": np.array([0.0]),
        "ft_ty": np.array([0.0]), "ft_tz": np.array([0.0]),
        "eef_x":  np.array([0.4]), "eef_y": np.array([0.0]),
        "eef_z":  np.array([0.3]),
        "eef_qx": np.array([0.0]), "eef_qy": np.array([0.0]),
        "eef_qz": np.array([0.0]), "eef_qw": np.array([1.0]),
    }


def check_ft_safety(state: dict) -> bool:
    """Return False (unsafe) if force/torque exceeds limits."""
    forces  = np.array([state[k][0] for k in ("ft_fx", "ft_fy", "ft_fz")])
    torques = np.array([state[k][0] for k in ("ft_tx", "ft_ty", "ft_tz")])
    if np.linalg.norm(forces) > FT_FORCE_LIMIT_N:
        print(f"[SAFETY] Force limit exceeded: {np.linalg.norm(forces):.1f} N")
        return False
    if np.linalg.norm(torques) > FT_TORQUE_LIMIT_NM:
        print(f"[SAFETY] Torque limit exceeded: {np.linalg.norm(torques):.1f} N·m")
        return False
    return True


def send_arm_command(action: np.ndarray) -> None:
    """Send arm_joints (7) + gripper (1) + vacuum (1) to robot."""
    joint_deltas = action[:7]
    gripper_cmd  = action[7]
    vacuum_cmd   = action[8]

    # Clamp joint velocities for safety
    joint_deltas = np.clip(joint_deltas, -JOINT_VEL_LIMIT, JOINT_VEL_LIMIT)

    # TODO: publish JointState deltas to /arm/joint_cmd
    # TODO: publish Float32 to /gripper/cmd
    # TODO: publish Bool to /vacuum/enable
    print(
        f"[PICKER] Δjoints={joint_deltas.round(3)}  "
        f"gripper={gripper_cmd:.3f}  vacuum={vacuum_cmd:.1f}"
    )


def rollout(client: PolicyClient, instruction: str, max_steps: int = 300, hz: float = 30.0) -> None:
    dt = 1.0 / hz
    print(f"[PICKER] Task: '{instruction}'\n")

    for step in range(max_steps):
        t0 = time.monotonic()

        state = get_picker_state()

        if not check_ft_safety(state):
            print("[PICKER] SAFETY STOP — force/torque limit exceeded.")
            send_arm_command(np.zeros(9))
            break

        obs = {
            "video": {
                "wrist_rgb":       get_wrist_rgb()[None],
                "wrist_depth":     get_wrist_depth()[None],
                "base_camera":     get_base_camera()[None],
                "overhead_camera": get_overhead_camera()[None],
            },
            "state": state,
            "annotation.human.task_description": instruction,
        }

        result = client.get_action(obs)
        # action shape: (16, 9) — execute first step of 16-step chunk
        send_arm_command(result["action"][0])

        elapsed = time.monotonic() - t0
        time.sleep(max(0.0, dt - elapsed))

        if step % 60 == 0:
            print(f"[PICKER] Step {step}/{max_steps} — latency {elapsed*1000:.1f}ms")

    send_arm_command(np.zeros(9))
    print("[PICKER] Rollout complete.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--instruction", default="pick the item from the bin and place it on the carrier")
    p.add_argument("--max-steps", type=int, default=300)
    args = p.parse_args()
    rollout(PolicyClient(args.host, args.port), args.instruction, args.max_steps)


if __name__ == "__main__":
    main()
