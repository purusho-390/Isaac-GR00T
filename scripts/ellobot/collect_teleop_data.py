"""
ELLOBOT Teleoperation Data Collector.

Connects to a live ELLOBOT robot via ROS 2 and records sensor observations
+ human-provided actions to a LeRobot v2 compatible episode directory.

Supports two teleoperation modes:
  1. joystick  — gamepad / joystick input (all robots)
  2. kinematic — kinesthetic teaching by physically moving the arm (PICKER only)

Usage:
    # Record SCOUT patrol episode
    uv run python scripts/ellobot/collect_teleop_data.py \\
        --robot-type ELLOBOT_SCOUT \\
        --output-root data/ellobot_scout_real \\
        --mode joystick \\
        --task "patrol zone A and report anomalies"

    # Record PICKER episode (kinesthetic)
    uv run python scripts/ellobot/collect_teleop_data.py \\
        --robot-type ELLOBOT_PICKER \\
        --output-root data/ellobot_picker_real \\
        --mode kinematic \\
        --task "pick the blue box from bin A3 and place on carrier"

Requirements:
    pip install pygame  (joystick mode)
    ROS 2 Humble running with robot topics active
"""

import json
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import tyro


@dataclass
class TeleopConfig:
    robot_type: str
    """ELLOBOT_SCOUT / CARRIER / PICKER / COUNTER / SORTER / GUARD"""
    output_root: str
    """Root directory for collected LeRobot v2 episodes"""
    task: str
    """Natural-language task description for this episode"""
    mode: str = "joystick"
    """'joystick' or 'kinematic' (PICKER only)"""
    fps: int = 0
    """Recording FPS (0 = robot default)"""
    max_episode_length_s: float = 120.0
    """Maximum episode duration in seconds"""
    episode_start_idx: int = -1
    """Starting episode index (-1 = auto-detect from existing episodes)"""
    visualize: bool = True
    """Show live camera feed during recording"""


# ── Default FPS per robot ─────────────────────────────────────────────────
ROBOT_FPS = {
    "ELLOBOT_SCOUT":   10,
    "ELLOBOT_CARRIER": 10,
    "ELLOBOT_PICKER":  30,
    "ELLOBOT_COUNTER": 20,
    "ELLOBOT_SORTER":  60,
    "ELLOBOT_GUARD":   10,
}

# ── Joystick axis → action mapping ────────────────────────────────────────
JOYSTICK_MAPS = {
    "ELLOBOT_SCOUT": {
        "axes": {0: "vy", 1: "vx", 3: "yaw_rate"},
        "scales": {"vx": 0.5, "vy": 0.5, "vz": 0.0, "yaw_rate": 0.5},
    },
    "ELLOBOT_CARRIER": {
        "axes": {0: "vy", 1: "vx", 3: "yaw_rate", 4: "lift_delta"},
        "scales": {"vx": 0.3, "vy": 0.3, "yaw_rate": 0.3, "lift_delta": 0.05},
    },
    "ELLOBOT_GUARD": {
        "axes": {0: "vy", 1: "vx", 3: "yaw_rate", 4: "ptz_pan_delta", 5: "ptz_tilt_delta"},
        "scales": {"vx": 0.4, "vy": 0.4, "yaw_rate": 0.4,
                   "ptz_pan_delta": 0.3, "ptz_tilt_delta": 0.3},
    },
}


class EpisodeRecorder:
    """Records a single teleoperation episode to disk."""

    def __init__(self, episode_dir: Path, robot_type: str, fps: int, task: str):
        self.episode_dir = episode_dir
        self.robot_type  = robot_type
        self.fps         = fps
        self.task        = task
        self.frames: dict[str, list[np.ndarray]] = {}
        self.state_records:  list[dict] = []
        self.action_records: list[dict] = []
        self._frame_idx = 0

    def record_frame(
        self,
        cameras: dict[str, np.ndarray],
        state:   dict[str, float],
        action:  dict[str, float],
    ) -> None:
        t = self._frame_idx / self.fps
        # Cameras
        for cam_key, frame in cameras.items():
            self.frames.setdefault(cam_key, []).append(frame)
        # State
        self.state_records.append({"timestamp": t, **state})
        # Action
        self.action_records.append({"timestamp": t, **action})
        self._frame_idx += 1

    def save(self) -> Path:
        self.episode_dir.mkdir(parents=True, exist_ok=True)

        # Save camera frames as PNG sequence
        sensors_dir = self.episode_dir / "sensors"
        for cam_key, frames in self.frames.items():
            cam_dir = sensors_dir / cam_key
            cam_dir.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(frames):
                cv2.imwrite(str(cam_dir / f"frame_{i:06d}.png"), frame)

        # Save JSONL
        with open(self.episode_dir / "state.jsonl", "w") as f:
            for r in self.state_records:
                f.write(json.dumps(r) + "\n")
        with open(self.episode_dir / "action.jsonl", "w") as f:
            for r in self.action_records:
                f.write(json.dumps(r) + "\n")

        (self.episode_dir / "task.txt").write_text(self.task)
        print(f"  [SAVED] {self.episode_dir} — {self._frame_idx} frames")
        return self.episode_dir


# ── Stub sensor/actuator functions (replace with real ROS 2 subscribers) ──

def get_cameras(robot_type: str) -> dict[str, np.ndarray]:
    """Return latest camera frames. Replace with ROS 2 image subscribers."""
    camera_keys = {
        "ELLOBOT_SCOUT":   ["stereo_left", "stereo_right", "thermal"],
        "ELLOBOT_CARRIER": ["depth_front", "depth_rear"],
        "ELLOBOT_PICKER":  ["wrist_rgb", "wrist_depth", "base_camera", "overhead_camera"],
        "ELLOBOT_COUNTER": ["downward_camera", "forward_camera"],
        "ELLOBOT_SORTER":  ["overhead_camera_a", "overhead_camera_b"],
        "ELLOBOT_GUARD":   ["thermal_ptz", "rgb_ptz"],
    }
    return {k: np.zeros((480, 640, 3), dtype=np.uint8) for k in camera_keys[robot_type]}


def get_robot_state(robot_type: str) -> dict[str, float]:
    """Return current robot state. Replace with ROS 2 state subscribers."""
    defaults = {
        "ELLOBOT_SCOUT":   {"pose_x": 0.0, "pose_y": 0.0, "pose_z": 0.0,
                            "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "ELLOBOT_CARRIER": {"pose_x": 0.0, "pose_y": 0.0, "yaw": 0.0,
                            "load_weight_kg": 0.0, "lift_height_m": 0.0,
                            "dock_proximity": 1.0, "belt_engaged": 0.0, "battery_soc": 1.0},
        "ELLOBOT_PICKER":  {f"joint_{i}": 0.0 for i in range(7)} | {
                            "gripper_aperture": 0.08, "vacuum_pressure": 0.0,
                            "ft_fx": 0.0, "ft_fy": 0.0, "ft_fz": 0.0,
                            "ft_tx": 0.0, "ft_ty": 0.0, "ft_tz": 0.0,
                            "eef_x": 0.4, "eef_y": 0.0, "eef_z": 0.3,
                            "eef_qx": 0.0, "eef_qy": 0.0, "eef_qz": 0.0, "eef_qw": 1.0},
        "ELLOBOT_COUNTER": {"pos_x": 0.0, "pos_y": 0.0, "pos_z": 2.5,
                            "vel_x": 0.0, "vel_y": 0.0, "vel_z": 0.0,
                            "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                            "altitude_m": 2.5, "battery_v": 16.0, "scan_progress_pct": 0.0},
        "ELLOBOT_SORTER":  {"belt_speed_ms": 0.4, "item_pos_x": 0.0, "item_pos_y": 0.0,
                            "item_pos_z": 0.05, "item_class_id": 0.0, "item_weight_g": 500.0},
        "ELLOBOT_GUARD":   {"pose_x": 0.0, "pose_y": 0.0, "yaw": 0.0,
                            "gas_co_ppm": 0.0, "gas_co2_ppm": 400.0, "gas_voc_ppb": 0.0,
                            "smoke_level": 0.0, "temperature_c": 22.0, "humidity_pct": 55.0},
    }
    return defaults[robot_type]


def get_joystick_action(robot_type: str, joystick) -> dict[str, float]:
    """Read joystick axes and map to robot action. Uses pygame joystick."""
    mapping = JOYSTICK_MAPS.get(robot_type, {})
    action  = {k: 0.0 for k in mapping.get("scales", {})}

    # Dead-zone: ignore axis values < 0.05
    for axis_idx, action_key in mapping.get("axes", {}).items():
        try:
            val = joystick.get_axis(axis_idx)
            if abs(val) > 0.05:
                action[action_key] = val * mapping["scales"].get(action_key, 1.0)
        except Exception:
            pass
    return action


def get_kinematic_action(robot_type: str) -> dict[str, float]:
    """Read arm pose for kinesthetic teaching (PICKER only)."""
    # TODO: subscribe to /arm/joint_states and compute delta from last step
    return {f"arm_joints": [0.0] * 7, "gripper": 0.0, "vacuum": 0.0}


# ── Main recording loop ────────────────────────────────────────────────────

def _next_episode_idx(output_root: Path) -> int:
    existing = list(output_root.glob("episode_*"))
    return max((int(d.name.split("_")[1]) for d in existing), default=-1) + 1


def record_episode(cfg: TeleopConfig) -> None:
    """Run a single episode recording loop."""
    robot_type = cfg.robot_type.upper()
    fps        = cfg.fps if cfg.fps > 0 else ROBOT_FPS.get(robot_type, 10)
    output_root = Path(cfg.output_root)
    ep_idx      = (cfg.episode_start_idx if cfg.episode_start_idx >= 0
                   else _next_episode_idx(output_root))
    ep_dir      = output_root / f"episode_{ep_idx:06d}"

    recorder = EpisodeRecorder(ep_dir, robot_type, fps, cfg.task)
    dt        = 1.0 / fps
    max_steps = int(cfg.max_episode_length_s * fps)

    joystick = None
    if cfg.mode == "joystick":
        try:
            import pygame
            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() > 0:
                joystick = pygame.joystick.Joystick(0)
                joystick.init()
                print(f"[TELEOP] Joystick: {joystick.get_name()}")
            else:
                print("[TELEOP] No joystick found — using zero action.")
        except ImportError:
            print("[TELEOP] pygame not installed. Install: pip install pygame")

    print(f"\n[TELEOP] Robot:   {robot_type}")
    print(f"[TELEOP] Task:    '{cfg.task}'")
    print(f"[TELEOP] Episode: {ep_idx}")
    print(f"[TELEOP] FPS:     {fps}")
    print(f"[TELEOP] Press Ctrl+C to stop recording early.\n")
    print("  Starting in 3 seconds...")
    time.sleep(3)

    interrupted = False
    def _sigint_handler(sig, frame):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGINT, _sigint_handler)

    for step in range(max_steps):
        if interrupted:
            print("\n[TELEOP] Interrupted by user — saving partial episode.")
            break

        t0 = time.monotonic()

        cameras = get_cameras(robot_type)
        state   = get_robot_state(robot_type)

        if cfg.mode == "joystick" and joystick is not None:
            import pygame
            pygame.event.pump()
            action = get_joystick_action(robot_type, joystick)
        elif cfg.mode == "kinematic" and robot_type == "ELLOBOT_PICKER":
            action = get_kinematic_action(robot_type)
        else:
            action = {k: 0.0 for k in state}  # zero action fallback

        recorder.record_frame(cameras, state, action)

        if cfg.visualize and cameras:
            first_cam = next(iter(cameras.values()))
            cv2.imshow(f"ELLOBOT-{robot_type.split('_')[1]} Recording", first_cam)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[TELEOP] 'q' pressed — stopping recording.")
                break

        elapsed = time.monotonic() - t0
        time.sleep(max(0.0, dt - elapsed))

        if step % (fps * 10) == 0:
            print(f"  Step {step}/{max_steps} — {step/fps:.1f}s elapsed")

    cv2.destroyAllWindows()
    saved_path = recorder.save()
    print(f"\n[TELEOP] ✓ Episode {ep_idx} saved: {saved_path}")
    print(f"[TELEOP]   Frames: {len(recorder.state_records)}")
    print(f"\nConvert to LeRobot format:")
    print(f"  uv run python scripts/ellobot/convert_isaac_sim_to_lerobot.py \\")
    print(f"    --robot-type {robot_type} \\")
    print(f"    --sim-output-root {output_root} \\")
    print(f"    --output-root data/{robot_type.lower()}_real")


def main() -> None:
    cfg = tyro.cli(TeleopConfig)
    record_episode(cfg)


if __name__ == "__main__":
    main()
