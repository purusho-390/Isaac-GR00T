"""
Convert ELLOBOT Isaac Sim episode output → LeRobot v2 format.

Isaac Sim exports episodes as:
  <sim_output_root>/
    episode_000000/
      sensors/
        stereo_left/   frame_000000.png  frame_000001.png ...
        stereo_right/  ...
        thermal/       ...
      state.jsonl      {"timestamp": 0, "pose_x": 0.0, "pose_y": 0.0, ...}
      action.jsonl     {"timestamp": 0, "vx": 0.1, "vy": 0.0, ...}
      task.txt         "patrol zone A and report anomalies"
    episode_000001/
      ...

This script converts to LeRobot v2.1 format:
  <output_root>/
    data/
      chunk-000/
        episode_000000.parquet
        ...
    videos/
      chunk-000/
        <camera_key>/
          episode_000000.mp4
          ...
    meta/
      info.json
      episodes.jsonl
      stats.json
      tasks.jsonl

Usage:
    uv run python scripts/ellobot/convert_isaac_sim_to_lerobot.py \\
        --robot-type ELLOBOT_SCOUT \\
        --sim-output-root /path/to/isaac_sim_output \\
        --output-root data/ellobot_scout_sim \\
        --fps 30

Supported robot types: ELLOBOT_SCOUT ELLOBOT_CARRIER ELLOBOT_PICKER
                       ELLOBOT_COUNTER ELLOBOT_SORTER ELLOBOT_GUARD
"""

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tyro
from PIL import Image
from tqdm import tqdm


# ── Robot schema definitions ──────────────────────────────────────────────
ROBOT_SCHEMAS: dict[str, dict] = {
    "ELLOBOT_SCOUT": {
        "cameras":    ["stereo_left", "stereo_right", "thermal"],
        "state_keys": ["pose_x", "pose_y", "pose_z", "roll", "pitch", "yaw"],
        "action_keys": ["vx", "vy", "vz", "yaw_rate"],
        "fps": 10,
        "image_keys": {
            "stereo_left":  "observation.images.stereo_left",
            "stereo_right": "observation.images.stereo_right",
            "thermal":      "observation.images.thermal",
        },
    },
    "ELLOBOT_CARRIER": {
        "cameras":    ["depth_front", "depth_rear"],
        "state_keys": ["pose_x", "pose_y", "yaw", "load_weight_kg",
                       "lift_height_m", "dock_proximity", "belt_engaged", "battery_soc"],
        "action_keys": ["vx", "vy", "yaw_rate", "lift_delta"],
        "fps": 10,
        "image_keys": {
            "depth_front": "observation.images.depth_front",
            "depth_rear":  "observation.images.depth_rear",
        },
    },
    "ELLOBOT_PICKER": {
        "cameras":    ["wrist_rgb", "wrist_depth", "base_camera", "overhead_camera"],
        "state_keys": [
            "joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6",
            "gripper_aperture", "vacuum_pressure",
            "ft_fx", "ft_fy", "ft_fz", "ft_tx", "ft_ty", "ft_tz",
            "eef_x", "eef_y", "eef_z", "eef_qx", "eef_qy", "eef_qz", "eef_qw",
        ],
        "action_keys": ["arm_joints", "gripper", "vacuum"],  # arm_joints is 7-dim
        "fps": 30,
        "image_keys": {
            "wrist_rgb":       "observation.images.wrist_rgb",
            "wrist_depth":     "observation.images.wrist_depth",
            "base_camera":     "observation.images.base_camera",
            "overhead_camera": "observation.images.overhead_camera",
        },
    },
    "ELLOBOT_COUNTER": {
        "cameras":    ["downward_camera", "forward_camera"],
        "state_keys": ["pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z",
                       "roll", "pitch", "yaw", "altitude_m", "battery_v", "scan_progress_pct"],
        "action_keys": ["thrust_fl", "thrust_fr", "thrust_rl", "thrust_rr",
                        "yaw_rate", "altitude_delta"],
        "fps": 20,
        "image_keys": {
            "downward_camera": "observation.images.downward",
            "forward_camera":  "observation.images.forward",
        },
    },
    "ELLOBOT_SORTER": {
        "cameras":    ["overhead_camera_a", "overhead_camera_b"],
        "state_keys": ["belt_speed_ms", "item_pos_x", "item_pos_y",
                       "item_pos_z", "item_class_id", "item_weight_g"],
        "action_keys": ["delta_x", "delta_y", "delta_z"],
        "fps": 60,
        "image_keys": {
            "overhead_camera_a": "observation.images.overhead_a",
            "overhead_camera_b": "observation.images.overhead_b",
        },
    },
    "ELLOBOT_GUARD": {
        "cameras":    ["thermal_ptz", "rgb_ptz"],
        "state_keys": ["pose_x", "pose_y", "yaw", "gas_co_ppm", "gas_co2_ppm",
                       "gas_voc_ppb", "smoke_level", "temperature_c", "humidity_pct"],
        "action_keys": ["vx", "vy", "yaw_rate", "ptz_pan_delta", "ptz_tilt_delta"],
        "fps": 10,
        "image_keys": {
            "thermal_ptz": "observation.images.thermal_ptz",
            "rgb_ptz":     "observation.images.rgb_ptz",
        },
    },
}

# PICKER arm_joints expands to 7 dims
MULTI_DIM_KEYS = {"arm_joints": 7}


@dataclass
class ConvertConfig:
    robot_type: str
    """One of ELLOBOT_SCOUT/CARRIER/PICKER/COUNTER/SORTER/GUARD"""
    sim_output_root: str
    """Path to Isaac Sim episode output directory"""
    output_root: str
    """Destination LeRobot v2 dataset path"""
    fps: int = 0
    """Override FPS (0 = use robot schema default)"""
    chunk_size: int = 1000
    """Episodes per data chunk"""
    video_codec: str = "libx264"
    """FFmpeg video codec"""
    video_crf: int = 18
    """FFmpeg constant rate factor (quality, lower=better)"""
    max_episodes: int = -1
    """Cap episode count (-1 = all)"""
    num_workers: int = 4
    """Parallel workers for image→video encoding"""


def _load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _flatten_action(record: dict, action_keys: list[str]) -> list[float]:
    """Expand multi-dim action keys (e.g. arm_joints → 7 floats)."""
    values = []
    for k in action_keys:
        v = record[k]
        if isinstance(v, list):
            values.extend(v)
        else:
            values.append(float(v))
    return values


def _action_dim(action_keys: list[str]) -> int:
    total = 0
    for k in action_keys:
        total += MULTI_DIM_KEYS.get(k, 1)
    return total


def images_to_video(
    frames_dir: Path, output_path: Path, fps: int, codec: str, crf: int
) -> None:
    """Convert directory of PNG frames to MP4 using FFmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame_pattern = str(frames_dir / "frame_%06d.png")
    cmd = [
        "ffmpeg", "-y",
        "-r", str(fps),
        "-i", frame_pattern,
        "-c:v", codec,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {result.stderr}")


def convert_episode(
    ep_dir: Path,
    ep_idx: int,
    schema: dict,
    fps: int,
    chunk_dir: Path,
    videos_dir: Path,
    codec: str,
    crf: int,
) -> dict[str, Any]:
    """Convert single episode directory → parquet + MP4 files. Returns episode metadata."""
    # ── Load sensor data ─────────────────────────────────────────────────
    state_records  = _load_jsonl(ep_dir / "state.jsonl")
    action_records = _load_jsonl(ep_dir / "action.jsonl")
    task_text      = (ep_dir / "task.txt").read_text().strip()

    n_frames = min(len(state_records), len(action_records))

    # ── Build flat state array ────────────────────────────────────────────
    state_arr = np.array(
        [[float(r.get(k, 0.0)) for k in schema["state_keys"]] for r in state_records[:n_frames]],
        dtype=np.float32,
    )  # (T, state_dim)

    # ── Build flat action array ───────────────────────────────────────────
    action_arr = np.array(
        [_flatten_action(r, schema["action_keys"]) for r in action_records[:n_frames]],
        dtype=np.float32,
    )  # (T, action_dim)

    # ── Build parquet rows ────────────────────────────────────────────────
    rows = []
    for t in range(n_frames):
        row = {
            "episode_index":     ep_idx,
            "frame_index":       t,
            "timestamp":         t / fps,
            "task_index":        0,    # mapped via tasks.jsonl
            "observation.state": state_arr[t].tolist(),
            "action":            action_arr[t].tolist(),
            "next.done":         t == (n_frames - 1),
        }
        rows.append(row)

    # Write parquet
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ep_name  = f"episode_{ep_idx:06d}"
    parquet_path = chunk_dir / f"{ep_name}.parquet"
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)

    # ── Encode camera videos ──────────────────────────────────────────────
    for cam_key, lerobot_key in schema["image_keys"].items():
        frames_dir = ep_dir / "sensors" / cam_key
        if not frames_dir.exists():
            continue
        video_path = videos_dir / lerobot_key / f"{ep_name}.mp4"
        images_to_video(frames_dir, video_path, fps, codec, crf)

    return {
        "episode_index":  ep_idx,
        "tasks":          [task_text],
        "length":         n_frames,
        "task_text":      task_text,
    }


def build_info_json(schema: dict, fps: int, n_episodes: int, total_frames: int) -> dict:
    """Build LeRobot v2 meta/info.json."""
    state_dim  = len(schema["state_keys"])
    action_dim = _action_dim(schema["action_keys"])

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": [state_dim],
            "names": schema["state_keys"],
        },
        "action": {
            "dtype": "float32",
            "shape": [action_dim],
        },
        "episode_index": {"dtype": "int64",   "shape": [1]},
        "frame_index":   {"dtype": "int64",   "shape": [1]},
        "timestamp":     {"dtype": "float32", "shape": [1]},
        "next.done":     {"dtype": "bool",    "shape": [1]},
        "task_index":    {"dtype": "int64",   "shape": [1]},
    }
    for cam_key, lerobot_key in schema["image_keys"].items():
        features[lerobot_key] = {
            "dtype": "video",
            "shape": [3, 720, 1280],   # default; override if different
            "video_info": {
                "video.fps":   float(fps),
                "video.codec": "av1",
                "has_audio":   False,
            },
        }

    return {
        "codebase_version": "v2.1",
        "robot_type":       "ellobot",
        "total_episodes":   n_episodes,
        "total_frames":     total_frames,
        "fps":              fps,
        "splits":           {"train": f"0:{n_episodes}"},
        "features":         features,
        "data_path":        "data/chunk-{episode_chunk:03d}/{episode_id:06d}.parquet",
        "video_path":       "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_id:06d}.mp4",
    }


def compute_dataset_stats(output_root: Path, schema: dict) -> dict:
    """Compute mean/std/min/max for state and action across all parquet files."""
    all_states  = []
    all_actions = []

    for parquet_path in sorted((output_root / "data").rglob("*.parquet")):
        df = pd.read_parquet(parquet_path)
        all_states.append(np.vstack(df["observation.state"].tolist()))
        all_actions.append(np.vstack(df["action"].tolist()))

    states  = np.vstack(all_states)
    actions = np.vstack(all_actions)

    def stat_dict(arr: np.ndarray) -> dict:
        return {
            "mean": arr.mean(axis=0).tolist(),
            "std":  arr.std(axis=0).tolist(),
            "min":  arr.min(axis=0).tolist(),
            "max":  arr.max(axis=0).tolist(),
            "q01":  np.percentile(arr, 1, axis=0).tolist(),
            "q99":  np.percentile(arr, 99, axis=0).tolist(),
        }

    return {
        "observation.state": stat_dict(states),
        "action":            stat_dict(actions),
    }


def main(cfg: ConvertConfig) -> None:
    robot_type = cfg.robot_type.upper()
    if robot_type not in ROBOT_SCHEMAS:
        raise ValueError(f"Unknown robot type '{robot_type}'. "
                         f"Choose from: {list(ROBOT_SCHEMAS)}")

    schema = ROBOT_SCHEMAS[robot_type]
    fps    = cfg.fps if cfg.fps > 0 else schema["fps"]

    sim_root    = Path(cfg.sim_output_root)
    output_root = Path(cfg.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # Discover episode directories
    ep_dirs = sorted([d for d in sim_root.iterdir() if d.is_dir() and d.name.startswith("episode_")])
    if cfg.max_episodes > 0:
        ep_dirs = ep_dirs[:cfg.max_episodes]

    print(f"[ELLOBOT Converter] Robot: {robot_type}")
    print(f"[ELLOBOT Converter] Episodes found: {len(ep_dirs)}")
    print(f"[ELLOBOT Converter] Output: {output_root}\n")

    episode_meta = []
    total_frames = 0
    tasks_set: set[str] = set()

    for ep_idx, ep_dir in enumerate(tqdm(ep_dirs, desc="Converting episodes")):
        chunk_idx = ep_idx // cfg.chunk_size
        chunk_dir = output_root / "data" / f"chunk-{chunk_idx:03d}"
        videos_dir = output_root / "videos" / f"chunk-{chunk_idx:03d}"

        try:
            meta = convert_episode(
                ep_dir, ep_idx, schema, fps, chunk_dir, videos_dir,
                cfg.video_codec, cfg.video_crf,
            )
            episode_meta.append(meta)
            total_frames += meta["length"]
            tasks_set.add(meta["task_text"])
        except Exception as e:
            print(f"  [WARN] Episode {ep_idx} failed: {e}")
            continue

    # ── Write meta files ──────────────────────────────────────────────────
    meta_dir = output_root / "meta"
    meta_dir.mkdir(exist_ok=True)

    # tasks.jsonl
    tasks_list = sorted(tasks_set)
    task_to_idx = {t: i for i, t in enumerate(tasks_list)}
    with open(meta_dir / "tasks.jsonl", "w") as f:
        for idx, task in enumerate(tasks_list):
            f.write(json.dumps({"task_index": idx, "task": task}) + "\n")

    # episodes.jsonl
    with open(meta_dir / "episodes.jsonl", "w") as f:
        for m in episode_meta:
            record = {
                "episode_index": m["episode_index"],
                "tasks":         [m["task_text"]],
                "length":        m["length"],
            }
            f.write(json.dumps(record) + "\n")

    # Update task_index in parquet files now that we have the mapping
    for ep_idx, meta in enumerate(tqdm(episode_meta, desc="Patching task_index")):
        chunk_idx    = ep_idx // cfg.chunk_size
        parquet_path = (output_root / "data" / f"chunk-{chunk_idx:03d}"
                        / f"episode_{ep_idx:06d}.parquet")
        if parquet_path.exists():
            df = pd.read_parquet(parquet_path)
            df["task_index"] = task_to_idx.get(meta["task_text"], 0)
            df.to_parquet(parquet_path, index=False)

    # info.json
    info = build_info_json(schema, fps, len(episode_meta), total_frames)
    with open(meta_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    # stats.json
    print("\n[ELLOBOT Converter] Computing dataset statistics...")
    stats = compute_dataset_stats(output_root, schema)
    with open(meta_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n[ELLOBOT Converter] ✓ Conversion complete!")
    print(f"  Episodes:     {len(episode_meta)}")
    print(f"  Total frames: {total_frames}")
    print(f"  Tasks:        {len(tasks_list)}")
    print(f"  Output:       {output_root}")
    print(f"\nNext step — fine-tune:")
    print(f"  DATASET_PATH={output_root} bash examples/ELLOBOT-{robot_type.split('_')[1]}/finetune_*.sh")


if __name__ == "__main__":
    main(tyro.cli(ConvertConfig))
