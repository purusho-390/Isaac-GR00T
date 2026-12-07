"""
ELLOBOT Multi-Embodiment Joint Training Launcher.

Trains GR00T N1.6 on all 6 ELLOBOT embodiments simultaneously using a
weighted mixture dataset. The shared Eagle backbone learns warehouse-domain
vision-language representations while each embodiment-specific DiT action
head specialises for its unique action space.

Training strategy:
  Phase 1 — Sim pre-training (all 6 robots on Isaac Sim data, LoRA)
  Phase 2 — Joint fine-tuning (mix sim + real data, full diffusion head)
  Phase 3 — Per-robot specialisation (individual fine-tunes from Phase 2)

Dataset weight rationale:
  PICKER  0.30  — manipulation is hardest; benefits most from shared backbone
  CARRIER 0.20  — high episode count; generalisation improves all nav robots
  SCOUT   0.15  — navigation + mapping
  SORTER  0.15  — speed-critical; sim data quality is high
  GUARD   0.10  — patrol + anomaly (relatively simpler actions)
  COUNTER 0.10  — limited data due to drone flight constraints

Usage:
    # Phase 1: sim pre-training (LoRA, 4 GPUs)
    uv run python gr00t/experiment/launch_ellobot_joint_train.py \\
        --phase 1 \\
        --data-roots.scout  data/ellobot_scout_sim \\
        --data-roots.carrier data/ellobot_carrier_sim \\
        --data-roots.picker  data/ellobot_picker_sim \\
        --data-roots.counter data/ellobot_counter_sim \\
        --data-roots.sorter  data/ellobot_sorter_sim \\
        --data-roots.guard   data/ellobot_guard_sim \\
        --output-dir checkpoints/ellobot_joint_phase1 \\
        --num-gpus 4

    # Phase 2: sim + real fine-tuning
    uv run python gr00t/experiment/launch_ellobot_joint_train.py \\
        --phase 2 \\
        --base-model-path checkpoints/ellobot_joint_phase1 \\
        ...
"""

import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import tyro
import yaml


@dataclass
class DataRoots:
    scout:   str = ""
    carrier: str = ""
    picker:  str = ""
    counter: str = ""
    sorter:  str = ""
    guard:   str = ""


@dataclass
class JointTrainConfig:
    phase: int = 1
    """Training phase: 1=sim LoRA, 2=sim+real full, 3=per-robot specialise"""

    data_roots: DataRoots = field(default_factory=DataRoots)
    """Dataset roots per robot (can omit robots not yet available)"""

    base_model_path: str = "nvidia/GR00T-N1.6-3B"
    """Starting checkpoint (HuggingFace ID or local path)"""

    output_dir: str = "/tmp/ellobot_joint_train"

    num_gpus: int = 4
    max_steps: int = 100_000
    global_batch_size: int = 512
    learning_rate: float = 5e-5
    save_steps: int = 5_000
    use_wandb: bool = False
    wandb_project: str = "ellobot-joint-train"

    # Dataset mixture weights (must sum to 1.0)
    weights: dict[str, float] = field(default_factory=lambda: {
        "scout":   0.15,
        "carrier": 0.20,
        "picker":  0.30,
        "counter": 0.10,
        "sorter":  0.15,
        "guard":   0.10,
    })


# ── Per-phase training parameters ────────────────────────────────────────
PHASE_PARAMS = {
    1: {   # LoRA sim pre-training
        "tune_llm":             False,
        "tune_visual":          False,
        "tune_projector":       True,
        "tune_diffusion_model": True,
        "lora_rank":            16,
        "lora_alpha":           32,
        "lr_multiplier":        1.0,
        "max_steps":            100_000,
        "batch_size":           512,
        "description":          "LoRA sim pre-training",
    },
    2: {   # Full fine-tuning with sim + real data
        "tune_llm":             True,   # unfreeze top 4 VLM layers
        "tune_visual":          False,
        "tune_projector":       True,
        "tune_diffusion_model": True,
        "lora_rank":            None,   # full fine-tune (no LoRA)
        "lr_multiplier":        0.5,    # lower LR for real data
        "max_steps":            50_000,
        "batch_size":           256,
        "description":          "Full fine-tune (sim+real)",
    },
    3: {   # Per-robot specialisation (run separately per embodiment)
        "tune_llm":             True,
        "tune_visual":          False,
        "tune_projector":       True,
        "tune_diffusion_model": True,
        "lora_rank":            None,
        "lr_multiplier":        0.2,
        "max_steps":            20_000,
        "batch_size":           128,
        "description":          "Per-robot specialisation",
    },
}

# Embodiment tag mapping
ROBOT_TAGS = {
    "scout":   "ELLOBOT_SCOUT",
    "carrier": "ELLOBOT_CARRIER",
    "picker":  "ELLOBOT_PICKER",
    "counter": "ELLOBOT_COUNTER",
    "sorter":  "ELLOBOT_SORTER",
    "guard":   "ELLOBOT_GUARD",
}

CONFIG_PATHS = {
    "scout":   "examples/ELLOBOT-SCOUT/scout_config.py",
    "carrier": "examples/ELLOBOT-CARRIER/carrier_config.py",
    "picker":  "examples/ELLOBOT-PICKER/picker_config.py",
    "counter": "examples/ELLOBOT-COUNTER/counter_config.py",
    "sorter":  "examples/ELLOBOT-SORTER/sorter_config.py",
    "guard":   "examples/ELLOBOT-GUARD/guard_config.py",
}


def build_training_config(cfg: JointTrainConfig) -> dict:
    """Build the full training YAML config for launch_train.py."""
    phase_p = PHASE_PARAMS[cfg.phase]
    roots   = vars(cfg.data_roots)

    # Collect active datasets (non-empty roots)
    active = {name: path for name, path in roots.items() if path}
    if not active:
        raise ValueError("No dataset roots provided. Set at least one --data-roots.*")

    # Normalise weights for active robots only
    total_w = sum(cfg.weights[r] for r in active)
    norm_w  = {r: cfg.weights[r] / total_w for r in active}

    datasets = []
    for robot, path in active.items():
        datasets.append({
            "dataset_paths":   [path],
            "embodiment_tag":  ROBOT_TAGS[robot],
            "mix_ratio":       norm_w[robot],
            "modality_config": CONFIG_PATHS[robot],
        })

    lr = cfg.learning_rate * phase_p["lr_multiplier"]
    steps = cfg.max_steps if cfg.max_steps > 0 else phase_p["max_steps"]
    batch = cfg.global_batch_size if cfg.global_batch_size > 0 else phase_p["batch_size"]

    config = {
        "model": {
            "model_path":           cfg.base_model_path,
            "tune_llm":             phase_p["tune_llm"],
            "tune_visual":          phase_p["tune_visual"],
            "tune_projector":       phase_p["tune_projector"],
            "tune_diffusion_model": phase_p["tune_diffusion_model"],
        },
        "data": {
            "datasets": datasets,
            "video_backend":          "torchcodec",
            "image_crop_size":        [244, 244],
            "image_target_size":      [224, 224],
            "shard_size":             1024,
            "episode_sampling_rate":  0.1,
            "num_shards_per_epoch":   100_000,
            "shuffle":                True,
            "seed":                   42,
        },
        "training": {
            "output_dir":          cfg.output_dir,
            "num_train_epochs":    1,
            "max_steps":           steps,
            "global_batch_size":   batch,
            "learning_rate":       lr,
            "lr_scheduler_type":   "cosine",
            "warmup_ratio":        0.05,
            "weight_decay":        1e-5,
            "max_grad_norm":       1.0,
            "mixed_precision":     "bf16",
            "optimizer":           "adamw_torch",
            "save_steps":          cfg.save_steps,
            "save_total_limit":    5,
            "logging_steps":       100,
            "dataloader_num_workers": 8,
            "deepspeed":           "configs/deepspeed/zero2_config.json",
            "use_wandb":           cfg.use_wandb,
            "wandb_project":       cfg.wandb_project,
            "run_name":            f"ellobot_joint_phase{cfg.phase}",
        },
    }

    # Add LoRA config if Phase 1
    if phase_p.get("lora_rank"):
        config["lora"] = {
            "enabled":        True,
            "r":              phase_p["lora_rank"],
            "lora_alpha":     phase_p["lora_alpha"],
            "target_modules": ["q_proj", "v_proj", "action_head"],
        }

    return config


def launch_joint_training(cfg: JointTrainConfig) -> None:
    phase_p = PHASE_PARAMS[cfg.phase]
    print(f"\n{'='*60}")
    print(f"  ELLOBOT Joint Training — Phase {cfg.phase}")
    print(f"  Strategy: {phase_p['description']}")
    print(f"  Base model: {cfg.base_model_path}")
    print(f"  Output:     {cfg.output_dir}")
    print(f"  GPUs:       {cfg.num_gpus}")
    print(f"{'='*60}\n")

    roots = vars(cfg.data_roots)
    active = {r: p for r, p in roots.items() if p}
    print(f"Active datasets ({len(active)}):")
    norm_w = {r: cfg.weights[r] / sum(cfg.weights[v] for v in active)
              for r in active}
    for robot, path in active.items():
        print(f"  {ROBOT_TAGS[robot]:<25} weight={norm_w[robot]:.2f}  path={path}")
    print()

    # Write config to temp YAML
    train_config = build_training_config(cfg)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_ellobot_joint.yaml", delete=False
    ) as f:
        yaml.dump(train_config, f, default_flow_style=False)
        config_path = f.name
    print(f"[config written to {config_path}]\n")

    # Build launch command
    if cfg.num_gpus > 1:
        launch_cmd = [
            "torchrun",
            f"--nproc_per_node={cfg.num_gpus}",
            "--master_port=29500",
        ]
    else:
        launch_cmd = ["python"]

    cmd = launch_cmd + [
        "gr00t/experiment/launch_train.py",
        f"--load-config-path={config_path}",
    ]

    print(f"Launching: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"\n[ERROR] Training failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    print(f"\n✓ Phase {cfg.phase} training complete → {cfg.output_dir}")

    # Print next step instructions
    if cfg.phase == 1:
        print("\nNext: Phase 2 fine-tuning (sim + real data)")
        print(f"  uv run python gr00t/experiment/launch_ellobot_joint_train.py \\")
        print(f"    --phase 2 \\")
        print(f"    --base-model-path {cfg.output_dir} \\")
        print(f"    [add --data-roots.* with real-world episode paths]")
    elif cfg.phase == 2:
        print("\nNext: Build TensorRT engines for deployment")
        print(f"  ENGINE_ROOT=/opt/ellobot/engines \\")
        print(f"  CHECKPOINT_ROOT={cfg.output_dir} \\")
        print(f"  bash scripts/deployment/ellobot/build_all_engines.sh")


def main() -> None:
    cfg = tyro.cli(JointTrainConfig)
    launch_joint_training(cfg)


if __name__ == "__main__":
    main()
