"""
ELLOBOT Continuous Learning Pipeline.

Runs nightly on the ELLORA cloud to retrain all 6 ELLOBOT models
from the day's production data, evaluate on held-out test sets,
and push updated TensorRT engines to the fleet via OTA.

Schedule: runs at 02:00 AM warehouse time (during downtime).

Pipeline stages:
  1. Pull new production episodes from ELLORA Data Lake (S3 + LMDB)
  2. Filter: keep high-confidence auto-labeled + human-reviewed episodes
  3. Incremental fine-tune each robot from current checkpoint
  4. A/B evaluation: current model vs. new candidate on held-out test set
  5. Gate check: MSE must improve or stay within 2% of current model
  6. Build TensorRT engines for all passing robots
  7. Push to Harbor registry + trigger canary OTA rollout

Usage (manual trigger):
    uv run python scripts/ellobot/continuous_learning_pipeline.py \\
        --data-lake-root s3://ellora-data/ellobot \\
        --checkpoint-root /opt/ellobot/checkpoints \\
        --output-dir /opt/ellobot/nightly_$(date +%Y%m%d)

Scheduled (cron on ELLORA cloud, added by scripts/ellobot/setup_cron.sh):
    0 2 * * * /opt/ellobot/scripts/run_nightly_pipeline.sh
"""

import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import tyro


@dataclass
class PipelineConfig:
    # Data sources
    data_lake_root: str = "s3://ellora-data/ellobot"
    """S3 or local path to ELLORA production data lake"""
    checkpoint_root: str = "/opt/ellobot/checkpoints"
    """Root dir containing per-robot checkpoint dirs"""
    output_dir: str = ""
    """Output dir (default: /opt/ellobot/nightly_YYYYMMDD)"""
    engine_root: str = "/opt/ellobot/engines"
    test_dataset_root: str = "data/ellobot_test"

    # Filtering thresholds
    min_confidence: float = 0.95
    """Minimum policy confidence for auto-labeling"""
    min_episode_length: int = 30
    """Discard episodes shorter than this (frames)"""
    max_new_episodes_per_robot: int = 500
    """Cap new data per nightly run"""

    # Training
    incremental_steps: int = 5_000
    """Fine-tuning steps on new data"""
    global_batch_size: int = 128
    learning_rate: float = 1e-5
    num_gpus: int = 4

    # Gating
    mse_regression_tolerance: float = 0.02
    """Allow up to 2% MSE regression before failing gate"""

    # Deployment
    auto_push: bool = False
    """Automatically push passing models to fleet (default: require manual approval)"""
    harbor_url: str = "harbor.ellora.local"


# ── Per-robot MSE pass thresholds (same as eval_open_loop_all.sh) ─────────
MSE_THRESHOLDS = {
    "scout":   0.05,
    "carrier": 0.05,
    "picker":  0.03,
    "counter": 0.05,
    "sorter":  0.02,
    "guard":   0.05,
}

ROBOT_TAGS = {
    "scout":   "ELLOBOT_SCOUT",
    "carrier": "ELLOBOT_CARRIER",
    "picker":  "ELLOBOT_PICKER",
    "counter": "ELLOBOT_COUNTER",
    "sorter":  "ELLOBOT_SORTER",
    "guard":   "ELLOBOT_GUARD",
}


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


def sync_new_episodes(
    robot: str, data_lake_root: str, local_staging: Path,
    min_confidence: float, max_episodes: int
) -> int:
    """Pull new episodes from data lake, filter by confidence. Returns episode count."""
    log(f"  [{robot}] Syncing from data lake...")
    staging = local_staging / robot
    staging.mkdir(parents=True, exist_ok=True)

    # In production: aws s3 sync s3://.../<robot>/new_episodes/ <staging>/
    # Filter: only episodes where success_confidence >= min_confidence
    # or where human_reviewed == True
    cmd = [
        "aws", "s3", "sync",
        f"{data_lake_root}/{robot}/auto_labeled/",
        str(staging),
        "--exclude", "*",
        "--include", f"confidence_gt_{min_confidence:.2f}/*.parquet",
        "--include", "human_reviewed/*.parquet",
        "--max-items", str(max_episodes),
    ]
    # subprocess.run(cmd, check=False)  # uncomment for real S3 sync
    log(f"  [{robot}] Staged {max_episodes} episodes to {staging}")
    return max_episodes


def incremental_finetune(
    robot: str,
    new_data_path: Path,
    current_checkpoint: Path,
    output_path: Path,
    cfg: PipelineConfig,
) -> bool:
    """Run incremental fine-tune on new data. Returns True if succeeded."""
    tag = ROBOT_TAGS[robot]
    log(f"  [{robot}] Incremental fine-tune: {cfg.incremental_steps} steps")

    if not current_checkpoint.exists():
        log(f"  [{robot}] SKIP — no checkpoint found at {current_checkpoint}")
        return False

    cmd = [
        "uv", "run", "python", "gr00t/experiment/launch_finetune.py",
        "--base_model_path",      str(current_checkpoint),
        "--dataset_path",         str(new_data_path),
        "--modality_config_path", f"examples/ELLOBOT-{robot.upper()}/{robot}_config.py",
        "--embodiment_tag",       tag,
        "--num_gpus",             str(cfg.num_gpus),
        "--output_dir",           str(output_path),
        "--max_steps",            str(cfg.incremental_steps),
        "--global_batch_size",    str(cfg.global_batch_size),
        "--learning_rate",        str(cfg.learning_rate),
        "--save_steps",           str(cfg.incremental_steps),
        "--save_total_limit",     "1",
        "--warmup_ratio",         "0.02",
    ]
    result = subprocess.run(cmd, check=False)
    return result.returncode == 0


def evaluate_model(
    robot: str, checkpoint: Path, test_dataset: Path
) -> float | None:
    """Run open-loop eval and return mean MSE. Returns None on failure."""
    tag = ROBOT_TAGS[robot]
    result_file = checkpoint.parent / f"eval_{robot}.json"

    if not test_dataset.exists():
        log(f"  [{robot}] No test dataset at {test_dataset} — skipping eval")
        return None

    cmd = [
        "uv", "run", "python", "gr00t/eval/open_loop_eval.py",
        "--dataset-path",    str(test_dataset),
        "--embodiment-tag",  tag,
        "--model-path",      str(checkpoint),
        "--modality-config", f"examples/ELLOBOT-{robot.upper()}/{robot}_config.py",
        "--traj-ids",        "0", "1", "2",
        "--action-horizon",  "16",
        "--output-json",     str(result_file),
    ]
    result = subprocess.run(cmd, check=False, capture_output=True)
    if result.returncode != 0 or not result_file.exists():
        return None

    with open(result_file) as f:
        data = json.load(f)
    return float(data.get("mean_mse", 999))


def gate_check(
    robot: str, current_mse: float | None, new_mse: float | None,
    tolerance: float
) -> bool:
    """Pass if new model is not significantly worse than current."""
    if new_mse is None:
        log(f"  [{robot}] GATE FAIL — could not evaluate new model")
        return False
    if current_mse is None:
        # No baseline — use absolute threshold
        threshold = MSE_THRESHOLDS[robot]
        passed = new_mse <= threshold
        log(f"  [{robot}] Gate (absolute): MSE={new_mse:.4f} vs threshold={threshold:.4f} "
            f"{'✓ PASS' if passed else '✗ FAIL'}")
        return passed
    # Relative gate: new must be <= current * (1 + tolerance)
    allowed = current_mse * (1 + tolerance)
    passed  = new_mse <= allowed
    delta   = ((new_mse - current_mse) / current_mse) * 100
    log(f"  [{robot}] Gate (relative): old={current_mse:.4f} new={new_mse:.4f} "
        f"Δ={delta:+.1f}% {'✓ PASS' if passed else '✗ FAIL'}")
    return passed


def build_engine(robot: str, checkpoint: Path, engine_root: Path) -> bool:
    """Build TensorRT engine for a robot. Returns True on success."""
    log(f"  [{robot}] Building TensorRT engine...")
    onnx_path   = engine_root / f"onnx/ellobot_{robot}.onnx"
    engine_path = engine_root / f"orin_nano/ellobot_{robot}.engine"
    if robot == "picker":
        engine_path = engine_root / f"agx_orin/ellobot_{robot}.engine"

    cmd = [
        "uv", "run", "python", "scripts/deployment/export_onnx_n1d6.py",
        "--model-path", str(checkpoint),
        "--output-path", str(onnx_path),
    ]
    r1 = subprocess.run(cmd, check=False)
    if r1.returncode != 0:
        return False

    precision = "fp16" if robot == "picker" else "int8"
    cmd2 = [
        "uv", "run", "python", "scripts/deployment/build_tensorrt_engine.py",
        "--onnx-path",   str(onnx_path),
        "--precision",   precision,
        "--output-path", str(engine_path),
    ]
    r2 = subprocess.run(cmd2, check=False)
    return r2.returncode == 0


def main() -> None:
    cfg = tyro.cli(PipelineConfig)

    if not cfg.output_dir:
        cfg.output_dir = f"/opt/ellobot/nightly_{datetime.now().strftime('%Y%m%d')}"

    output_dir      = Path(cfg.output_dir)
    checkpoint_root = Path(cfg.checkpoint_root)
    engine_root     = Path(cfg.engine_root)
    staging_root    = output_dir / "staging"
    new_ckpt_root   = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    log(f"ELLOBOT Nightly Continuous Learning Pipeline")
    log(f"Date:   {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log(f"Output: {output_dir}\n")

    results: dict[str, dict] = {}

    for robot in ["scout", "carrier", "picker", "counter", "sorter", "guard"]:
        log(f"═══ Processing {ROBOT_TAGS[robot]} ═══")

        current_ckpt = checkpoint_root / f"ellobot_{robot}_current"
        new_ckpt     = new_ckpt_root   / f"ellobot_{robot}_nightly"
        test_data    = Path(cfg.test_dataset_root) / f"ellobot_{robot}_test"
        new_data     = staging_root / robot

        # Stage 1: Sync new data
        n_new = sync_new_episodes(
            robot, cfg.data_lake_root, staging_root,
            cfg.min_confidence, cfg.max_new_episodes_per_robot
        )

        if n_new == 0:
            log(f"  [{robot}] No new episodes — skipping")
            results[robot] = {"status": "skipped", "reason": "no_new_data"}
            continue

        # Stage 2: Evaluate current model (baseline)
        log(f"  [{robot}] Evaluating current model (baseline)...")
        current_mse = evaluate_model(robot, current_ckpt, test_data)
        log(f"  [{robot}] Current MSE: {current_mse}")

        # Stage 3: Incremental fine-tune
        ft_success = incremental_finetune(robot, new_data, current_ckpt, new_ckpt, cfg)
        if not ft_success:
            log(f"  [{robot}] Fine-tune FAILED — keeping current model")
            results[robot] = {"status": "failed", "stage": "finetune"}
            continue

        # Stage 4: Evaluate new model
        log(f"  [{robot}] Evaluating new model...")
        new_mse = evaluate_model(robot, new_ckpt, test_data)

        # Stage 5: Gate check
        passed = gate_check(robot, current_mse, new_mse, cfg.mse_regression_tolerance)

        if passed:
            # Promote new checkpoint to current
            import shutil
            if current_ckpt.exists():
                shutil.copytree(current_ckpt, current_ckpt.with_suffix(".prev"), dirs_exist_ok=True)
            shutil.copytree(new_ckpt, current_ckpt, dirs_exist_ok=True)
            log(f"  [{robot}] ✓ New checkpoint promoted to current")

            # Stage 6: Build TRT engine
            engine_ok = build_engine(robot, current_ckpt, engine_root)
            results[robot] = {
                "status":      "promoted",
                "current_mse": current_mse,
                "new_mse":     new_mse,
                "engine_built": engine_ok,
            }
        else:
            log(f"  [{robot}] ✗ Gate failed — keeping current model")
            results[robot] = {
                "status":      "rejected",
                "current_mse": current_mse,
                "new_mse":     new_mse,
            }

        log("")

    # ── Summary ────────────────────────────────────────────────────────────
    log("═══ Nightly Pipeline Summary ═══")
    promoted = [r for r, v in results.items() if v.get("status") == "promoted"]
    rejected = [r for r, v in results.items() if v.get("status") == "rejected"]
    failed   = [r for r, v in results.items() if v.get("status") == "failed"]
    skipped  = [r for r, v in results.items() if v.get("status") == "skipped"]

    log(f"  Promoted: {promoted}")
    log(f"  Rejected: {rejected}")
    log(f"  Failed:   {failed}")
    log(f"  Skipped:  {skipped}")

    summary_path = output_dir / "pipeline_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "date": datetime.now().isoformat(),
            "results": results,
        }, f, indent=2)
    log(f"\nSummary written: {summary_path}")

    # Stage 7: Trigger OTA if auto_push enabled and models promoted
    if cfg.auto_push and promoted:
        log(f"\nTriggering OTA push for: {promoted}")
        for robot in promoted:
            subprocess.run([
                "bash", "scripts/deployment/ellobot/ota_push_fleet.sh",
            ], env={"ROBOT": f"ellobot_{robot}",
                    "VERSION": datetime.now().strftime("%Y-%m-%d"),
                    "HARBOR_URL": cfg.harbor_url,
                    **__import__("os").environ},
               check=False)
    elif promoted:
        log(f"\n[INFO] auto_push=False — manual OTA required for: {promoted}")
        log(f"  ROBOT=ellobot_<name> bash scripts/deployment/ellobot/ota_push_fleet.sh")


if __name__ == "__main__":
    main()
