#!/usr/bin/env bash
# Fine-tune GR00T N1.6 for ELLOBOT-PICKER (6-DOF manipulation arm)
# Requires: Jetson AGX Orin or multi-GPU workstation (4× A100 recommended)
#
# Phase 1 (sim):  10,000 episodes in Isaac Sim (100K steps)
# Phase 2 (real): 1,000 teleoperated episodes (20K steps)
set -x -euo pipefail

DATASET_PATH="${DATASET_PATH:-data/ellobot_picker_sim}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-nvidia/GR00T-N1.6-3B}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/ellobot_picker_finetune}"
NUM_GPUS="${NUM_GPUS:-4}"
MAX_STEPS="${MAX_STEPS:-100000}"
SAVE_STEPS="${SAVE_STEPS:-5000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
USE_WANDB="${USE_WANDB:-1}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
SHARD_SIZE="${SHARD_SIZE:-1024}"
NUM_SHARDS_PER_EPOCH="${NUM_SHARDS_PER_EPOCH:-100000}"
EPISODE_SAMPLING_RATE="${EPISODE_SAMPLING_RATE:-0.1}"

WANDB_FLAG=()
if [ "$USE_WANDB" = "1" ]; then WANDB_FLAG+=(--use_wandb); fi

# Multi-GPU launch via torchrun
torchrun --nproc_per_node="$NUM_GPUS" --master_port=29500 \
    gr00t/experiment/launch_finetune.py \
    --base_model_path "$BASE_MODEL_PATH" \
    --dataset_path "$DATASET_PATH" \
    --modality_config_path examples/ELLOBOT-PICKER/picker_config.py \
    --embodiment_tag ELLOBOT_PICKER \
    --num_gpus "$NUM_GPUS" \
    --output_dir "$OUTPUT_DIR" \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit 5 \
    --max_steps "$MAX_STEPS" \
    --warmup_ratio 0.05 \
    --weight_decay 1e-5 \
    --learning_rate "$LEARNING_RATE" \
    --global_batch_size "$GLOBAL_BATCH_SIZE" \
    --color_jitter_params brightness 0.2 contrast 0.3 saturation 0.3 hue 0.05 \
    --dataloader_num_workers "$DATALOADER_NUM_WORKERS" \
    --shard_size "$SHARD_SIZE" \
    --num_shards_per_epoch "$NUM_SHARDS_PER_EPOCH" \
    --episode_sampling_rate "$EPISODE_SAMPLING_RATE" \
    "${WANDB_FLAG[@]}"
