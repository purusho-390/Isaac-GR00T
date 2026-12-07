#!/usr/bin/env bash
# Fine-tune GR00T N1.6 for ELLOBOT-COUNTER (aerial cycle-counting drone)
set -x -euo pipefail

DATASET_PATH="${DATASET_PATH:-data/ellobot_counter_sim}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-nvidia/GR00T-N1.6-3B}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/ellobot_counter_finetune}"
NUM_GPUS="${NUM_GPUS:-1}"
MAX_STEPS="${MAX_STEPS:-40000}"
SAVE_STEPS="${SAVE_STEPS:-5000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
USE_WANDB="${USE_WANDB:-0}"

WANDB_FLAG=()
if [ "$USE_WANDB" = "1" ]; then WANDB_FLAG+=(--use_wandb); fi

CUDA_VISIBLE_DEVICES=0 uv run python \
    gr00t/experiment/launch_finetune.py \
    --base_model_path "$BASE_MODEL_PATH" \
    --dataset_path "$DATASET_PATH" \
    --modality_config_path examples/ELLOBOT-COUNTER/counter_config.py \
    --embodiment_tag ELLOBOT_COUNTER \
    --num_gpus "$NUM_GPUS" \
    --output_dir "$OUTPUT_DIR" \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit 5 \
    --max_steps "$MAX_STEPS" \
    --warmup_ratio 0.05 \
    --weight_decay 1e-5 \
    --learning_rate "$LEARNING_RATE" \
    --global_batch_size "$GLOBAL_BATCH_SIZE" \
    "${WANDB_FLAG[@]}"
