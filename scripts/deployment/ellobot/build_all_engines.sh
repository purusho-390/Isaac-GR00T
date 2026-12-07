#!/usr/bin/env bash
# Build TensorRT engines for all 6 ELLOBOT robots.
#
# Precision:
#   SCOUT, CARRIER, COUNTER, SORTER, GUARD → INT8 on Jetson Orin Nano
#   PICKER                                 → FP16 on Jetson AGX Orin
#
# Usage (run on target Jetson device):
#   CHECKPOINT_ROOT=/path/to/checkpoints bash build_all_engines.sh
#
# Prerequisites:
#   - TensorRT >= 10.14.1
#   - ONNX exports already generated (run export_onnx_n1d6.py first)

set -euo pipefail

CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/opt/ellobot/checkpoints}"
ENGINE_ROOT="${ENGINE_ROOT:-/opt/ellobot/engines}"
ONNX_ROOT="${ONNX_ROOT:-/opt/ellobot/onnx}"
CALIB_ROOT="${CALIB_ROOT:-/opt/ellobot/calibration}"

mkdir -p "$ENGINE_ROOT"

# ── Step 1: Export ONNX models ──────────────────────────────────────────────
echo "[ELLOBOT] Exporting ONNX models..."
for ROBOT in scout carrier counter sorter guard; do
    UPPER=$(echo "$ROBOT" | tr '[:lower:]' '[:upper:]')
    echo "  → ELLOBOT_${UPPER}"
    uv run python scripts/deployment/export_onnx_n1d6.py \
        --model-path "${CHECKPOINT_ROOT}/ellobot_${ROBOT}_final" \
        --output-path "${ONNX_ROOT}/ellobot_${ROBOT}.onnx"
done

# PICKER separate (AGX Orin, FP16)
echo "  → ELLOBOT_PICKER (FP16)"
uv run python scripts/deployment/export_onnx_n1d6.py \
    --model-path "${CHECKPOINT_ROOT}/ellobot_picker_final" \
    --output-path "${ONNX_ROOT}/ellobot_picker.onnx"

# ── Step 2: Build INT8 engines (Orin Nano robots) ───────────────────────────
echo "[ELLOBOT] Building INT8 TensorRT engines (Orin Nano)..."
for ROBOT in scout carrier counter sorter guard; do
    UPPER=$(echo "$ROBOT" | tr '[:lower:]' '[:upper:]')
    echo "  → ELLOBOT_${UPPER} (INT8)"
    uv run python scripts/deployment/build_tensorrt_engine.py \
        --onnx-path "${ONNX_ROOT}/ellobot_${ROBOT}.onnx" \
        --precision int8 \
        --calibration-data "${CALIB_ROOT}/ellobot_${ROBOT}" \
        --output-path "${ENGINE_ROOT}/orin_nano/ellobot_${ROBOT}.engine" \
        --workspace-gb 4
    echo "  ✓ ${ENGINE_ROOT}/orin_nano/ellobot_${ROBOT}.engine"
done

# ── Step 3: Build FP16 engine (AGX Orin — PICKER) ───────────────────────────
echo "[ELLOBOT] Building FP16 TensorRT engine (AGX Orin — PICKER)..."
mkdir -p "${ENGINE_ROOT}/agx_orin"
uv run python scripts/deployment/build_tensorrt_engine.py \
    --onnx-path "${ONNX_ROOT}/ellobot_picker.onnx" \
    --precision fp16 \
    --output-path "${ENGINE_ROOT}/agx_orin/ellobot_picker.engine" \
    --workspace-gb 8
echo "  ✓ ${ENGINE_ROOT}/agx_orin/ellobot_picker.engine"

# ── Step 4: Benchmark all engines ───────────────────────────────────────────
echo "[ELLOBOT] Running latency benchmarks..."
uv run python scripts/deployment/ellobot/benchmark_ellobot.py \
    --engine-root "$ENGINE_ROOT"

echo ""
echo "[ELLOBOT] ✓ All TensorRT engines built successfully."
echo "  Orin Nano: ${ENGINE_ROOT}/orin_nano/"
echo "  AGX Orin:  ${ENGINE_ROOT}/agx_orin/"
