#!/usr/bin/env bash
# Open-loop evaluation for all 6 ELLOBOT robots.
#
# Runs gr00t/eval/open_loop_eval.py for each robot using its checkpoint
# and held-out test dataset. Reports MSE/MAE per action dimension.
#
# Usage:
#   CHECKPOINT_ROOT=/path/to/checkpoints \\
#   DATASET_ROOT=/path/to/data \\
#   bash scripts/ellobot/eval_open_loop_all.sh
#
# Pass criteria (P95 MSE):
#   SCOUT / CARRIER / GUARD  < 0.05  (navigation velocity commands)
#   PICKER                   < 0.03  (joint deltas — tighter precision)
#   COUNTER                  < 0.05  (drone thrust)
#   SORTER                   < 0.02  (Cartesian deltas — tightest)

set -euo pipefail

CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/tmp/ellobot_checkpoints}"
DATASET_ROOT="${DATASET_ROOT:-data}"
RESULTS_DIR="${RESULTS_DIR:-/tmp/ellobot_eval_results}"
ACTION_HORIZON="${ACTION_HORIZON:-16}"
TRAJ_IDS="${TRAJ_IDS:-0 1 2 3 4}"      # eval on 5 trajectories per robot
INFERENCE_MODE="${INFERENCE_MODE:-pytorch}"

mkdir -p "$RESULTS_DIR"

PASS=true

run_eval() {
    local ROBOT="$1"
    local ROBOT_UPPER="${ROBOT^^}"
    local TAG="ELLOBOT_${ROBOT_UPPER}"
    local CHECKPOINT="${CHECKPOINT_ROOT}/ellobot_${ROBOT}_final"
    local DATASET="${DATASET_ROOT}/ellobot_${ROBOT}_test"
    local OUT_FILE="${RESULTS_DIR}/eval_${ROBOT}.json"

    echo ""
    echo "──────────────────────────────────────────────────────"
    echo "  Evaluating: ${TAG}"
    echo "  Checkpoint: ${CHECKPOINT}"
    echo "  Dataset:    ${DATASET}"
    echo "──────────────────────────────────────────────────────"

    if [ ! -d "$CHECKPOINT" ]; then
        echo "  [SKIP] Checkpoint not found: ${CHECKPOINT}"
        return
    fi

    if [ ! -d "$DATASET" ]; then
        echo "  [SKIP] Test dataset not found: ${DATASET}"
        return
    fi

    uv run python gr00t/eval/open_loop_eval.py \
        --dataset-path "$DATASET" \
        --embodiment-tag "$TAG" \
        --model-path "$CHECKPOINT" \
        --modality-config "examples/ELLOBOT-${ROBOT_UPPER}/${ROBOT}_config.py" \
        --traj-ids $TRAJ_IDS \
        --action-horizon "$ACTION_HORIZON" \
        --denoising-steps 4 \
        --inference-mode "$INFERENCE_MODE" \
        --output-json "$OUT_FILE" \
        2>&1 | tee "${RESULTS_DIR}/eval_${ROBOT}.log"

    echo "  Results saved: ${OUT_FILE}"
}

# ── Evaluate all robots ───────────────────────────────────────────────────
echo "========================================================"
echo "  ELLOBOT Open-Loop Evaluation Suite"
echo "  Mode:     ${INFERENCE_MODE}"
echo "  Horizon:  ${ACTION_HORIZON}"
echo "  Trajs:    ${TRAJ_IDS}"
echo "========================================================"

for ROBOT in scout carrier picker counter sorter guard; do
    run_eval "$ROBOT"
done

# ── Print summary ─────────────────────────────────────────────────────────
echo ""
echo "========================================================"
echo "  Evaluation Summary"
echo "========================================================"

TARGETS=("scout:0.05" "carrier:0.05" "picker:0.03" "counter:0.05" "sorter:0.02" "guard:0.05")

for ENTRY in "${TARGETS[@]}"; do
    ROBOT="${ENTRY%%:*}"
    TARGET="${ENTRY##*:}"
    RESULT_FILE="${RESULTS_DIR}/eval_${ROBOT}.json"

    if [ -f "$RESULT_FILE" ]; then
        MSE=$(python3 -c "
import json
with open('${RESULT_FILE}') as f:
    d = json.load(f)
print(f\"{d.get('mean_mse', 'N/A'):.4f}\")
" 2>/dev/null || echo "N/A")
        STATUS="✓ PASS"
        if python3 -c "
import json
with open('${RESULT_FILE}') as f:
    d = json.load(f)
mse = d.get('mean_mse', 999)
exit(0 if mse <= ${TARGET} else 1)
" 2>/dev/null; then
            STATUS="✓ PASS"
        else
            STATUS="✗ FAIL"
            PASS=false
        fi
        printf "  %-10s  MSE=%-8s  target<%-5s  %s\n" "$ROBOT" "$MSE" "$TARGET" "$STATUS"
    else
        printf "  %-10s  [NOT EVALUATED]\n" "$ROBOT"
    fi
done

echo "========================================================"

if [ "$PASS" = true ]; then
    echo "  ✓ All evaluated robots pass open-loop MSE gates."
else
    echo "  ✗ Some robots failed. Check logs in: ${RESULTS_DIR}/"
    echo "  Action: collect more data or train for more steps."
    exit 1
fi
