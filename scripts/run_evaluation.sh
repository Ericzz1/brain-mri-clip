#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG="${1:?Usage: bash scripts/run_evaluation.sh config checkpoint [auto|thresholds.json|fixed|calibrate] [gpus]}"
CKPT="${2:?selected checkpoint file required}"
THRESHOLDS="${3:-auto}"
GPUS="${4:-8}"
CONFIG="$(python "$ROOT/utils/run_artifacts.py" resolve "$CONFIG")"
CKPT="$(python "$ROOT/utils/run_artifacts.py" resolve "$CKPT")"
if [[ "$THRESHOLDS" == auto ]]; then
  THRESHOLDS="$(dirname "$CKPT")/thresholds.json"
  if [[ ! -f "$THRESHOLDS" ]]; then
    printf 'No validation thresholds found beside checkpoint: %s\n' "$THRESHOLDS" >&2
    printf 'Run with calibrate on validation, then pass the resulting threshold file.\n' >&2
    exit 1
  fi
fi
CKPT_KEY="$(python "$ROOT/utils/run_artifacts.py" key "$CKPT")"
MODE=inference
OUTPUT_KIND=evaluation
if [[ "$THRESHOLDS" == calibrate ]]; then
  MODE=calibrate
  OUTPUT_KIND=calibration
elif [[ "$THRESHOLDS" != fixed ]]; then
  THRESHOLDS="$(python "$ROOT/utils/run_artifacts.py" resolve "$THRESHOLDS")"
fi
RUN_NAME="${RUN_NAME:-$(basename "${CONFIG%.yaml}")_${CKPT_KEY}}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/$OUTPUT_KIND/$RUN_NAME}"
OUT_DIR="$(python "$ROOT/utils/run_artifacts.py" reserve "$OUT_DIR")"
cd "$ROOT"
TMP_CFG="$OUT_DIR/config.runtime.yaml"
DS_CONFIG="$(python "$ROOT/utils/launcher_config.py" --task "$MODE" \
  --config "$CONFIG" --output "$TMP_CFG" --output-dir "$OUT_DIR" --checkpoint "$CKPT" --root "$ROOT")"
printf 'Run directory: %s\n' "$OUT_DIR"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
THRESHOLD_ARGS=()
if [[ "$THRESHOLDS" != fixed && "$THRESHOLDS" != calibrate ]]; then
  THRESHOLD_ARGS=(--thresholds_file "$THRESHOLDS")
fi
"${DEEPSPEED_BIN:-deepspeed}" --num_gpus "$GPUS" "$ROOT/train.py" \
  --mode "$MODE" --weights_only --config "$TMP_CFG" --checkpoint "$CKPT" \
  --deepspeed_config "$DS_CONFIG" "${THRESHOLD_ARGS[@]}"
