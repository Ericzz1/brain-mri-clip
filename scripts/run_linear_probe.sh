#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG="${1:?Usage: bash scripts/run_linear_probe.sh <config.yaml> <checkpoint> [gpus] [seed]}"
CKPT="${2:?checkpoint path required}"
GPUS="${3:-8}"
SEED="${4:-42}"
CONFIG="$(python "$ROOT/utils/run_artifacts.py" resolve "$CONFIG")"
CKPT="$(python "$ROOT/utils/run_artifacts.py" resolve "$CKPT")"
CKPT_KEY="$(python "$ROOT/utils/run_artifacts.py" key "$CKPT")"
RUN_NAME="${RUN_NAME:-$(basename "${CONFIG%.yaml}")_${CKPT_KEY}_seed${SEED}}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/$RUN_NAME}"
OUT_DIR="$(python "$ROOT/utils/run_artifacts.py" reserve "$OUT_DIR")"
TMP_CFG="$OUT_DIR/config.runtime.yaml"
mkdir -p "$OUT_DIR/checkpoints" "$OUT_DIR/logs"

DS_CONFIG="$(python "$ROOT/utils/launcher_config.py" --task probe \
  --config "$CONFIG" --output "$TMP_CFG" --output-dir "$OUT_DIR" \
  --seed "$SEED" --checkpoint "$CKPT" --root "$ROOT")"
printf 'Run directory: %s\n' "$OUT_DIR"

cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

"${DEEPSPEED_BIN:-deepspeed}" --num_gpus "$GPUS" "$ROOT/train.py" \
  --mode train \
  --config "$TMP_CFG" \
  --deepspeed_config "$DS_CONFIG" \
  --checkpoint "$CKPT" \
  --weights_only
