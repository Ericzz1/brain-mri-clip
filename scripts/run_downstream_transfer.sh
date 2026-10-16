#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG="${1:?Usage: bash scripts/run_downstream_transfer.sh config dataset fold classifier checkpoint [gpus]}"
DATASET="${2:?dataset required}"
FOLD="${3:?fold required}"
STRATEGY="${4:?downstream_classifier or linear_probe required}"
case "$STRATEGY" in
  downstream_classifier|linear_probe) ;;
  *) printf 'Classifier must be downstream_classifier or linear_probe.\n' >&2; exit 2 ;;
esac
CKPT="${5:?exported checkpoint file required}"
GPUS="${6:-8}"
SEED="${SEED:-42}"
CONFIG="$(python "$ROOT/utils/run_artifacts.py" resolve "$CONFIG")"
CKPT="$(python "$ROOT/utils/run_artifacts.py" resolve "$CKPT")"
CKPT_KEY="$(python "$ROOT/utils/run_artifacts.py" key "$CKPT")"
RUN_NAME="${RUN_NAME:-$(basename "${CONFIG%.yaml}")_${CKPT_KEY}_seed${SEED}/${DATASET}_${STRATEGY}_fold${FOLD}}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/downstream/$RUN_NAME}"
OUT_DIR="$(python "$ROOT/utils/run_artifacts.py" reserve "$OUT_DIR")"
cd "$ROOT"
TMP_CFG="$OUT_DIR/config.runtime.yaml"
python "$ROOT/utils/launcher_config.py" --task downstream \
  --config "$CONFIG" --output "$TMP_CFG" --output-dir "$OUT_DIR"
printf 'Run directory: %s\n' "$OUT_DIR"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
python -m torch.distributed.run --standalone --nproc_per_node "$GPUS" "$ROOT/train_downstream.py" \
  --config "$TMP_CFG" --dataset "$DATASET" --fold "$FOLD" --strategy "$STRATEGY" \
  --output_dir "$OUT_DIR" --seed "$SEED" --pretrained_path "$CKPT"
