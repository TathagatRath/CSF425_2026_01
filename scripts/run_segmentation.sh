#!/usr/bin/env bash
# Standalone inference for Exercise 2: runs inference_segmentation.py (and nothing else) with the best checkpoint.
#   bash run_segmentation.sh                         # prepared test boards: Graph-F (+ Graph-W if prepared)
#   bash run_segmentation.sh --data /path/to/boards --input_scale 1.0   # raw full-resolution Graph-F boards (+ masks/)
# Writes overlays (translucent predicted masks, assignment palette), metrics JSON and plots to results/segmentation/.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${DATA_ROOT:-data/graphf_seg}"
CKPT="${CKPT:-checkpoints/best_segment.ckpt}"
OUT="${OUT:-results/segmentation}"
if [[ " $* " == *" --data "* ]]; then
  python src/segmentation/inference_segmentation.py --ckpt "$CKPT" --out "$OUT" "$@"
else
  SETS=("$DATA_ROOT/boards/test")
  [[ -d "$DATA_ROOT/boards/w_test/images" ]] && SETS+=("$DATA_ROOT/boards/w_test")
  # prepared boards are already at the model's work scale (Graph-F 0.5x, Graph-W native) -> input_scale 0.5 = no resize
  python src/segmentation/inference_segmentation.py --ckpt "$CKPT" --out "$OUT" --data "${SETS[@]}" --input_scale 0.5 "$@"
fi
