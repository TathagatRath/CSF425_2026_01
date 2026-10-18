#!/usr/bin/env bash
# Train + evaluate the three trials, then merge results and select best_segment.ckpt (by validation S_seg).
#   bash scripts/train_segmentation.sh                 # all trials
#   bash scripts/train_segmentation.sh trial2_tiled    # one trial (config name)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${DATA_ROOT:-data/graphf_seg}"
CONFIGS=("${@:-trial1_whole_baseline trial2_tiled trial3_tiled_hires trial4_tiled_hires_v8s}")
for c in ${CONFIGS[@]}; do
  python src/segmentation/train_segmentation.py --config "configs/$c.yaml" --data_root "$DATA_ROOT"
done
python src/segmentation/report.py
