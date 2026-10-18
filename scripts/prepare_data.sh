#!/usr/bin/env bash
# Build boards/, yolo_whole/ and yolo_tiles/ from the Graph-F split.
#   bash scripts/prepare_data.sh /path/to/Graph-F_split   (or the graph-f-pcb-voc Kaggle dataset root)
set -euo pipefail
cd "$(dirname "$0")/.."
SRC="${1:?usage: prepare_data.sh <Graph-F root with train/ and test/>}"
OUT="${2:-${DATA_ROOT:-data/graphf_seg}}"
python src/segmentation/prepare_data.py --src "$SRC" --out "$OUT" --workers "${WORKERS:-4}"
