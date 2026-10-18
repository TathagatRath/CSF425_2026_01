#!/usr/bin/env bash
# Exercise 1: run the standalone classifier inference/evaluation on test boards (images + VOC .xml boxes).
# Usage: scripts/run_classification.sh [<test_dir> ...]
#   e.g. scripts/run_classification.sh "/path/graph w/test" /path/graphf_voc/test
#   With no argument it runs on the bundled sample board in data_sample/ (smoke test, not a test-split result).
# Environment variables: CKPT (default checkpoints/best_classification.ckpt), OUT (default results/classification),
#   THRESHOLD (default 0.48 = t* chosen on validation for the submitted ResNet-18; the checkpoint predates storing t*).
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$#" -ge 1 ] || set -- data_sample
python src/classification/inference_classification.py \
    --ckpt "${CKPT:-checkpoints/best_classification.ckpt}" \
    --test_root "$@" \
    --out_dir "${OUT:-results/classification}" \
    --threshold "${THRESHOLD:-0.48}"
