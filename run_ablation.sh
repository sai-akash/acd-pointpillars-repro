#!/usr/bin/env bash
# Runs the 6 ablation configurations of paper Table 4 (rows 1-6).
# Usage: DATA_ROOT=/path/to/pointcloud_annotation_3000/dataset ./run_ablation.sh [seed ...]
# Multi-GPU: set GPUS="0 1 2" to run configs in parallel (one per GPU).
set -euo pipefail
DATA_ROOT=${DATA_ROOT:?set DATA_ROOT to .../pointcloud_annotation_3000/dataset}
WORK_DIR=${WORK_DIR:-work}
SEEDS=${@:-0}
GPUS=(${GPUS:-0})
CONFIGS=(
  "pp_baseline|"
  "attnpfn|--pfn attn"
  "ca|--ca"
  "diou|--diou"
  "attnpfn_ca|--pfn attn --ca"
  "acd_full|--pfn attn --ca --diou"
)
cd "$(dirname "$0")"
# build split + GT database once before parallel jobs
python -c "from acd.config import Config; from acd.data import make_split, build_gt_db, ground_alignment; c=Config(data_root='$DATA_ROOT', work_dir='$WORK_DIR'); s=make_split(c); ground_alignment(c); build_gt_db(c, s['train'])"
i=0
for seed in $SEEDS; do
  for c in "${CONFIGS[@]}"; do
    name="${c%%|*}_s${seed}"; flags="${c#*|}"
    gpu=${GPUS[$((i % ${#GPUS[@]}))]}
    if [ -f "$WORK_DIR/runs/$name/test_results.json" ]; then echo "skip $name"; i=$((i+1)); continue; fi
    echo "== $name on GPU $gpu: $flags"
    mkdir -p "$WORK_DIR/runs/$name"
    CUDA_VISIBLE_DEVICES=$gpu python train.py --name "$name" --data_root "$DATA_ROOT" --work_dir "$WORK_DIR" --seed "$seed" $flags \
      > "$WORK_DIR/runs/$name/stdout.log" 2>&1 &
    i=$((i+1))
    if (( i % ${#GPUS[@]} == 0 )); then wait; fi
  done
done
wait
python make_tables.py --work_dir "$WORK_DIR"
