#!/usr/bin/env bash
#   bash scripts/tune.sh <cohort> <feats> <hp_file> <run_dir> <tuning options of glitr.train>
#   tunes the five outer folds in parallel (seed 42) and writes the chosen hyperparameters of the cohort to <hp_file>
set -eu
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
COHORT=$1; FEATS=$2; HP_FILE=$3; RUN=$4/$1; shift 4
GPUS=${GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l)}; [ "$GPUS" -gt 0 ] || GPUS=1
pids=()
for k in 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$((k % GPUS)) python -m glitr.train --features "$FEATS" --gt "configs/gt_$COHORT.csv" \
    --folds-file "configs/folds_$COHORT.csv" --out "$RUN" --seed 42 --only-fold $k "$@" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done   # stops here if a fold failed
python - "$HP_FILE" "$COHORT" "$RUN/s42" <<'PY'
import json, os, sys
path, cohort, run = sys.argv[1:]
hp = json.load(open(path)) if os.path.exists(path) else {}
hp[cohort] = {f"fold{k}": json.load(open(os.path.join(run, f"hp_fold{k}.json"))) for k in range(1, 6)}
json.dump(hp, open(path, "w"), indent=1)
PY
