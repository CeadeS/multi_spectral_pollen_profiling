#!/usr/bin/env bash
# Train all final models. Usage: bash scripts/train_all.sh [max_parallel_jobs]
# Each job uses one GPU; set CUDA_VISIBLE_DEVICES per job yourself if needed.
set -uo pipefail
cd "$(dirname "$0")/.."

PARALLEL="${1:-1}"
MODELS=(model_1 model_2 model_3 model_4 model_5 model_6 final_model final_reduced)
mkdir -p runs/logs

for m in "${MODELS[@]}"; do
  echo "[train_all] start $m"
  ( train -c "configs/final/$m.py" > "runs/logs/$m.log" 2>&1 \
      && echo "[train_all] done  $m" || echo "[train_all] FAILED $m (see runs/logs/$m.log)" ) &
  while [ "$(jobs -r | wc -l)" -ge "$PARALLEL" ]; do sleep 5; done
done
wait
