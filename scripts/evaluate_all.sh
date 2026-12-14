#!/usr/bin/env bash
# Evaluate every trained model on its test set and write runs/summary.csv.
# Usage: bash scripts/evaluate_all.sh [extra args for scripts/evaluate.py, e.g. --device cpu]
set -euo pipefail
cd "$(dirname "$0")/.."

declare -A META=(
  [model_1]=Model_1 [model_2]=Model_2 [model_3]=Model_3
  [model_4]=Model_4 [model_5]=Model_5 [model_6]=Model_6
  [final_model]=final_Model [final_reduced]=final_Model
)
for m in model_1 model_2 model_3 model_4 model_5 model_6 final_model final_reduced; do
  echo "[evaluate_all] $m"
  python scripts/evaluate.py -c "configs/final/$m.py" \
      --metadata "data/metadata/${META[$m]}_classification.pkl" --name test "$@" \
      > "runs/$m/test.log" 2>&1
done
python scripts/summarize.py runs/*/test_predictions.csv --out runs/summary.csv
