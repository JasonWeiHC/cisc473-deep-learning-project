#!/usr/bin/env bash
# usage: final/run_evals.sh <listfile> [threads]   -- each line: <arm> <split> [det_frames]; done arms are skipped
cd "$(dirname "$0")/.."
T=${2:-1}
mkdir -p runs/logs
grep -v '^\s*#' "$1" | grep -v '^\s*$' | while read -r arm split det; do
  [ -f "results/final/arms/${arm}_${split}.json" ] && { echo "skip $arm $split"; continue; }
  python3 final/evaluate.py --arm "$arm" --split "$split" --det "${det:-0}" --threads "$T" > "runs/logs/eval_${arm}_${split}.log" 2>&1 \
    && echo "done $arm $split: $(tail -1 runs/logs/eval_${arm}_${split}.log)" || echo "FAILED $arm $split"
done
