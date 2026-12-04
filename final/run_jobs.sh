#!/usr/bin/env bash
# usage: final/run_jobs.sh <jobfile> [parallel]   -- one "train.py args" per line; finished runs are skipped
set -u
cd "$(dirname "$0")/.."
P=${2:-2}
mkdir -p runs/logs
grep -v '^\s*#' "$1" | grep -v '^\s*$' | xargs -P "$P" -I{} bash -c '
  args="{}"; tag=$(echo "$args" | tr " -" "__")
  python3 final/train.py $args --threads 2 --workers 1 > "runs/logs/train$tag.log" 2>&1 && echo "done: $args" || echo "FAILED: $args"'
