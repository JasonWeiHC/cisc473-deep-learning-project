#!/usr/bin/env bash
# Evaluation queue used while training runs. On each pass it does the most useful pending job first:
#   1. val eval of any finished run (needed for lambda selection),
#   2. the training-free lumratio arm, then test evals of the runs in the main/ablation/control tables,
#   3. the original Zero-DCE baseline (exact per-lamp inference),
#   4. test evals of the remaining lambda-sweep runs,
#   5. test eval with the detector (first 300 frames) for the arms listed in DET.
# The detector is run for seed 1 of the trainable arms only (CPU budget).
# Every job is skipped once its results JSON exists, so the script can be killed and restarted at any time.
cd "$(dirname "$0")/.."
DET="raw official none_s1 sig_lam10_s1"
mkdir -p runs/logs
run() {  # arm split det
  python3 final/evaluate.py --arm "$1" --split "$2" --det "$3" --threads 1 > "runs/logs/eval_$1_$2.log" 2>&1 \
    && echo "done $1 $2: $(tail -1 runs/logs/eval_$1_$2.log)" || echo "FAILED $1 $2"
}
pending_test() {  # finished runs without a test JSON, excluding DET arms; $1 = regex the name must match
  for d in runs/*/; do a=$(basename "$d"); [[ " $DET " == *" $a "* ]] && continue
    [[ "$a" =~ $1 ]] || continue
    [ -f "$d/final.pth" ] && [ ! -f "results/final/arms/${a}_test.json" ] && { echo "$a"; return; }; done
}
next() {
  for d in runs/*/; do a=$(basename "$d"); [ -f "$d/final.pth" ] && [ ! -f "results/final/arms/${a}_val.json" ] && { echo "$a val 0"; return; }; done
  [ -f results/final/arms/lumratio_test.json ] || { echo "lumratio test 0"; return; }
  a=$(pending_test '^(none|sig_lam10_|sig_box|angle|global)'); [ -n "$a" ] && { echo "$a test 0"; return; }
  [ -f results/final/arms/zerodce_test.json ] || { echo "zerodce test 0"; return; }
  a=$(pending_test '.'); [ -n "$a" ] && { echo "$a test 0"; return; }
  for a in $DET; do [ ! -f "results/final/arms/${a}_test.json" ] && { [ "$a" = raw ] || [ "$a" = official ] || [ -f "runs/$a/final.pth" ]; } && { echo "$a test 300"; return; }; done
}
while true; do
  job=$(next)
  if [ -n "$job" ]; then run $job; continue; fi
  [ -f runs/STOP_WATCH ] && break
  sleep 60
done
