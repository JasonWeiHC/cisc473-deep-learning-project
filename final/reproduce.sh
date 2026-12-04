#!/usr/bin/env bash
# One command for the whole final-project pipeline:  bash final/reproduce.sh
# Every step skips work whose output already exists, so it can be stopped and restarted at any point.
# Full run on a 4-core CPU: roughly 12 hours (27 enhancer trainings of ~30 min, 2 in parallel, then evaluation).
# Set P=1 to train one run at a time, or QUICK=1 for a smoke test (2 runs of 60 steps, 50 test frames).
set -euo pipefail
cd "$(dirname "$0")/.."
P=${P:-2}
DATA=${BDD_NIGHT:-data/bdd_night}
EP=12
if [ "${QUICK:-0}" = 1 ]; then   # smoke test writes to its own folders and never touches the real results
  export RUNS_DIR=$PWD/runs_quick RESULTS_DIR=$PWD/results_quick; EP=1
fi

# 1. data: BDD100K 2018 labels + the night images we use (Internet Archive mirror of the official release)
if [ ! -f "$DATA/test.json" ]; then
  mkdir -p data/bdd_raw
  [ -f data/bdd_raw/bdd100k_labels.zip ] || curl -L -o data/bdd_raw/bdd100k_labels.zip https://archive.org/download/bdd100k/bdd100k_labels.zip
  (cd data/bdd_raw && unzip -qn bdd100k_labels.zip)
  python3 final/data/prepare_bdd.py --labels "$(dirname "$(find data/bdd_raw -name 'bdd100k_labels_images_val.json' | head -1)")"
fi

# 2. frozen downstream models (trained on raw crops only) and the HSV rule (tuned on raw val)
R=${RUNS_DIR:-runs}
[ -f "$R/classifiers/hsv_rule.json" ] || python3 final/hsv_rule.py
for k in cnn_robust cnn_raw; do [ -f "$R/classifiers/${k}_s1.pth" ] || python3 final/classifier.py --kind $k --seed 1 --epochs $EP; done
[ -f final/weights/yolov8x.pt ] || curl -L -o final/weights/yolov8x.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x.pt

if [ "${QUICK:-0}" = 1 ]; then
  python3 final/train.py --variant none --seed 1 --steps 60
  python3 final/train.py --variant sig --lam 10 --seed 1 --steps 60
  for arm in raw official none_s1 sig_lam10_s1; do python3 final/evaluate.py --arm $arm --split test --limit 50 --det 10; done
  exit 0
fi

# 3. enhancer training: lambda sweep, brightness-matched control, loss ablations (3 seeds each)
final/run_jobs.sh final/jobs/train_final.txt "$P"

# 4. evaluation: val for every run (lambda selection), then test for every arm
R=${RUNS_DIR:-runs}; A=${RESULTS_DIR:-results/final}/arms
for arm in raw official; do [ -f "$A/${arm}_val.json" ] || python3 final/evaluate.py --arm $arm --split val; done
touch "$R/STOP_WATCH"            # the queue exits once nothing is left to do
final/watch_eval.sh
python3 final/zerodce_frames.py   # frame-level numbers of the original Zero-DCE on 25 test frames
python3 final/select_lambda.py
BEST=sig_lam$(python3 -c "import json;print('%g'%json.load(open('results/final/tables/lambda_selection_val.json'))['selected_lambda'])")

# 5. classifier seeds 2-3, then summary tables, failure analysis, figures
for s in 2 3; do [ -f runs/classifiers/cnn_robust_s$s.pth ] || python3 final/classifier.py --kind cnn_robust --seed $s; done
python3 final/repredict.py
python3 final/aggregate.py val >/dev/null
python3 final/aggregate.py test
python3 final/failure.py --best "$BEST"
python3 final/figures.py --best "$BEST"
