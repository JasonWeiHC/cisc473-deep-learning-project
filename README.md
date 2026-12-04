# CISC 473: Deep Learning – P02 Zero-Reference Low-Light Image Enhancement

Jason Wei, Winston Chu, Alexander Marinkovich.

Zero-DCE++ brightens night images with a per-channel curve, which can turn a red or yellow traffic lamp white or
orange. We add a signal-chromaticity loss L_signal (an L1 penalty on the change of x / (R+G+B) over the
emissive pixels of labelled lamps), fine-tune Zero-DCE++ with it on BDD100K night frames, and measure lamp colour,
traffic-light state recognition (frozen classifiers) and detection (frozen YOLOv8x) against controlled baselines.

## Reproduce

```bash
pip install -r requirements.txt
# everything: data, classifiers, 27 trainings, evaluation, tables, figures
bash final/reproduce.sh
# smoke test: 2 short trainings, 50 test frames, separate folders
QUICK=1 bash final/reproduce.sh
```

Every step skips work whose output exists, so the script can be interrupted and restarted. On our CPU without
a GPU, the full run takes roughly 12 hours, mostly enhancer training (27 runs of about 30 minutes, two in parallel).
Set P=1 to train one run at a time.

### Data

BDD100K data set can be downloaded through `reproduce.sh`. Only the
night images we use, fetched one by one from inside the image zips. We keep frames tagged night with at least one
red, yellow or green light of 8 px or more on its short side.

| Split | Source                                           | Frames | Lights (R / Y / G)            |
| ----- | ------------------------------------------------ | ------ | ----------------------------- |
| train | official train (sampled, all yellow frames kept) | 2,400  | 9,990 (3,993 / 1,153 / 4,844) |
| val   | official train (held out)                        | 600    | 2,492 (985 / 279 / 1,228)     |
| test  | all qualifying official **val** frames           | 2,427  | 9,311 (3,823 / 189 / 5,299)   |

Set `BDD_NIGHT=/path` to keep the data elsewhere, and `RUNS_DIR` / `RESULTS_DIR` to move checkpoints and results.

### Individual Steps

```bash
# one enhancer run -> runs/sig_lam10_s1/final.pth
python3 final/train.py --variant sig --lam 10 --seed 1
# -> results/final/arms/sig_lam10_s1_test.json
python3 final/evaluate.py --arm sig_lam10_s1 --split test
# released Zero-DCE++, with YOLO on 300 frames
python3 final/evaluate.py --arm official --split test --det 300
python3 final/aggregate.py test && python3 final/figures.py --best sig_lam10
python3 -m pytest final/tests -q
```

Arms: raw, official (released Zero-DCE++), zerodce (released Zero-DCE), lumratio (luminance-ratio rule on
the released Zero-DCE++ output), or any run folder name in runs/.

### Seeds

Every source of randomness has a fixed seed: Enhancer seeds per arm (`final/jobs/train_final.txt`) which are 1, 2, 3 (λ=50: 1, 2; --exp_target 0.5: 1 only)

Every trained arm in the main comparison and the ablations has mean ± std over 3 seeds.

## Environment Used

Python 3.13, torch 2.15 (CPU), ultralytics 8.4, CPU, no GPU, and PyPI.

## AI Tool Disclosure

Code development was AI-assisted through Claude (Anthropic) and was used to help run experiments and formulate the documentation. Results were all review and verified by our group. The rest, including ideas, direction, and planning, came from the group.
