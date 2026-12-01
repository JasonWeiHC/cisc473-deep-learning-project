# Week 8: signal-colour extension, ablations, evaluation

**Status: code only. No model has been trained and there are no results yet.**
It was written without PyTorch, a GPU or the datasets. What has and has not been
tested is listed at the bottom.

## Data folder

Run everything from the project folder (the one that contains `data/`).

```text
data/
  bdd100k_subset/        created by download_bdd100k.py: images + labels.json
  LOLdataset/
    eval15/high, low     paired test images for PSNR/SSIM (--lol_dir)
    our485/              not used
    __MACOSX/            left over from unzipping, not used
  test_data/real/        only lowlight_test.py uses it
  train_data/            SICE training images, .jpg files directly inside (--sice_dir)
  bdd_signal/            created by prepare_bdd.py
```

You do not need to download all of BDD100K. `download_bdd100k.py` takes a labelled
subset from the Hugging Face mirror `dgural/bdd100k` (which appears to be the
10,000-image validation split):

- By default, 100 night images with a red/yellow/green light, plus 100 non-night ones
  used only to train the state classifier. It also fetches the mirror's label file
  (about 71 MB). `run_model.py` reads this folder too, so it will see both kinds.
- If you ran the old version, delete `data/bdd100k_subset/` first to clear the
  unlabelled images.
- **Not yet confirmed:** that the mirror's labels include traffic-light colour. The
  script checks. If they do not, it stops and asks for the official validation label
  file: rerun it with `--labels path/to/bdd100k_labels_images_val.json`
  (`det_val.json` in the `det_20` release). The full image set is still not needed.

**How big a subset?** 100 night images is enough to check that everything runs, not
for report results: it gives 68 train / 16 val / 16 test, very few yellow lights, and
only about 1 training batch in 5 contains a BDD image (the rest are SICE, where the
signal loss does nothing). For results use `--num_images 10000`, which takes every
usable night image in the mirror; the script prints how many there are. If a large
download is interrupted, rerun the command; images already saved are skipped.

## Run order

Each command is a single line so it works in PowerShell (the VS Code default on
Windows).

Setup:

```powershell
pip install -r requirements.txt
```

1\. Download the labelled subset and make the splits:

```powershell
python download_bdd100k.py
python prepare_bdd.py --labels data/bdd100k_subset/labels.json --images data/bdd100k_subset --out data/bdd_signal
```

The split is 2000/500/500 if there are at least 3000 night images, otherwise all of
them in the same 4:1:1 ratio.

2\. Check before training. All tests should pass; only the sklearn one may be skipped.

```powershell
python -m pytest tests
python debug_checks.py --bdd_train data/bdd_signal/train.json
```

3\. Train the state classifier (once, on raw crops, then frozen):

```powershell
python train_classifier.py --train data/bdd_signal/classifier_train.json --val data/bdd_signal/val.json --out runs/classifier.pth
```

4\. Run the ablations and test evaluation (add `--dry_run` first to see the plan):

```powershell
python run_ablations.py --bdd_dir data/bdd_signal --sice_dir data/train_data --classifier runs/classifier.pth --lol_dir data/LOLdataset/eval15 --extra "sice_only=snapshots_seed_1/Epoch99.pth,snapshots_seed_2/Epoch99.pth,snapshots_seed_3/Epoch99.pth"
```

Keep the quotes around the `--extra` value, or PowerShell splits it at the commas.
`--extra` assumes the `snapshots_seed_*` folders are in the project folder and hold
your Zero-DCE++ (not Zero-DCE) models. Leave it out if you do not have them.

In step 2, open `debug_out/overlay_*.png`: magenta pixels should be on the lit bulbs.
In the overfit check, `signal` should reach a clearly lower `lamp_distance` than
`baseline` while its output is still brighter than the input.

Cost: 21 trainings at the defaults (13 for weight selection on seed 1, 8 more for
seeds 2 and 3). The log prints seconds per epoch, so time one run first. If it is
too slow, `--tune_epochs 30` shortens selection (13 selection runs at 30 epochs,
then 12 final runs). Re-running skips finished trainings. Delete `runs/` if you
regenerate the data.

Outputs: `eval_results/summary.md` (tables and confusion matrices), `summary.csv`,
`per_run.csv`, `per_box.csv`, `lamp_grid.png`, and `runs/selection_val.csv`
(the weight sweep). For NLIEE, rerun `evaluate_extension.py` with `--save_images`
and use `run_nliee.m` in MATLAB (not tested).

## Choices the midterm report does not fix (check these)

| Choice | Value used |
|---|---|
| Percentile tau in Eq. 2 | 0.90 (`--tau`) |
| Luminance | Rec.601 |
| Boxes with colour `none` | excluded from loss and evaluation |
| Minimum box side | 4 px at native resolution, 2 px after resizing |
| Training data | BDD night train split mixed with SICE (`--sice_dir`), from scratch, same for all variants |
| Weight selection | best val macro-F1 among weights keeping >= 90% of the baseline's brightness gain |
| Angular weights | 1, 5, 10, 50 |
| Global colour weights | 10, 50, 100, 500 (default is 5) |
| State classifier | ResNet-18 (ImageNet init) fine-tuned on raw crops, plus the HSV rule |
| Inference | native resolution, scale_factor=1 |

The baseline in the ablation is retrained on the same data as the other variants.
Your SICE-only models are a useful extra row, but comparing them directly with the
extension would mix the effect of the loss with the effect of the training data.

## Reading the results

- Doing nothing gives zero colour shift. Always read colour metrics next to brightness.
- Chroma shift is the `signal` variant's own training objective. The independent
  evidence is classification, hue shift and washed-out rate.
- Hue shift only covers pixels that stay coloured; washed-out rate covers the rest.
- The HSV rule can still read a lamp with a white core from its coloured fringe.
  Your preliminary 98% -> 32% came from your own HSV classifier, so expect
  different numbers from this one.
- With fewer than 3000 night images, the state classifier learns from non-night crops
  only. Check its accuracy on the `raw` row before relying on it.
- Training boxes are shrunk by the 512x512 resize (about 2.5x horizontally), so very
  small lamps contribute only a few pixels to the loss.

## Fixes to the baseline code

- `lowlight_train.py`: `--load_pretrain False` used to mean True (now a plain flag);
  checkpoint also saved at the end of each epoch (the last few iterations were lost);
  nested snapshot folders work.
- `dataloader.py`: file list sorted before shuffling (seeded order now reproducible
  across machines, so it differs from your earlier runs); images forced to RGB.
- `Myloss.py`: no hard-coded `.cuda()`; removed two values in `L_spa` that were
  computed and never used. `L_spa` and `L_exp` give identical values before and
  after on the same inputs (checked with the NumPy imitation described below).
- Not changed: `lowlight_test.py` uses `scale_factor=12` while your training and
  evaluation use 1. Do not mix its outputs with the others.

## To change in the final report

- The published 16.57 / 0.59 you compare against is Zero-DCE on **SICE Part2**
  ([Zero-DCE paper, Table 2](https://arxiv.org/pdf/2001.06826)), but
  `evaluate_snapshots.py` evaluates **LOL-v1 eval15**. Either evaluate on SICE Part2
  or drop the direct comparison.
- Table 1's caption says "SICE, 80/20" while the text says LOL-v1 eval15.
- The midterm describes 2000/500/500 images chosen from tens of thousands. With the
  Hugging Face subset, report the split sizes `prepare_bdd.py` prints and say the
  images come from that mirror.

## What was tested

- Run and passing: 17 tests that need no PyTorch (metrics, data preparation, and the
  download script against a fake repository). It has not contacted Hugging Face.
- The training and evaluation scripts and `lowlight_train.py` were run end to end on
  tiny synthetic images against a throwaway NumPy imitation of the PyTorch calls.
  That catches crashes and wiring errors. It says nothing about gradients, real
  PyTorch behaviour, GPU use, memory or speed.
- **Not run:** anything on real PyTorch, including `tests/test_signal_loss.py` in full.
  Run step 2 first.
