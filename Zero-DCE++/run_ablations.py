"""Whole ablation study: weight selection on val, multi-seed training, test evaluation.

    python run_ablations.py --bdd_dir data/bdd_signal --sice_dir data/train_data \
        --classifier runs/classifier.pth --lol_dir data/LOLdataset/eval15

Safe to re-run: finished trainings are skipped. Add --dry_run to see the plan.

Selection (first seed, val split only): among the weights whose brightness gain
is at least --keep_gain times the baseline's, take the best val macro-F1 (or the
lowest chroma shift with --select_by chroma). The guard matters because an
enhancer that does nothing has perfect colour fidelity. Every variant gets the
same number of weights to try. The test split is only used at the very end.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

GRIDS = {
    "signal": [1, 5, 10, 50],           # lambda_signal, from the report
    "angular": [1, 5, 10, 50],
    "global_color": [10, 50, 100, 500],  # colour-constancy weight (default 5)
}


def run_name(variant, weight, seed, epochs):
    middle = "" if weight is None else f"_w{weight:g}"
    return f"{variant}{middle}_s{seed}_e{epochs}"


def train(args, variant, weight, seed, epochs):
    folder = Path(args.out) / run_name(variant, weight, seed, epochs)
    command = ["--variant", variant, "--seed", str(seed), "--epochs", str(epochs),
               "--bdd_train", str(Path(args.bdd_dir) / "train.json"), "--out", str(folder),
               "--batch_size", str(args.batch_size), "--num_workers", str(args.num_workers),
               "--tau", str(args.tau)]
    if weight is not None:
        command += ["--weight", str(weight)]
    if args.sice_dir:
        command += ["--sice_dir", args.sice_dir]
    if args.init:
        command += ["--init", args.init.format(seed=seed)]
    checkpoint = folder / "last.pth"
    if args.dry_run:
        print("python train_extension.py " + " ".join(command))
        return str(checkpoint)

    from train_extension import parse_args
    wanted = vars(parse_args(command))
    done = folder / "done.json"
    if done.is_file() and checkpoint.is_file():
        previous = json.loads(done.read_text())
        changed = [k for k, v in wanted.items() if k != "num_workers" and previous.get(k) != v]
        if changed:
            raise SystemExit(f"{folder} was trained with different {changed}. "
                             "Delete it or use another --out.")
        print(f"skip (done): {folder.name}")
    else:
        subprocess.run([sys.executable, str(HERE / "train_extension.py"), *command], check=True)
    return str(checkpoint)


def choose(rows, minimum_gain, select_by, score_key):
    """Pick one weight's row according to the rule in the module docstring."""
    eligible = [r for r in rows if r["luminance_gain"] >= minimum_gain]
    if not eligible:
        best = max(rows, key=lambda r: r["luminance_gain"])
        print(f"WARNING: no {best['variant']} weight reached the brightness guard; "
              f"taking the brightest (weight {best['weight']}). Report this.")
        return best
    if select_by == "chroma":
        return min(eligible, key=lambda r: r["chroma_shift"])
    return max(eligible, key=lambda r: (r[score_key], -r["chroma_shift"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bdd_dir", required=True)
    ap.add_argument("--sice_dir")
    ap.add_argument("--init", help="optional start checkpoint; {seed} is substituted")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--tune_epochs", type=int, help="shorter runs for weight selection")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--variants", nargs="+", choices=GRIDS, default=list(GRIDS))
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--classifier")
    ap.add_argument("--select_by", choices=("f1", "chroma"), default="f1")
    ap.add_argument("--keep_gain", type=float, default=0.9)
    ap.add_argument("--lol_dir")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=CKPT[,CKPT]",
                    help="more checkpoints for the test tables, e.g. your SICE-only runs")
    ap.add_argument("--eval_out", default="eval_results")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    tune_epochs = args.tune_epochs or args.epochs
    tune_seed = args.seeds[0]

    base_checkpoint = train(args, "baseline", None, tune_seed, tune_epochs)
    candidates = {v: [(w, train(args, v, w, tune_seed, tune_epochs)) for w in GRIDS[v]]
                  for v in args.variants}
    if args.dry_run:
        for seed in args.seeds:
            for variant in ["baseline"] + args.variants:
                weight = "" if variant == "baseline" else " --weight <selected>"
                print(f"final: --variant {variant}{weight} --seed {seed} --epochs {args.epochs}")
        print("(final runs that match a selection run are reused)")
        return

    import torch
    from classifiers import CNNClassifier, HSVClassifier
    from evaluate_extension import (evaluate_signals, main as evaluate, make_enhancer,
                                    summarise, write_csv)
    from signal_data import load_manifest

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.classifier:
        name, classifier = "cnn", CNNClassifier(args.classifier, device)
    else:
        name, classifier = "hsv", HSVClassifier()
        print("No --classifier given: selecting with the HSV rule-based classifier.")
    val = load_manifest(Path(args.bdd_dir) / "val.json")

    def score(variant, weight, checkpoint):
        boxes, images = evaluate_signals(make_enhancer(checkpoint, device), val,
                                         {name: classifier}, args.tau)
        s, _ = summarise(boxes, images, [name])
        return {"variant": variant, "weight": weight, "luminance_gain": s["luminance_gain"],
                "chroma_shift": s["all/chroma_shift"], "washed_out": s["all/washed_out"],
                f"{name}_accuracy": s[f"{name}/accuracy"], f"{name}_macro_f1": s[f"{name}/macro_f1"]}

    base = score("baseline", None, base_checkpoint)
    if base["luminance_gain"] <= 0:
        raise SystemExit("The baseline does not brighten the val images; fix that before ablating.")
    table, selected = [score("raw", None, None), base], {}
    for variant, runs in candidates.items():
        rows = [score(variant, w, ckpt) for w, ckpt in runs]
        best = choose(rows, args.keep_gain * base["luminance_gain"], args.select_by,
                      f"{name}_macro_f1")
        selected[variant] = best["weight"]
        for row in rows:
            row["selected"] = row is best
        table += rows
        print(f"selected {variant}: weight={best['weight']}")
    write_csv(Path(args.out) / "selection_val.csv", table)
    (Path(args.out) / "selected_weights.json").write_text(json.dumps(selected, indent=2))

    final = {variant: [train(args, variant, selected.get(variant), seed, args.epochs)
                       for seed in args.seeds]
             for variant in ["baseline"] + args.variants}
    runs_file = Path(args.out) / "runs.json"
    runs_file.write_text(json.dumps(final, indent=2))

    command = ["--test", str(Path(args.bdd_dir) / "test.json"), "--runs", str(runs_file),
               "--out", args.eval_out, "--tau", str(args.tau)]
    if args.classifier:
        command += ["--classifier", args.classifier]
    if args.lol_dir:
        command += ["--lol_dir", args.lol_dir]
    for item in args.extra:
        command += ["--method", item]
    evaluate(command)


if __name__ == "__main__":
    main()
