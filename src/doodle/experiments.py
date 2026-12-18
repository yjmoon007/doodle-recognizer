"""Run the experiments for the report and plot the results.

  uv run doodle-experiments models      # MLP vs small CNN vs deep CNN (with/without augmentation)
  uv run doodle-experiments datasize    # deep CNN trained on 250 ... 10,000 images per class
  uv run doodle-experiments plot        # just redraw the plots from runs/results.csv

Add --epochs 3 for a quick test run.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .train import build_parser, train

MODEL_RUNS = [
    ("mlp", False), ("small_cnn", False), ("deep_cnn", False), ("deep_cnn", True),
]
DATA_SIZES = [250, 500, 1000, 2500, 5000, 10000]


def run(model, augment, epochs, per_class=0, name=""):
    argv = ["--model", model, "--epochs", str(epochs)]
    if augment:
        argv.append("--augment")
    if per_class:
        argv += ["--per-class", str(per_class)]
    if name:
        argv += ["--run-name", name]
    return train(build_parser().parse_args(argv))


def read_results():
    path = C.RUNS_DIR / "results.csv"
    if not path.exists():
        return []
    rows = list(csv.DictReader(open(path)))
    latest = {r["run"]: r for r in rows}  # if a run was repeated, keep the latest
    return list(latest.values())


def plot():
    rows = read_results()
    if not rows:
        print("no results yet")
        return

    model_rows = [r for r in rows if not r["run"].startswith("size_")]
    if model_rows:
        fig, ax = plt.subplots(figsize=(7, 4))
        names = [r["run"] for r in model_rows]
        acc = [float(r["test_acc"]) for r in model_rows]
        bars = ax.bar(names, acc, color="#4C72B0")
        for b, r in zip(bars, model_rows):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                    f"{float(r['test_acc']):.1%}\n{int(r['params']) / 1e6:.2f}M params",
                    ha="center", fontsize=8)
        ax.set_ylim(min(acc) - 0.1, 1.0)
        ax.set_ylabel("test accuracy (20 classes)")
        ax.set_title("Model comparison")
        fig.tight_layout()
        fig.savefig(C.RUNS_DIR / "model_comparison.png", dpi=130)
        plt.close(fig)

    size_rows = sorted((r for r in rows if r["run"].startswith("size_")), key=lambda r: int(r["train_per_class"]))
    if size_rows:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([int(r["train_per_class"]) for r in size_rows], [float(r["test_acc"]) for r in size_rows], "o-")
        ax.set_xscale("log")
        ax.set_xlabel("training images per class (log scale)")
        ax.set_ylabel("test accuracy")
        ax.set_title("Deep CNN: accuracy vs amount of training data")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(C.RUNS_DIR / "data_size.png", dpi=130)
        plt.close(fig)
    print(f"plots saved in {C.RUNS_DIR}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("which", choices=["models", "datasize", "plot"])
    p.add_argument("--epochs", type=int, default=10)
    args = p.parse_args()
    if args.which == "models":
        for model, aug in MODEL_RUNS:
            run(model, aug, args.epochs)
    elif args.which == "datasize":
        for n in DATA_SIZES:
            run("deep_cnn", True, args.epochs, per_class=n, name=f"size_{n}")
    plot()


if __name__ == "__main__":
    main()
