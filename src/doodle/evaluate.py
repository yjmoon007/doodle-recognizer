"""Evaluate a trained run on the test set and save plots for the report.

Run:  uv run doodle-eval --run deep_cnn_aug
Saves to runs/<run>/: confusion_matrix.png, mistakes.png, per_class.csv
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import config as C
from .data import load_dataset
from .train import get_device, load_run, predict, to_tensor


def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def plot_confusion(cm, cats, path, title):
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cats)), cats, rotation=60, ha="right")
    ax.set_yticks(range(len(cats)), cats)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(cats)):
        for j in range(len(cats)):
            if norm[i, j] >= 0.03:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_mistakes(x, y, pred, probs, cats, path, n=24):
    wrong = np.where(pred != y)[0][:n]
    cols = 8
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, i in zip(np.ravel(axes), wrong):
        ax.imshow(x[i], cmap="gray_r")
        ax.set_title(f"true: {cats[y[i]]}\npred: {cats[pred[i]]} ({probs[i, pred[i]]:.0%})", fontsize=7)
    fig.suptitle("Test mistakes")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="folder name under runs/")
    args = p.parse_args()
    run_dir = C.RUNS_DIR / args.run
    device = get_device()
    model, cats = load_run(run_dir, device)
    d = load_dataset()
    y = d["y_test"]
    probs = predict(model, to_tensor(d["x_test"]), device).numpy()
    pred = probs.argmax(1)

    cm = confusion_matrix(y, pred, len(cats))
    acc = (pred == y).mean()
    plot_confusion(cm, cats, run_dir / "confusion_matrix.png", f"{args.run}: test accuracy {acc:.1%}")
    plot_mistakes(d["x_test"], y, pred, probs, cats, run_dir / "mistakes.png")

    per_class = cm.diagonal() / cm.sum(1)
    with open(run_dir / "per_class.csv", "w") as f:
        f.write("category,accuracy\n")
        for c, a in sorted(zip(cats, per_class), key=lambda t: t[1]):
            f.write(f"{c},{a:.4f}\n")

    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(off, axis=None)[::-1][:8], off.shape))[0]
    print(f"test accuracy {acc:.4f}")
    print("hardest categories:", ", ".join(f"{c} {a:.0%}" for c, a in sorted(zip(cats, per_class), key=lambda t: t[1])[:5]))
    print("most common confusions (true -> predicted):")
    for i, j in pairs:
        print(f"  {cats[i]:>9s} -> {cats[j]:<9s} {off[i, j]} times")
    print(f"plots saved in {run_dir}")


if __name__ == "__main__":
    main()
