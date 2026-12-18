"""Test every trained model on your own hand-drawn doodles (saved from the app).

Run:  uv run doodle-eval-mine
This shows how well the models work on drawings from outside the Quick, Draw! dataset.
"""
import numpy as np
import torch

from . import config as C
from .app import available_runs
from .train import get_device, load_run, predict


def main():
    files = sorted(C.MY_DOODLES_DIR.glob("*.npy"))
    if not files:
        raise SystemExit("No doodles yet. Draw some in the app and click 'Save drawing'.")
    device = get_device()
    labels = [f.name.rsplit("_", 1)[0] for f in files]
    x = torch.from_numpy(np.stack([np.load(f) for f in files]).astype(np.float32) / 255.0)[:, None]
    print(f"{len(files)} hand-labelled doodles, {len(set(labels))} categories")
    print(f"{'run':<20s} {'top-1':>6s} {'top-3':>6s}")
    for run in available_runs():
        model, cats = load_run(C.RUNS_DIR / run, device)
        y = torch.tensor([cats.index(l) for l in labels])
        probs = predict(model, x, device)
        top1 = (probs.argmax(1) == y).float().mean().item()
        top3 = (probs.topk(3, 1).indices == y[:, None]).any(1).float().mean().item()
        print(f"{run:<20s} {top1:6.1%} {top3:6.1%}")


if __name__ == "__main__":
    main()
