"""Train one model and save it to runs/<run-name>/.

Examples:
  uv run doodle-train --model mlp
  uv run doodle-train --model small_cnn
  uv run doodle-train --model deep_cnn --augment
  uv run doodle-train --model deep_cnn --augment --per-class 1000 --run-name deep_1k
"""
import argparse
import csv
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .data import load_dataset
from .models import build_model, count_params


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_tensor(x):
    """uint8 (N, 28, 28) with 0-255 -> float (N, 1, 28, 28) with 0-1."""
    return torch.from_numpy(np.asarray(x, dtype=np.float32) / 255.0).unsqueeze(1)


def augment_batch(x, max_rot=15, max_shift=0.12, scale=(0.85, 1.1)):
    """Random small rotation, shift and zoom for a whole batch at once (fast, runs on the GPU).

    A doodle that is slightly turned, moved or resized is still the same object,
    so this gives the model more varied examples for free.
    """
    b = x.shape[0]
    ang = (torch.rand(b, device=x.device) * 2 - 1) * math.radians(max_rot)
    s = torch.empty(b, device=x.device).uniform_(*scale)
    tx, ty = ((torch.rand(2, b, device=x.device) * 2 - 1) * max_shift * 2)
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


@torch.no_grad()
def predict(model, x, device, batch_size=1024):
    """Returns softmax probabilities (N, n_classes) for a float tensor x."""
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        out.append(F.softmax(model(x[i : i + batch_size].to(device)), dim=1).cpu())
    return torch.cat(out)


def accuracy(probs, y, k=1):
    topk = probs.topk(k, dim=1).indices
    return (topk == y[:, None]).any(dim=1).float().mean().item()


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    d = load_dataset()
    cats = d["categories"]

    # optionally use fewer training images per class (for the data-size experiment)
    x_tr, y_tr = d["x_train"], d["y_train"]
    if args.per_class:
        keep = np.concatenate([np.where(y_tr == c)[0][: args.per_class] for c in range(len(cats))])
        x_tr, y_tr = x_tr[keep], y_tr[keep]

    x_tr, y_tr = to_tensor(x_tr), torch.from_numpy(y_tr)
    x_val, y_val = to_tensor(d["x_val"]), torch.from_numpy(d["y_val"])
    x_te, y_te = to_tensor(d["x_test"]), torch.from_numpy(d["y_test"])

    model = build_model(args.model, len(cats)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * math.ceil(len(x_tr) / args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    name = args.run_name or f"{args.model}{'_aug' if args.augment else ''}" + (
        f"_{args.per_class}pc" if args.per_class else "")
    out_dir = C.RUNS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {name} | {args.model}, {count_params(model):,} params | {len(x_tr):,} train images | {device}")

    history, best_val, t0 = [], 0.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr))
        total_loss = 0.0
        for i in range(0, len(x_tr), args.batch_size):
            idx = perm[i : i + args.batch_size]
            xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
            if args.augment:
                xb = augment_batch(xb)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total_loss += loss.item() * len(idx)
        val_acc = accuracy(predict(model, x_val, device), y_val)
        history.append({"epoch": epoch, "train_loss": total_loss / len(x_tr), "val_acc": val_acc})
        print(f"  epoch {epoch:2d}  train loss {total_loss / len(x_tr):.4f}  val acc {val_acc:.4f}")
        if val_acc > best_val:  # keep the best epoch (early-stopping style)
            best_val = val_acc
            torch.save(model.state_dict(), out_dir / "model.pt")

    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=device))
    probs = predict(model, x_te, device)
    result = {
        "run": name, "model": args.model, "augment": args.augment,
        "train_per_class": args.per_class or C.N_TRAIN, "params": count_params(model),
        "epochs": args.epochs, "best_val_acc": best_val,
        "test_acc": accuracy(probs, y_te), "test_top3": accuracy(probs, y_te, k=3),
        "train_seconds": round(time.time() - t0, 1),
    }
    print(f"TEST  acc {result['test_acc']:.4f}  top-3 {result['test_top3']:.4f}")

    json.dump({"result": result, "history": history, "categories": cats, "args": vars(args)},
              open(out_dir / "metrics.json", "w"), indent=2)
    results_csv = C.RUNS_DIR / "results.csv"
    new = not results_csv.exists()
    with open(results_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result))
        if new:
            w.writeheader()
        w.writerow(result)
    return result


def load_run(run_dir, device=None):
    """Load a trained model from runs/<name>/. Returns (model, categories)."""
    device = device or get_device()
    meta = json.load(open(run_dir / "metrics.json"))
    model = build_model(meta["result"]["model"], len(meta["categories"])).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    model.eval()
    return model, meta["categories"]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["mlp", "small_cnn", "deep_cnn"], default="deep_cnn")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--augment", action="store_true", help="random rotation/shift/zoom during training")
    p.add_argument("--per-class", type=int, default=0, help="use only this many training images per class")
    p.add_argument("--run-name", default="")
    p.add_argument("--seed", type=int, default=0)
    return p


def main():
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
