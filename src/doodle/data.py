"""Download the Quick, Draw! bitmaps, keep a subset, and split it into train/val/test.

Run:  uv run doodle-download
Each category file holds 100k+ drawings of 28x28 = 784 pixels (0 = background, 255 = ink).
We keep N_PER_CLASS drawings per category in one small .npz file.
"""
import argparse
import urllib.request

import numpy as np

from . import config as C


def download_category(name: str) -> None:
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = C.RAW_DIR / f"{name}.npy"
    if path.exists():
        print(f"  {name}: already downloaded")
        return
    url = C.URL.format(name.replace(" ", "%20"))
    print(f"  {name}: downloading {url}")
    urllib.request.urlretrieve(url, path)


def build_subset(categories, n_per_class, keep_raw=True):
    """Take n_per_class random drawings per category and split them."""
    rng = np.random.default_rng(C.SEED)
    splits = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for label, name in enumerate(categories):
        arr = np.load(C.RAW_DIR / f"{name}.npy")  # (N, 784) uint8, loaded fully so Windows can delete the file
        idx = rng.choice(len(arr), size=n_per_class, replace=False)
        x = np.asarray(arr[np.sort(idx)]).reshape(-1, 28, 28)
        x = x[rng.permutation(len(x))]
        parts = {
            "train": x[: C.N_TRAIN],
            "val": x[C.N_TRAIN : C.N_TRAIN + C.N_VAL],
            "test": x[C.N_TRAIN + C.N_VAL : n_per_class],
        }
        for split, xs in parts.items():
            splits[split][0].append(xs)
            splits[split][1].append(np.full(len(xs), label, dtype=np.int64))
        print(f"  {name}: {len(arr):,} available, kept {n_per_class:,}")
        if not keep_raw:
            (C.RAW_DIR / f"{name}.npy").unlink()

    out = {}
    for split, (xs, ys) in splits.items():
        out[f"x_{split}"] = np.concatenate(xs)
        out[f"y_{split}"] = np.concatenate(ys)
    out["categories"] = np.array(categories)
    np.savez_compressed(C.DATASET_FILE, **out)
    print(f"saved {C.DATASET_FILE}: " + ", ".join(f"{k} {v.shape}" for k, v in out.items()))


def load_dataset():
    """Returns dict with x_train, y_train, x_val, y_val, x_test, y_test (uint8 images) and categories."""
    if not C.DATASET_FILE.exists():
        raise SystemExit(f"{C.DATASET_FILE} not found. Run `uv run doodle-download` first.")
    d = np.load(C.DATASET_FILE)
    return {k: d[k] for k in d.files} | {"categories": [str(c) for c in d["categories"]]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--delete-raw", action="store_true", help="delete the big per-category files afterwards")
    args = p.parse_args()
    print(f"Downloading {len(C.CATEGORIES)} categories (about 50-150 MB each)...")
    for name in C.CATEGORIES:
        download_category(name)
    print("Building subset...")
    build_subset(C.CATEGORIES, C.N_PER_CLASS, keep_raw=not args.delete_raw)


if __name__ == "__main__":
    main()
