"""Shared settings: which categories to use and where files live."""
from pathlib import Path

# 20 categories: some easy, some likely to be confused (cat/dog, sun/flower, cup/clock).
CATEGORIES = [
    "cat", "dog", "car", "apple", "banana",
    "house", "tree", "sun", "star", "fish",
    "bicycle", "airplane", "clock", "cup", "guitar",
    "umbrella", "pizza", "flower", "face", "bird",
]

# Per class: how many drawings we keep, and how they are split.
N_TRAIN = 10_000
N_VAL = 1_000
N_TEST = 1_000
N_PER_CLASS = N_TRAIN + N_VAL + N_TEST

SEED = 42

ROOT = Path.cwd()
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DATASET_FILE = DATA_DIR / "quickdraw_subset.npz"
MY_DOODLES_DIR = DATA_DIR / "my_doodles"
RUNS_DIR = ROOT / "runs"

URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
