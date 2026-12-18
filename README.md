# Doodle Recognizer

Draw a quick sketch in the browser and a neural network guesses what it is while you draw.
Models are trained in PyTorch on 20 categories of Google's **Quick, Draw!** dataset, and the
project compares a fully connected network with two convolutional networks.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). From a checkout of this repo:

```bash
uv sync                                          # install dependencies into .venv
uv run doodle-download                           # download data (~2 GB raw; add --delete-raw to free space afterwards)
uv run doodle-train --model deep_cnn --augment   # train the best model (a few minutes on a GPU)
uv run doodle-app                                # open the web app at http://127.0.0.1:7860
```

## All commands

| Command | What it does |
|---|---|
| `uv run doodle-download` | Downloads the 20 category files and saves a 12,000-per-class subset to `data/quickdraw_subset.npz` (10k train / 1k val / 1k test per class) |
| `uv run doodle-train --model mlp` | Trains one model. Options: `--model {mlp,small_cnn,deep_cnn}`, `--augment`, `--epochs`, `--per-class N`, `--run-name` |
| `uv run doodle-eval --run deep_cnn_aug` | Confusion matrix, mistakes grid and per-class accuracy for a run |
| `uv run doodle-experiments models` | Experiment 1: MLP vs small CNN vs deep CNN (with and without augmentation) |
| `uv run doodle-experiments datasize` | Experiment 2: deep CNN with 250 to 10,000 training images per class |
| `uv run doodle-experiments plot` | Redraws the summary plots from `runs/results.csv` |
| `uv run doodle-app` | Web app: draw, see the top-5 guesses and the 28x28 image the model sees, save labelled drawings |
| `uv run doodle-eval-mine` | Tests every trained model on your own saved drawings |
| `uv run pytest` | Tests for the canvas preprocessing |

Add `--epochs 2` to any training command for a quick check that everything works.

## Project layout

```
src/doodle/
  config.py       categories, split sizes, paths
  data.py         download + build the train/val/test subset
  models.py       MLP, SmallCNN, DeepCNN
  train.py        training loop (Adam, one-cycle LR, optional augmentation, best-val checkpoint)
  evaluate.py     confusion matrix, mistakes, per-class accuracy
  experiments.py  the two experiments + summary plots
  preprocess.py   canvas drawing -> 28x28 Quick, Draw!-style image
  app.py          Gradio web app
  my_doodles.py   evaluate on your own hand-labelled drawings
tests/            tests for preprocess.py
runs/             trained models, metrics and plots (created by the scripts, not in git)
data/my_doodles/  your hand-labelled drawings (kept in git)
```

## Models

| Model | Idea |
|---|---|
| `mlp` | Flattens the 28x28 image into 784 numbers; 2 hidden layers. Baseline with no notion of neighbouring pixels. |
| `small_cnn` | 2 conv layers + max pooling + 1 hidden layer (like the HW1 CNN). |
| `deep_cnn` | 3 blocks of (conv, batch norm, ReLU) x2 + max pooling, then dropout and 2 fully connected layers. |

`--augment` applies a random rotation (up to 15 degrees), shift (up to 12%) and zoom (0.85 to 1.1) to every training batch.

## Running on Google Colab

If you don't have a GPU, use Colab (Runtime -> Change runtime type -> GPU):

```python
!git clone https://github.com/<your-username>/doodle-recognizer.git
%cd doodle-recognizer
!pip install -q -e .
!doodle-download --delete-raw
!doodle-experiments models
!doodle-experiments datasize
```

Then download the `runs/` folder to run the app on your laptop (`uv run doodle-app`).

## Data

Quick, Draw! dataset by Google Creative Lab, licensed CC BY 4.0:
https://github.com/googlecreativelab/quickdraw-dataset
We use the preprocessed 28x28 grayscale bitmaps (`numpy_bitmap/<category>.npy`).
