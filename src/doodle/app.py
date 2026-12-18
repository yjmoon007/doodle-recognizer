"""Web app: draw a doodle and see what each trained model thinks it is.

Run:  uv run doodle-app      (then open the link it prints, usually http://127.0.0.1:7860)
"""
import time

import gradio as gr
import numpy as np
import torch

from . import config as C
from .preprocess import canvas_to_quickdraw, sketchpad_to_array
from .train import get_device, load_run, predict

DEVICE = get_device()


def available_runs():
    if not C.RUNS_DIR.exists():
        return []
    return sorted(p.name for p in C.RUNS_DIR.iterdir() if (p / "model.pt").exists())


_cache = {}


def get_model(run):
    if run not in _cache:
        _cache[run] = load_run(C.RUNS_DIR / run, DEVICE)
    return _cache[run]


def classify(sketch, run):
    img = canvas_to_quickdraw(sketchpad_to_array(sketch)) if sketch is not None else None
    if img is None or not run:
        return {}, None
    model, cats = get_model(run)
    x = torch.from_numpy(img.astype(np.float32) / 255.0)[None, None]
    probs = predict(model, x, DEVICE)[0].numpy()
    preview = np.kron(255 - img, np.ones((8, 8), dtype=np.uint8))  # enlarged, dark on light for display
    return {cats[i]: float(probs[i]) for i in np.argsort(probs)[::-1][:5]}, preview


def save_doodle(sketch, label):
    """Save the current drawing (already converted to 28x28) to data/my_doodles/ for the hand-labelled test set."""
    img = canvas_to_quickdraw(sketchpad_to_array(sketch)) if sketch is not None else None
    if img is None:
        return "Nothing to save: the canvas is empty."
    if not label:
        return "Pick the correct label first."
    C.MY_DOODLES_DIR.mkdir(parents=True, exist_ok=True)
    path = C.MY_DOODLES_DIR / f"{label}_{int(time.time() * 1000)}.npy"
    np.save(path, img)
    n = len(list(C.MY_DOODLES_DIR.glob("*.npy")))
    return f"Saved as {path.name} ({n} doodles in your test set so far)."


def result_images():
    names = ["model_comparison.png", "data_size.png"]
    imgs = [str(C.RUNS_DIR / n) for n in names if (C.RUNS_DIR / n).exists()]
    for run in available_runs():
        p = C.RUNS_DIR / run / "confusion_matrix.png"
        if p.exists():
            imgs.append(str(p))
    return imgs


def build_ui():
    runs = available_runs()
    if not runs:
        raise SystemExit("No trained models in runs/. Train one first, e.g. `uv run doodle-train --model deep_cnn --augment`.")
    default = "deep_cnn_aug" if "deep_cnn_aug" in runs else runs[-1]

    with gr.Blocks(title="Doodle Recognizer") as demo:
        gr.Markdown(
            "# Doodle Recognizer\n"
            f"Draw one of these and the model guesses as you draw: **{', '.join(C.CATEGORIES)}**."
        )
        with gr.Tab("Draw"):
            with gr.Row():
                with gr.Column(scale=3):
                    sketch = gr.Sketchpad(
                        type="numpy", image_mode="RGBA",
                        brush=gr.Brush(default_size=12, colors=["#000000"], color_mode="fixed"),
                        label="Draw here",
                    )
                    run = gr.Dropdown(runs, value=default, label="Model")
                with gr.Column(scale=2):
                    label = gr.Label(num_top_classes=5, label="Top guesses")
                    preview = gr.Image(label="What the model sees (28 x 28)", height=224, width=224)
            with gr.Accordion("Add this drawing to my hand-labelled test set", open=False):
                with gr.Row():
                    true_label = gr.Dropdown(C.CATEGORIES, label="What did you actually draw?")
                    save_btn = gr.Button("Save drawing")
                status = gr.Markdown()

            sketch.change(classify, [sketch, run], [label, preview])
            run.change(classify, [sketch, run], [label, preview])
            save_btn.click(save_doodle, [sketch, true_label], status)

        with gr.Tab("Results"):
            gr.Markdown("Plots made by `doodle-experiments` and `doodle-eval`.")
            gr.Gallery(value=result_images(), columns=2, height="auto")
    return demo


def main():
    build_ui().launch()


if __name__ == "__main__":
    main()
