"""Turn a drawing from the web canvas into a 28x28 image that looks like the Quick, Draw! training data.

This step matters a lot: the model only knows doodles that are white-on-black, centred and
scaled to fill the frame. A raw canvas image (black ink on white, any size, anywhere on
the canvas) would get poor predictions even from a good model.

Only numpy and Pillow are used here, so it can be tested without PyTorch.
"""
import numpy as np
from PIL import Image, ImageFilter


def to_ink(img) -> np.ndarray:
    """Any canvas image -> float array (H, W) where 0 = background and 255 = ink."""
    a = np.asarray(img)
    if a.ndim == 2:  # grayscale, dark ink on light background
        return 255.0 - a.astype(np.float32)
    rgb = a[..., :3].astype(np.float32).mean(axis=2)
    darkness = 255.0 - rgb
    if a.shape[2] == 4:  # RGBA: transparent background counts as no ink
        return darkness * (a[..., 3].astype(np.float32) / 255.0)
    return darkness


def canvas_to_quickdraw(img, size=28, margin=2, thicken=True):
    """Returns (size, size) uint8 array, or None if the canvas is empty.

    Steps: find the ink -> crop to the drawing -> pad to a square (keeping it centred)
    -> resize so the drawing fills the frame minus a small margin.
    """
    if img is None or np.asarray(img).ndim not in (2, 3):
        return None   
    ink = to_ink(img)
    ys, xs = np.where(ink > 30)
    if len(xs) == 0:
        return None
    crop = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    h, w = crop.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.float32)
    square[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = crop

    pil = Image.fromarray(np.clip(square, 0, 255).astype(np.uint8))
    if thicken and side > 4 * size:  # thin canvas strokes almost vanish when shrunk; thicken them first
        pil = pil.filter(ImageFilter.MaxFilter(max(3, (side // (4 * size)) | 1)))
    inner = size - 2 * margin
    pil = pil.resize((inner, inner), Image.LANCZOS)
    out = np.zeros((size, size), dtype=np.uint8)
    out[margin : margin + inner, margin : margin + inner] = np.asarray(pil)
    # stretch contrast so the strongest stroke is fully white, like the training data
    if out.max() > 0:
        out = (out.astype(np.float32) * (255.0 / out.max())).astype(np.uint8)
    return out


def sketchpad_to_array(value):
    """Gradio's Sketchpad returns either an array or a dict with a 'composite' image."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("composite")
    if value is None:
        return None
    return np.asarray(value)
