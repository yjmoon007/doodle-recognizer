import numpy as np

from doodle.preprocess import canvas_to_quickdraw, sketchpad_to_array


def draw_square_rgba(size=400, x0=50, y0=80, side=120, thick=10):
    """Black square outline on a transparent canvas, off-centre (like a real drawing)."""
    img = np.zeros((size, size, 4), dtype=np.uint8)
    for y in range(y0, y0 + side):
        for x in range(x0, x0 + side):
            if min(y - y0, x - x0, y0 + side - 1 - y, x0 + side - 1 - x) < thick:
                img[y, x] = (0, 0, 0, 255)
    return img


def test_empty_canvas_returns_none():
    assert canvas_to_quickdraw(np.zeros((400, 400, 4), dtype=np.uint8)) is None
    assert canvas_to_quickdraw(np.full((400, 400, 3), 255, dtype=np.uint8)) is None


def test_output_shape_range_and_centering():
    out = canvas_to_quickdraw(draw_square_rgba())
    assert out.shape == (28, 28) and out.dtype == np.uint8
    assert out.max() == 255 and out[0].max() == 0          # bright ink, empty border
    ys, xs = np.where(out > 30)
    assert abs(ys.mean() - 13.5) < 1.5 and abs(xs.mean() - 13.5) < 1.5   # centred
    assert xs.max() - xs.min() >= 20                       # fills the frame


def test_white_background_rgb_matches_transparent_rgba():
    rgba = draw_square_rgba()
    rgb = np.full((400, 400, 3), 255, dtype=np.uint8)
    rgb[rgba[..., 3] > 0] = 0
    a, b = canvas_to_quickdraw(rgba), canvas_to_quickdraw(rgb)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_sketchpad_dict_format():
    img = draw_square_rgba()
    assert sketchpad_to_array({"composite": img, "layers": [], "background": None}).shape == img.shape
    assert sketchpad_to_array(None) is None
