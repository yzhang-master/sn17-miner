"""Measured comparison with the photo, on synthetic images (no renderer, no model calls)."""

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from miner import measure  # noqa: E402


def _png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array.astype(np.uint8)).save(buffer, "PNG")
    return buffer.getvalue()


def photo(width: int, height: int, size: int = 512, background=(214, 214, 216), colour=(180, 40, 40)) -> bytes:
    img = np.zeros((size, size, 3), np.uint8) + np.array(background, np.uint8)
    y0, x0 = (size - height) // 2, (size - width) // 2
    img[y0 : y0 + height, x0 : x0 + width] = colour
    return _png(img)


def grid(boxes: list[tuple[int, int]], tile: int = 256) -> bytes:
    """15 tiles on the magenta key, 4 per row, each with a box of the given (width, height)."""
    sheet = np.zeros((4 * tile, 4 * tile, 3), np.uint8)
    for k, (w, h) in enumerate(boxes):
        y, x = (k // 4) * tile, (k % 4) * tile
        sheet[y : y + tile, x : x + tile] = measure.KEY
        cy, cx = y + tile // 2, x + tile // 2
        sheet[cy - h // 2 : cy + h // 2, cx - w // 2 : cx + w // 2] = (120, 130, 140)
    return _png(sheet)


def test_photo_outline_cuts_out_the_object():
    outline = measure.photo_outline(photo(200, 100))
    assert outline is not None
    ys, xs = np.nonzero(outline.mask)
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    assert abs(w - 100) <= 3 and abs(h - 50) <= 3  # 512 -> 256 working size


def test_noisy_background_is_skipped():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)
    assert measure.photo_outline(_png(img)) is None


def test_fit_picks_the_matching_camera_and_reports_proportions():
    target = measure.photo_outline(photo(240, 120))  # 2:1
    boxes = [(80, 160)] * 15
    boxes[7] = (160, 80)  # the only 2:1 tile: azimuth AZIMUTHS[2], elevation ELEVATIONS[1]
    result = measure.compare(target, grid(boxes))
    assert result is not None
    assert (result.azimuth, result.elevation) == (measure.AZIMUTHS[2], measure.ELEVATIONS[1])
    assert result.match >= 900
    assert "Height/width: photo 0.50, yours 0.50" in result.text
    assert result.image.startswith(b"\x89PNG")


def test_measurement_is_byte_for_byte_repeatable():
    target = measure.photo_outline(photo(240, 120))
    boxes = [(100 + 5 * k, 70 + 3 * k) for k in range(15)]
    a, b = measure.compare(target, grid(boxes)), measure.compare(target, grid(boxes))
    assert a.text == b.text and a.image == b.image and a.match == b.match


def test_too_narrow_model_shows_in_the_width_bands():
    target = measure.photo_outline(photo(240, 120))
    result = measure.compare(target, grid([(110, 80)] * 15))  # 1.4:1 instead of 2:1
    widths = next(line for line in result.text.splitlines() if line.startswith("- Width at five heights"))
    values = [int(v.rstrip("%.")) for v in widths.split(": ")[1].split(", ")]
    assert all(v < 95 for v in values)
