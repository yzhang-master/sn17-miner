"""Measured comparison of the model with the photo: no model calls, numpy and Pillow only.

The object is cut out of the photo (plain backgrounds only; anything else is skipped) and out of renders of
the model on a magenta background. One grid render from FIT_CAMERAS finds the camera that best matches the
photo. From that camera the two outlines are aligned (same centre, same area) and compared: outline match,
height/width ratio, widths and heights by band, and colour by region. The result is a short text for the
rewriter and a three-panel image: the photo, the model from that camera, and the two outlines overlaid.

Validators replay the miner with recorded model replies, so every request must come out byte for byte the
same on any machine. Everything here therefore uses integer arithmetic on fixed sizes (no float reductions,
square roots or float resampling of masks).
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from renderer_client import RenderOptions

WORK = 256  # longest side of the photo while measuring
BORDER = 3  # rows/columns of the photo's edge that sample the background
BORDER_NOISE = 20 * 20  # squared RGB distance: an edge pixel this far from the background is "not background"
BORDER_NOISY_SHARE = 10  # % of noisy edge pixels above which the background is not plain enough to measure
OBJECT = 36 * 36  # squared RGB distance from the background that counts as object
SHADOW_DROP = 100  # a soft shadow darkens the background by fewer luma levels than this...
SHADOW_HUE = 14  # ...keeps its hue (the R-G and B-G differences change by less than this)...
SMOOTH = 56  # ...and is smooth (gradient below this)
EDGE = 60  # gradient above which a pixel is an edge of the object (finds light objects on light backgrounds)
EDGE_BAND = 2  # pixels the blurred gradient spreads beyond the object's true edge; trimmed after filling
CLOSE = 2  # pixels: gaps this small are closed before enclosed holes are filled
KEY = (255, 0, 255)  # render background (magenta), far from almost every object colour
KEY_DISTANCE = 120 * 120
MIN_PART = 2  # % of the largest part below which a separate speck is dropped
MAX_PIECES = 4  # a photo cut-out in more pieces than this is unreliable (white on white): no measurement
CANVAS = 192  # aligned comparison frame
SCALE = 56  # the outline's area becomes SCALE**2 canvas pixels
BANDS = 5
REGIONS = 3  # colour regions per side
MIN_REGION = 30  # pixels a colour region needs on both sides

AZIMUTHS = (-40, -20, 0, 20, 40)  # degrees; positive turns the camera toward the model's +X side
ELEVATIONS = (0, 15, 30)  # degrees above the front
FIT_CAMERAS = RenderOptions(
    thetas=tuple(float(a) for _ in ELEVATIONS for a in AZIMUTHS),
    phis=tuple(float(-e) for e in ELEVATIONS for _ in AZIMUTHS),
    img_size=256, gap=0, bg_color="ff00ff", lighting="neutral",
)  # fmt: skip


@dataclass(frozen=True)
class Outline:
    mask: np.ndarray  # bool, H x W
    rgb: np.ndarray  # uint8, H x W x 3


@dataclass(frozen=True)
class Measurement:
    azimuth: int
    elevation: int
    match: int  # outline match at the fitted camera, per mille (intersection over union)
    text: str
    image: bytes  # PNG: photo | model from the fitted camera | outlines overlaid


def _rgb(png: bytes, longest: int | None = None) -> np.ndarray:
    picture = Image.open(io.BytesIO(png)).convert("RGB")
    if longest is not None and max(picture.size) != longest:
        w, h = picture.size
        size = (longest, max(1, h * longest // w)) if w >= h else (max(1, w * longest // h), longest)
        picture = picture.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(picture, dtype=np.uint8)


def _distance2(rgb: np.ndarray, colour: tuple[int, int, int] | np.ndarray) -> np.ndarray:
    diff = rgb.astype(np.int32) - np.asarray(colour, dtype=np.int32)
    return (diff * diff).sum(axis=-1)


def _runs(mask: np.ndarray) -> tuple[list[tuple[int, int, int]], list[int]]:
    """Connected parts (4-neighbour) as row runs (y, start, end) and each run's part id (its smallest run index)."""
    runs: list[tuple[int, int, int]] = []
    parent: list[int] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous: list[int] = []
    for y in range(mask.shape[0]):
        padded = np.concatenate(([False], mask[y], [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1]).tolist()
        current = []
        for start, end in zip(edges[0::2], edges[1::2]):
            index = len(runs)
            runs.append((y, start, end))
            parent.append(index)
            for other in previous:
                _, s, e = runs[other]
                if s < end and start < e:
                    a, b = find(index), find(other)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
            current.append(index)
        previous = current
    return runs, [find(i) for i in range(len(runs))]


def _parts(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Drop specks: keep connected parts with at least MIN_PART % of the largest part's area. Returns the mask
    and the number of parts kept."""
    runs, part = _runs(mask)
    area: dict[int, int] = {}
    for (_, s, e), p in zip(runs, part):
        area[p] = area.get(p, 0) + e - s
    if not area:
        return mask, 0
    largest = max(area.values())
    keep = {p for p, a in area.items() if a * 100 >= largest * MIN_PART}
    out = np.zeros_like(mask)
    for (y, s, e), p in zip(runs, part):
        if p in keep:
            out[y, s:e] = True
    return out, len(keep)


def _fill(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes: background parts that do not reach the image's edge."""
    h, w = mask.shape
    runs, part = _runs(~mask)
    open_parts = {p for (y, s, e), p in zip(runs, part) if y in (0, h - 1) or s == 0 or e == w}
    out = mask.copy()
    for (y, s, e), p in zip(runs, part):
        if p not in open_parts:
            out[y, s:e] = True
    return out


def _shift(mask: np.ndarray, dy: int, dx: int, outside: bool) -> np.ndarray:
    h, w = mask.shape
    out = np.full_like(mask, outside)
    out[max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = mask[max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)]
    return out


def _grow(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= _shift(mask, dy, dx, False)
    return out


def _shrink(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out &= _shift(mask, dy, dx, True)
    return out


def _close(mask: np.ndarray, r: int) -> np.ndarray:
    return _shrink(_grow(mask, r), r)


def _luma(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.int32)
    return (c[..., 0] * 299 + c[..., 1] * 587 + c[..., 2] * 114) // 1000


def _gradient(luma: np.ndarray) -> np.ndarray:
    """|Sobel x| + |Sobel y| of the 3x3-box-blurred luma, in integers."""
    h, w = luma.shape
    p = np.pad(luma, 1, mode="edge")
    blur = sum(p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) // 9
    q = np.pad(blur, 1, mode="edge")
    gx = (q[:h, 2:] + 2 * q[1 : h + 1, 2:] + q[2:, 2:]) - (q[:h, :w] + 2 * q[1 : h + 1, :w] + q[2:, :w])
    gy = (q[2:, :w] + 2 * q[2:, 1 : w + 1] + q[2:, 2:]) - (q[:h, :w] + 2 * q[:h, 1 : w + 1] + q[:h, 2:])
    return np.abs(gx) + np.abs(gy)


def photo_outline(photo: bytes) -> Outline | None:
    """The object in the photo, or None when the background is not plain enough to cut it out reliably."""
    rgb = _rgb(photo, WORK)
    h, w, _ = rgb.shape
    edge = np.concatenate([rgb[:BORDER].reshape(-1, 3), rgb[-BORDER:].reshape(-1, 3),
                           rgb[:, :BORDER].reshape(-1, 3), rgb[:, -BORDER:].reshape(-1, 3)])  # fmt: skip
    background = np.sort(edge, axis=0)[len(edge) // 2]  # per-channel median, an exact integer
    noisy = int((_distance2(edge, background) > BORDER_NOISE).sum())
    if noisy * 100 > len(edge) * BORDER_NOISY_SHARE:
        return None
    luma = _luma(rgb)
    gradient = _gradient(luma)
    c, b = rgb.astype(np.int32), background.astype(np.int32)
    hue_shift = np.abs((c[..., 0] - c[..., 1]) - (b[0] - b[1])) + np.abs((c[..., 2] - c[..., 1]) - (b[2] - b[1]))
    drop = int(_luma(background[None, None, :])[0, 0]) - luma
    shadow = (drop > 0) & (drop < SHADOW_DROP) & (hue_shift < SHADOW_HUE) & (gradient < SMOOTH)
    colour = (_distance2(rgb, background) > OBJECT) & ~shadow
    filled = _fill(_close(colour | (gradient > EDGE), CLOSE))
    mask, pieces = _parts(_shrink(filled, EDGE_BAND) | (colour & filled))
    share = int(mask.sum()) * 1000 // (h * w)
    if share < 5 or share > 900 or pieces > MAX_PIECES:
        return None
    return Outline(mask, rgb)


def render_outlines(grid: bytes, views: int) -> list[Outline]:
    """The model's outline in each tile of a grid render on the KEY background (row by row)."""
    rgb = _rgb(grid)
    columns = math.isqrt(views - 1) + 1
    tile = rgb.shape[1] // columns
    out = []
    for k in range(views):
        y, x = (k // columns) * tile, (k % columns) * tile
        part = rgb[y : y + tile, x : x + tile]
        out.append(Outline(_parts(_fill(_distance2(part, KEY) > KEY_DISTANCE))[0], part))
    return out


def _aligned(outline: Outline) -> tuple[np.ndarray, np.ndarray] | None:
    """The outline and its colours resampled onto the CANVAS, centred on its centroid, area SCALE**2."""
    ys, xs = np.nonzero(outline.mask)
    area = len(xs)
    if area < 20:
        return None
    cy, cx = int(ys.sum()) // area, int(xs.sum()) // area
    radius = math.isqrt(area)
    steps = (np.arange(CANVAS, dtype=np.int64) - CANVAS // 2) * radius // SCALE
    h, w = outline.mask.shape
    sy, sx = cy + steps, cx + steps
    inside = ((sy >= 0) & (sy < h))[:, None] & ((sx >= 0) & (sx < w))[None, :]
    sy, sx = np.clip(sy, 0, h - 1), np.clip(sx, 0, w - 1)
    mask = outline.mask[sy[:, None], sx[None, :]] & inside
    rgb = outline.rgb[sy[:, None], sx[None, :]]
    return mask, rgb


def _permille(part: int, whole: int) -> int:
    return part * 1000 // whole if whole else 0


def _ratio(a: int, b: int) -> str:
    """a / b with two decimals, from integers."""
    hundredths = (200 * a + b) // (2 * b) if b else 0
    return f"{hundredths // 100}.{hundredths % 100:02d}"


def _extent(mask: np.ndarray, axis: int) -> int:
    return int(mask.any(axis=axis).sum())


def _bands(photo: np.ndarray, ours: np.ndarray, axis: int) -> list[int | None]:
    """For BANDS slices along the photo's extent (rows when axis=0), our extent across the slice as % of the photo's."""
    rows = np.flatnonzero(photo.any(axis=1 - axis))
    lo, hi = int(rows[0]), int(rows[-1]) + 1
    out: list[int | None] = []
    for k in range(BANDS):
        a, b = lo + (hi - lo) * k // BANDS, lo + (hi - lo) * (k + 1) // BANDS
        if b <= a:
            out.append(None)
            continue
        sl = (slice(a, b), slice(None)) if axis == 0 else (slice(None), slice(a, b))
        p, o = _extent(photo[sl], axis), _extent(ours[sl], axis)
        out.append((200 * o + p) // (2 * p) if p else None)
    return out


def _hex(rgb: np.ndarray, mask: np.ndarray) -> str:
    count = int(mask.sum())
    total = rgb[mask].astype(np.int64).sum(axis=0)
    r, g, b = ((int(c) * 2 + count) // (2 * count) for c in total)
    return f"#{r:02x}{g:02x}{b:02x}"


def _regions(photo: tuple[np.ndarray, np.ndarray], ours: tuple[np.ndarray, np.ndarray]) -> list[str]:
    pmask, prgb = photo
    omask, orgb = ours
    both = pmask & omask
    rows, cols = np.flatnonzero(pmask.any(axis=1)), np.flatnonzero(pmask.any(axis=0))
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    names = (("top", "middle", "bottom"), ("left", "centre", "right"))
    out = []
    for i in range(REGIONS):
        for j in range(REGIONS):
            a, b = y0 + (y1 - y0) * i // REGIONS, y0 + (y1 - y0) * (i + 1) // REGIONS
            c, d = x0 + (x1 - x0) * j // REGIONS, x0 + (x1 - x0) * (j + 1) // REGIONS
            cell = np.zeros_like(both)
            cell[a:b, c:d] = True
            shared = both & cell
            if int(shared.sum()) < MIN_REGION:
                continue
            label = "centre" if (i, j) == (1, 1) else f"{names[0][i]}-{names[1][j]}"
            out.append(f"{label} {_hex(prgb, shared)} -> {_hex(orgb, shared)}")
    return out


def _overlay(photo: tuple[np.ndarray, np.ndarray], ours: tuple[np.ndarray, np.ndarray]) -> bytes:
    pmask, prgb = photo
    omask, orgb = ours
    white = np.full((CANVAS, CANVAS, 3), 255, dtype=np.uint8)
    left = np.where(pmask[..., None], prgb, white)
    middle = np.where(omask[..., None], orgb, white)
    right = white.copy()
    right[pmask & omask] = (190, 190, 190)
    right[pmask & ~omask] = (225, 45, 45)
    right[~pmask & omask] = (45, 90, 225)
    sheet = np.concatenate([left, np.zeros((CANVAS, 2, 3), np.uint8), middle, np.zeros((CANVAS, 2, 3), np.uint8), right], axis=1)
    picture = Image.fromarray(sheet).resize((sheet.shape[1] * 2, CANVAS * 2), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return buffer.getvalue()


def _match(a: np.ndarray, b: np.ndarray) -> int:
    return _permille(int((a & b).sum()), int((a | b).sum()))


def _describe_camera(azimuth: int, elevation: int) -> str:
    turn = "straight at the front" if azimuth == 0 else f"turned {abs(azimuth)} degrees toward the model's {'+X' if azimuth > 0 else '-X'} side"
    rise = "level with the object" if elevation == 0 else f"{elevation} degrees above"
    return f"{rise}, {turn}"


def compare(photo: Outline, grid: bytes) -> Measurement | None:
    """Fit the photo's camera among FIT_CAMERAS (a grid render on the KEY background) and compare there."""
    target = _aligned(photo)
    if target is None:
        return None
    cameras = [(a, e) for e in ELEVATIONS for a in AZIMUTHS]
    best: tuple[int, int, tuple[np.ndarray, np.ndarray]] | None = None
    for index, outline in enumerate(render_outlines(grid, len(cameras))):
        aligned = _aligned(outline)
        if aligned is None:
            continue
        score = _match(target[0], aligned[0])
        if best is None or score > best[0]:
            best = (score, index, aligned)
    if best is None:
        return None
    score, index, ours = best
    azimuth, elevation = cameras[index]
    pmask, omask = target[0], ours[0]
    ph, pw = _extent(pmask, 1), _extent(pmask, 0)
    oh, ow = _extent(omask, 1), _extent(omask, 0)
    missing = _permille(int((pmask & ~omask).sum()), int(pmask.sum())) // 10
    extra = _permille(int((omask & ~pmask).sum()), int(pmask.sum())) // 10
    widths = ", ".join("-" if v is None else f"{v}%" for v in _bands(pmask, omask, 0))
    heights = ", ".join("-" if v is None else f"{v}%" for v in _bands(pmask, omask, 1))
    lines = [
        "Measured comparison with the photo (computed from pixels, not an opinion):",
        f"- The photo's camera matches a camera {_describe_camera(azimuth, elevation)}; outline match there "
        f"{score // 10}% (100% = identical outline).",
        "- Image after the gray grid, three panels: the photo; your model from that camera at the same size; both "
        "outlines overlaid (red = in the photo but missing from yours, blue = yours but not in the photo, gray = both).",
        f"- Height/width: photo {_ratio(ph, pw)}, yours {_ratio(oh, ow)}.",
        f"- {missing}% of the photo's outline is missing from yours; yours adds {extra}% outside it.",
        f"- Width at five heights, top to bottom, yours as % of the photo's: {widths}.",
        f"- Height at five positions, left to right, yours as % of the photo's: {heights}.",
    ]
    regions = _regions(target, ours)
    if regions:
        lines.append("- Average colour by region, photo -> yours: " + "; ".join(regions) + ".")
    lines.append("Fix the largest measured differences first; ignore differences under about 5%. Lighting differs "
                 "between the photo and the renders, so compare hue and saturation more than brightness.")
    return Measurement(azimuth, elevation, score, "\n".join(lines), _overlay(target, ours))
