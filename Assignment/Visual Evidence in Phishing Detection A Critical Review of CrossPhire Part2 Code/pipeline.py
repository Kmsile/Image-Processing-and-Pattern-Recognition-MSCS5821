"""Text-region recovery pipeline for webpage screenshots.

DIP & Pattern Recognition assignment, Part 2 (Option A).

Stages
  1. Acquisition         load the RGB screenshot (Phish360: 1280x960 PNG)
  2. Preparation         luminance grayscale, optional bicubic upscaling
  3. Transformation      Sauvola adaptive binarisation computed with integral
                         images, run on the image AND on its negative
  4. Feature extraction  morphological closing, connected components,
                         region descriptors (height, aspect, stroke fill, pieces)
  5. Decision            rule-based text / non-text classification,
                         merging of the two polarity passes
  6. Output              text boxes, polarity and stroke mask
  7. Recognition         optional: each box cropped, made dark-on-light, bicubic x3,
                         read by the Tesseract command-line program (--psm 7)

Only numpy, scipy and Pillow are required; recognition also needs Tesseract.

Usage:  python pipeline.py <screenshot.png> [overlay_out.png]
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

LUMA = np.array([0.299, 0.587, 0.114])  # ITU-R BT.601 luminance weights
EIGHT = np.ones((3, 3), dtype=bool)     # 8-connectivity


@dataclass
class Params:
    """Pipeline settings. Sizes are in ORIGINAL screenshot pixels and are
    multiplied by `scale` internally, so changing the scale keeps the same
    physical meaning."""
    scale: float = 1.0              # page-level bicubic upscaling (ablation: 2.0)
    binarizer: str = "sauvola"      # "sauvola" (proposed) or "otsu" (baseline)
    both_polarities: bool = True    # also process the negative image
    window: int = 15                # Sauvola window side
    k: float = 0.2                  # Sauvola sensitivity
    R: float = 128.0                # dynamic range of the std for 8-bit data
    min_contrast: float = 12.0      # minimum m - I (grey levels) for a Sauvola ink pixel
    remove_lines: bool = True       # morphological line removal before closing
    line_len: int = 30              # opening length that isolates rules/borders
    close_h: int = 1                # closing structuring element: rows
    close_w: int = 7                #                              cols
    min_h: float = 7.0              # accepted text-line height (pixels)
    max_h: float = 48.0
    min_aspect: float = 1.5         # width / height
    min_fill: float = 0.08          # stroke pixels / bounding-box area
    max_fill: float = 0.75
    min_pieces: int = 2             # stroke components inside one region
    max_dominance: float = 0.6      # largest single piece's box / region box (frames ~1)
    max_stroke: float = 0.45        # thickest stroke (2 x max distance transform) / line height


@dataclass
class Region:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in original pixels (end exclusive)
    polarity: str                   # "dark-on-light", "light-on-dark" or "both"
    height: float
    aspect: float
    fill: float
    pieces: int


@dataclass
class Result:
    regions: list[Region]
    timings: dict[str, float]
    text_mask: np.ndarray | None = None   # recovered stroke pixels, original resolution
    stages: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def boxes(self) -> list[tuple[int, int, int, int]]:
        return [r.box for r in self.regions]


# ---------------------------------------------------------------- stage 1-2
def load_rgb(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Y = 0.299 R + 0.587 G + 0.114 B."""
    return rgb @ LUMA


def upscale(gray: np.ndarray, s: float) -> np.ndarray:
    """Bicubic interpolation (cubic convolution kernel, a = -0.5)."""
    if s == 1:
        return gray
    h, w = gray.shape
    img = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    out = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return np.asarray(out, dtype=np.float64)


# ---------------------------------------------------------------- stage 3
def integral_image(img: np.ndarray) -> np.ndarray:
    """Summed-area table with a zero first row/col: S[y, x] = sum(img[:y, :x])."""
    S = np.zeros((img.shape[0] + 1, img.shape[1] + 1))
    S[1:, 1:] = img.cumsum(axis=0).cumsum(axis=1)
    return S


def window_sums(S: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum of the (2r+1)x(2r+1) window around every pixel using four look-ups
    per pixel (O(1) regardless of r). Windows are clipped at the borders;
    the number of pixels in each clipped window is returned as well."""
    H, W = S.shape[0] - 1, S.shape[1] - 1
    y, x = np.arange(H), np.arange(W)
    y0, y1 = np.clip(y - r, 0, H), np.clip(y + r + 1, 0, H)
    x0, x1 = np.clip(x - r, 0, W), np.clip(x + r + 1, 0, W)
    total = (S[np.ix_(y1, x1)] - S[np.ix_(y0, x1)]
             - S[np.ix_(y1, x0)] + S[np.ix_(y0, x0)])
    count = np.outer(y1 - y0, x1 - x0)
    return total, count


def local_stats(gray: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Local mean m and standard deviation s over a window x window
    neighbourhood, from integral images of I and I^2:
    s^2 = E[I^2] - (E[I])^2."""
    r = window // 2
    s1, n = window_sums(integral_image(gray), r)
    s2, _ = window_sums(integral_image(gray * gray), r)
    mean = s1 / n
    return mean, np.sqrt(np.maximum(s2 / n - mean * mean, 0.0))


def sauvola_threshold(gray: np.ndarray, window: int, k: float, R: float) -> np.ndarray:
    """T(x,y) = m(x,y) * (1 + k * (s(x,y)/R - 1))."""
    mean, std = local_stats(gray, window)
    return mean * (1.0 + k * (std / R - 1.0))


def otsu_threshold(gray: np.ndarray) -> float:
    """Global threshold maximising the between-class variance
    sigma_B^2(t) = (mu_T * omega(t) - mu(t))^2 / (omega(t) * (1 - omega(t)))."""
    hist = np.bincount(np.clip(gray, 0, 255).astype(np.uint8).ravel(), minlength=256)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = (mu[-1] * omega - mu) ** 2 / (omega * (1.0 - omega))
    return float(np.nanargmax(sigma_b2))


def binarize(gray: np.ndarray, p: Params, s: float) -> np.ndarray:
    """Foreground (ink) = pixels darker than the threshold.

    Sauvola's threshold is multiplicative in m, so on a near-black background
    (which every light-on-dark region becomes in the negative pass) T -> 0 and
    one or two grey levels of quantisation noise already cross it. A minimum
    absolute contrast m - I >= delta removes that noise without touching real
    strokes, whose contrast is tens of grey levels."""
    if p.binarizer == "otsu":
        return gray < otsu_threshold(gray)
    window = int(round(p.window * s)) | 1  # odd window
    mean, std = local_stats(gray, window)
    T = mean * (1.0 + p.k * (std / p.R - 1.0))
    return (gray < T) & (mean - gray >= p.min_contrast)


# ---------------------------------------------------------------- stage 4-5
# Binary morphology with rectangular structuring elements. A rectangle is
# separable (a row segment followed by a column segment), and scipy's 1-D
# min/max filters cost O(1) amortised per pixel, so the cost does not grow
# with the length of the structuring element.
def _odd(v: float) -> int:
    return max(1, int(round(v)) | 1)


def dilate(b: np.ndarray, h: int, w: int) -> np.ndarray:
    x = ndi.maximum_filter1d(b.astype(np.uint8), w, axis=1, mode="constant", cval=0)
    return ndi.maximum_filter1d(x, h, axis=0, mode="constant", cval=0).astype(bool)


def erode(b: np.ndarray, h: int, w: int) -> np.ndarray:
    x = ndi.minimum_filter1d(b.astype(np.uint8), w, axis=1, mode="constant", cval=1)
    return ndi.minimum_filter1d(x, h, axis=0, mode="constant", cval=1).astype(bool)


def opening(b, h, w):   # erosion then dilation: keeps only shapes that contain the SE
    return dilate(erode(b, h, w), h, w)


def closing(b, h, w):   # dilation then erosion: fills gaps narrower than the SE
    return erode(dilate(b, h, w), h, w)


def remove_lines(ink: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Remove frames, rules and filled blocks.

    1. Markers: opening with 1xL and Lx1 line elements keeps only straight runs
       at least L long (borders, rules, box edges); glyph strokes are shorter.
    2. Reconstruction by dilation: every 8-connected ink component that touches
       a marker is removed as a whole. Removing only the opened pixels would
       leave the rounded corners of buttons and boxes behind, and those small
       two-piece fragments look like short words to the region rules."""
    markers = opening(ink, 1, length) | opening(ink, length, 1)
    lab, _ = ndi.label(ink, structure=EIGHT)
    hit = np.unique(lab[markers])
    frames = np.isin(lab, hit[hit > 0])
    return ink & ~frames, frames


def extract_regions(ink: np.ndarray, p: Params, s: float, polarity: str):
    """Line removal -> closing -> connected components -> descriptors -> rules.
    Returns (regions, closed mask, removed-lines mask)."""
    if p.remove_lines:
        ink, lines = remove_lines(ink, _odd(p.line_len * s))
    else:
        lines = np.zeros_like(ink)
    closed = closing(ink, _odd(p.close_h * s), _odd(p.close_w * s))
    lab, n = ndi.label(closed, structure=EIGHT)
    if n == 0:
        return [], closed, lines

    # Each stroke piece of `ink` lies inside exactly one closed component,
    # because closing is extensive (X is a subset of X closed by B).
    ink_lab, n_ink = ndi.label(ink, structure=EIGHT)
    owner = np.asarray(ndi.maximum(lab, ink_lab, index=np.arange(1, n_ink + 1)), dtype=int)
    pieces = np.bincount(owner, minlength=n + 1)
    strokes = np.bincount(lab.ravel(), weights=ink.ravel(), minlength=n + 1)
    # Bounding-box area of the largest single stroke piece in each region:
    # a frame or a border is one piece spanning the whole region, a text line
    # is many small glyphs.
    piece_area = np.array([(q[0].stop - q[0].start) * (q[1].stop - q[1].start)
                           for q in ndi.find_objects(ink_lab)], dtype=float)
    largest = np.zeros(n + 1)
    np.maximum.at(largest, owner, piece_area)

    # (a) word candidates: height and stroke density only
    words = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if p.min_h <= h / s <= p.max_h and p.min_fill <= strokes[i] / (h * w) <= p.max_fill:
            words.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop, i))

    # (b) line grouping, then (c) line-level decision rules
    regions = []
    for group in group_lines(words):
        x0 = min(g[0] for g in group); y0 = min(g[1] for g in group)
        x1 = max(g[2] for g in group); y1 = max(g[3] for g in group)
        ids = [g[4] for g in group]
        h, w = y1 - y0, x1 - x0
        n_pieces = int(sum(pieces[i] for i in ids))
        fill = float(sum(strokes[i] for i in ids)) / (h * w)
        dominance = max(largest[i] for i in ids) / (h * w)
        # stroke width from the Euclidean distance transform: the largest
        # inscribed disc has radius r, so the thickest stroke is about 2r wide.
        # Glyph strokes are thin relative to the line height; solid blobs
        # (corner artefacts, bullets, icons) are not.
        r = ndi.distance_transform_edt(np.pad(ink[y0:y1, x0:x1], 1)).max()
        if (w / h >= p.min_aspect and n_pieces >= p.min_pieces
                and dominance <= p.max_dominance and h / s <= p.max_h
                and 2 * r / h <= p.max_stroke):
            box = (int(x0 / s), int(y0 / s), int(np.ceil(x1 / s)), int(np.ceil(y1 / s)))
            regions.append(Region(box, polarity, h / s, w / h, fill, n_pieces))
    return regions, closed, lines


def group_lines(words, v_overlap=0.5, max_gap=0.5, max_ratio=2.0):
    """Join word boxes into text lines. Two boxes are on the same line when they
    overlap vertically by at least half the smaller height, their heights differ
    by at most a factor of 2, and the horizontal gap is at most half the larger
    height (inter-word spacing is about 0.25-0.35 em, so a fixed closing element
    cannot bridge it for every font size)."""
    parent = list(range(len(words)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(words):
        ha = a[3] - a[1]
        for j in range(i + 1, len(words)):
            b = words[j]
            hb = b[3] - b[1]
            overlap = min(a[3], b[3]) - max(a[1], b[1])
            gap = max(a[0], b[0]) - min(a[2], b[2])
            if (overlap >= v_overlap * min(ha, hb) and max(ha, hb) <= max_ratio * min(ha, hb)
                    and gap <= max_gap * max(ha, hb)):
                parent[find(i)] = find(j)

    groups: dict[int, list] = {}
    for i, wbox in enumerate(words):
        groups.setdefault(find(i), []).append(wbox)
    return list(groups.values())


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def text_polarity(gray: np.ndarray, box, pad: int = 3) -> str:
    """Decide whether the text in `box` is dark-on-light or light-on-dark.

    The ring just outside a tight text box is pure background, while the mean
    inside the box is pulled towards the text colour (text is the minority
    class). So a ring brighter than the box mean means dark text on a light
    background, and vice versa. Needed because Sauvola run on the wrong
    polarity marks the background *around* the strokes as ink (a halo)."""
    H, W = gray.shape
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    outer = gray[Y0:Y1, X0:X1]
    inner = gray[y0:y1, x0:x1]
    ring_n = outer.size - inner.size
    if ring_n <= 0:
        return "dark-on-light"
    ring_mean = (outer.sum() - inner.sum()) / ring_n
    return "dark-on-light" if ring_mean >= inner.mean() else "light-on-dark"


def merge_overlapping(regions: list[Region], gray: np.ndarray) -> list[Region]:
    """Union-find over overlapping boxes from both passes. For each group the
    text polarity is tested on the original grayscale image and only the boxes
    from the matching pass are kept (halo boxes from the other pass are dropped)."""
    parent = list(range(len(regions)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            if _overlap(regions[i].box, regions[j].box):
                parent[find(i)] = find(j)

    groups: dict[int, list[Region]] = {}
    for i, r in enumerate(regions):
        groups.setdefault(find(i), []).append(r)

    def union_box(ms):
        return (min(m.box[0] for m in ms), min(m.box[1] for m in ms),
                max(m.box[2] for m in ms), max(m.box[3] for m in ms))

    merged = []
    for members in groups.values():
        polarity = text_polarity(gray, union_box(members))
        keep = [m for m in members if m.polarity == polarity] or members
        x0, y0, x1, y1 = union_box(keep)
        best = max(keep, key=lambda m: (m.box[2] - m.box[0]) * (m.box[3] - m.box[1]))
        merged.append(Region((x0, y0, x1, y1), polarity, float(y1 - y0),
                             (x1 - x0) / max(1, y1 - y0), best.fill,
                             sum(m.pieces for m in keep)))
    return sorted(merged, key=lambda r: (r.box[1], r.box[0]))


# ---------------------------------------------------------------- driver
def run(image, p: Params | None = None, keep_stages: bool = False) -> Result:
    """Run the whole pipeline on a path or an RGB array."""
    p = p or Params()
    t = {"acquisition": 0.0, "preparation": 0.0, "transformation": 0.0,
         "features_decision": 0.0, "merge": 0.0}
    stages: dict[str, np.ndarray] = {}

    t0 = time.perf_counter()
    rgb = load_rgb(image) if not isinstance(image, np.ndarray) else image
    t1 = time.perf_counter(); t["acquisition"] = t1 - t0

    gray1 = to_gray(rgb)
    gray = upscale(gray1, p.scale)
    t2 = time.perf_counter(); t["preparation"] = t2 - t1

    passes = [("dark-on-light", gray)]
    if p.both_polarities:
        passes.append(("light-on-dark", 255.0 - gray))

    regions: list[Region] = []
    inks: dict[str, np.ndarray] = {}
    for polarity, g in passes:
        ta = time.perf_counter()
        ink = binarize(g, p, p.scale)
        tb = time.perf_counter()
        found, closed, lines = extract_regions(ink, p, p.scale, polarity)
        tc = time.perf_counter()
        t["transformation"] += tb - ta
        t["features_decision"] += tc - tb
        regions += found
        inks[polarity] = ink & ~lines
        if keep_stages:
            stages[f"ink_{polarity}"] = ink
            stages[f"lines_{polarity}"] = lines
            stages[f"closed_{polarity}"] = closed
    if keep_stages:
        stages["gray"] = gray

    t3 = time.perf_counter()
    merged = merge_overlapping(regions, gray1)
    mask = text_strokes(merged, inks, gray1.shape, p.scale)
    t["merge"] = time.perf_counter() - t3
    return Result(merged, t, mask, stages)


def text_strokes(regions: list[Region], inks: dict[str, np.ndarray], shape, s: float) -> np.ndarray:
    """Stroke mask at original resolution: inside each accepted box, take the ink
    of the pass whose polarity matches the box. A single-pass system has only
    one ink map, so for opposite-polarity text it can only return the halo."""
    mask = np.zeros(shape, dtype=bool)
    fallback = next(iter(inks.values()))
    for r in regions:
        src = inks.get(r.polarity, fallback)
        x0, y0, x1, y1 = r.box
        blk = src[int(y0 * s):int(y1 * s), int(x0 * s):int(x1 * s)]
        if blk.size == 0:
            continue
        if s != 1:   # box-filter downsampling back to the original grid
            blk = np.asarray(Image.fromarray(blk.astype(np.uint8) * 255)
                             .resize((x1 - x0, y1 - y0), Image.BOX)) > 127
        h, w = min(blk.shape[0], y1 - y0), min(blk.shape[1], x1 - x0)
        mask[y0:y0 + h, x0:x0 + w] |= blk[:h, :w]
    return mask


# ------------------------------------------------------------ recognition (OCR)
@dataclass
class Word:
    text: str
    box: tuple[int, int, int, int]   # x0, y0, x1, y1 in page pixels
    conf: float


def tesseract_cmd() -> str | None:
    """Path of the Tesseract executable, or None when it is not installed."""
    for cand in (os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"),
                 r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                 os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")):
        if cand and Path(cand).exists():
            return cand
    return None


def tesseract_words(images: list[np.ndarray], psm: int) -> list[list[Word]]:
    """Run Tesseract once on a list of uint8 images (one process for all of them,
    so process start-up is paid once per page) and return each image's words with
    boxes in that image's own pixel coordinates."""
    exe = tesseract_cmd()
    if exe is None:
        raise RuntimeError("Tesseract is not installed")
    if not images:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        names = []
        for i, im in enumerate(images):
            name = tmp / f"img{i:04d}.png"
            Image.fromarray(im).save(name)
            names.append(str(name))
        (tmp / "list.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        subprocess.run([exe, str(tmp / "list.txt"), str(tmp / "out"), "--psm", str(psm),
                        "-l", "eng", "tsv"], check=True, capture_output=True)
        rows = (tmp / "out.tsv").read_text(encoding="utf-8").splitlines()
    pages: list[list[Word]] = [[] for _ in images]
    for line in rows[1:]:
        f = line.split("\t")
        if len(f) < 12 or f[0] != "5" or not f[11].strip():
            continue                                  # level 5 = word
        x, y, w, h = (int(v) for v in f[6:10])
        pages[int(f[1]) - 1].append(Word(f[11].strip(), (x, y, x + w, y + h), float(f[10])))
    return pages


def roi_image(gray: np.ndarray, region: Region, scale: float = 3.0, invert: bool = True,
              pad: int = 2) -> tuple[np.ndarray, tuple[int, int]]:
    """Recognition input for one detected line: crop with a small margin, make the
    text dark-on-light, upscale with bicubic interpolation. Returns the image and
    the crop's top-left corner (to map word boxes back to the page)."""
    x0, y0, x1, y1 = region.box
    ox, oy = max(0, x0 - pad), max(0, y0 - pad)
    crop = gray[oy:y1 + pad, ox:x1 + pad]
    if invert and region.polarity == "light-on-dark":
        crop = 255.0 - crop
    if scale != 1:
        crop = upscale(crop, scale)
    return np.clip(crop, 0, 255).astype(np.uint8), (ox, oy)


def ocr_regions(rgb: np.ndarray, result: Result, scale: float = 3.0, invert: bool = True,
                psm: int = 7) -> list[list[Word]] | None:
    """Recognition stage: OCR every detected text line as a single line (--psm 7)
    after ROI preparation. Returns one word list per region, boxes in page pixels,
    or None when Tesseract is not installed."""
    if tesseract_cmd() is None:
        return None
    gray = to_gray(rgb)
    rois = [roi_image(gray, r, scale, invert) for r in result.regions]
    out = tesseract_words([im for im, _ in rois], psm)
    for words, (_, (ox, oy)) in zip(out, rois):
        for w in words:
            bx0, by0, bx1, by1 = w.box
            w.box = (int(ox + bx0 / scale), int(oy + by0 / scale),
                     int(ox + bx1 / scale), int(oy + by1 / scale))
    return out


def ocr_page(rgb: np.ndarray, psm: int = 3) -> list[Word]:
    """Baseline: Tesseract on the whole screenshot (its own Otsu binarisation and
    layout analysis). psm 3 = automatic layout, psm 11 = sparse text."""
    return tesseract_words([np.clip(rgb, 0, 255).astype(np.uint8)], psm)[0]


def draw_overlay(rgb: np.ndarray, regions: list[Region]) -> Image.Image:
    colours = {"dark-on-light": (37, 125, 224), "light-on-dark": (244, 114, 48)}
    img = Image.fromarray(rgb.astype(np.uint8))
    d = ImageDraw.Draw(img)
    for r in regions:
        d.rectangle(r.box, outline=colours[r.polarity], width=2)
    return img


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rgb = load_rgb(sys.argv[1])
    res = run(rgb)
    print(f"{len(res.regions)} text regions; "
          + ", ".join(f"{k}={v * 1000:.0f} ms" for k, v in res.timings.items()))
    if len(sys.argv) > 2:
        draw_overlay(rgb, res.regions).save(sys.argv[2])
        print("overlay saved to", sys.argv[2])
