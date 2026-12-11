"""Experiments for Part 2 (text-region recovery from webpage screenshots).

  python experiments.py synth   [--pages 60]   synthetic pages with ground truth, ablation
  python experiments.py real    [--n 150]      run on real Phish360 test screenshots
  python experiments.py timing                 integral-image vs direct Sauvola cost
  python experiments.py figures                stage-by-stage and comparison figures
  python experiments.py all

Outputs go to ./results (CSV tables and PNG figures).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P  # noqa: E402

OUT = HERE / "results"
# Phish360 root (the folder that contains test/). Pass --data, or set PHISH360_DIR.
DEFAULT_DATA = Path(os.environ.get("PHISH360_DIR", str(HERE / "data" / "Phish360")))
EXAMPLE = "P01000_phish"   # real page with light-on-dark header and button

VARIANTS = {
    "Otsu (global), 1 pass": P.Params(binarizer="otsu", both_polarities=False),
    "Sauvola, 1 pass": P.Params(both_polarities=False),
    "Sauvola, 2 passes, no frame removal": P.Params(remove_lines=False),
    "Proposed, no contrast floor": P.Params(min_contrast=0.0),
    "Proposed + x2 page upscaling": P.Params(scale=2.0),
    "Proposed (native resolution)": P.Params(),
}
FINAL = "Proposed (native resolution)"
DEV_SEED, TEST_SEED = 2026, 2027   # rules were tuned on DEV pages only
CATEGORIES = ("dark-on-light", "light-on-dark", "low-contrast", "on-image")


# ============================================================ synthetic pages
FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
FONTS = [str(FONT_DIR / f) for f in ("arial.ttf", "segoeui.ttf", "tahoma.ttf",
                                       "verdana.ttf", "calibri.ttf", "times.ttf")
         if (FONT_DIR / f).exists()]
PHRASES = [
    "Sign in", "Sign in to your account", "Email address", "Password", "Forgot password?",
    "Verify your identity", "Your account has been suspended", "Confirm your payment details",
    "Continue", "Next", "Log in", "Secure login", "Update now", "Privacy Policy",
    "Terms of Use", "Help Center", "Your session has expired",
    "Enter the code we sent to your phone", "Unusual sign-in activity detected",
    "Click here to restore access", "Remember me", "Download PDF", "Track your parcel",
    "Payment declined", "Account settings", "Contact us", "Welcome back",
    "Choose an option", "Copyright 2024 All rights reserved", "Submit",
]
DARK_FILLS = [(13, 27, 62), (0, 102, 204), (25, 135, 84), (200, 35, 51), (52, 58, 64),
              (102, 16, 242), (33, 37, 41), (0, 120, 212), (230, 81, 0)]
LIGHT_FILLS = [(245, 230, 99), (207, 226, 255), (209, 231, 221), (248, 215, 218), (255, 243, 205)]
KINDS = ["text", "muted", "button", "header", "banner", "hero", "input", "checkbox",
         "icon", "photo", "rule"]
KIND_P = [0.22, 0.08, 0.13, 0.05, 0.06, 0.07, 0.12, 0.06, 0.07, 0.08, 0.06]


def smooth_patch(rng, h, w, lo, hi):
    """Smooth random colour field (stands in for a photo / hero image)."""
    small = rng.normal(0, 1, (4, 8, 3))
    patch = ndi.zoom(small, (h / 4, w / 8, 1), order=3)
    if patch.shape[:2] != (h, w):
        patch = np.resize(patch, (h, w, 3))
    patch = (patch - patch.min()) / (np.ptp(patch) + 1e-9)
    return (patch * (hi - lo) + lo).astype(np.uint8)


def synth_page(rng: np.random.Generator, with_text: bool = False):
    """A 1280x960 page with four kinds of text plus non-text distractors
    (frames, icons, photo patches, rules).
    Returns (rgb, ground-truth lines, ground-truth stroke mask); a line is
    ((x0, y0, x1, y1), category). The stroke mask is the same text rendered
    alone, so every recovered pixel can be scored (DIBCO-style).
    with_text=True also returns the string of each ground-truth line (for OCR
    scoring); it draws no extra random numbers, so the pages are identical."""
    W, H = 1280, 960
    mode = rng.choice(["white", "gray", "gradient"], p=[0.5, 0.25, 0.25])
    if mode == "white":
        base = np.full((H, W, 3), 255.0)
    elif mode == "gray":
        base = np.full((H, W, 3), float(rng.integers(232, 249)))
    else:
        c1, c2 = rng.integers(215, 256, 3), rng.integers(215, 256, 3)
        t = np.linspace(0, 1, H)[:, None, None]
        base = np.broadcast_to((1 - t) * c1 + t * c2, (H, W, 3)).copy()
    img = Image.fromarray(base.astype(np.uint8))
    d = ImageDraw.Draw(img)
    stroke_img = Image.new("L", (W, H), 0)
    sd = ImageDraw.Draw(stroke_img)
    gt, texts = [], []

    def font(lo=11, hi=29):
        return ImageFont.truetype(str(rng.choice(FONTS)), int(rng.integers(lo, hi)))

    def dark():
        return tuple(int(c) for c in rng.integers(0, 90, 3))

    def put_text(x, y, text, f, colour, cat):
        d.text((x, y), text, font=f, fill=colour)
        sd.text((x, y), text, font=f, fill=255)
        gt.append((d.textbbox((x, y), text, font=f), cat))
        texts.append(text)

    y = int(rng.integers(20, 50))
    while True:
        kind = rng.choice(KINDS, p=KIND_P)
        f = font()
        text = str(rng.choice(PHRASES))
        l, t, r, b = d.textbbox((0, 0), text, font=f)
        tw, th = r - l, b - t
        px, py = int(rng.integers(14, 40)), int(rng.integers(7, 14))

        if kind in ("text", "muted"):
            ew, eh = tw, th
        elif kind in ("button", "banner"):
            ew, eh = tw + 2 * px, th + 2 * py
        elif kind == "header":
            ew, eh = W, th + 2 * py
        elif kind == "hero":
            ew, eh = max(int(rng.integers(400, 900)), tw + 60), th + 2 * py + int(rng.integers(20, 70))
        elif kind == "input":
            ew, eh = int(rng.integers(240, 360)), int(rng.integers(32, 42))
        elif kind == "checkbox":
            ew, eh = tw + 24, max(th, 16)
        elif kind == "icon":
            ew = eh = int(rng.integers(24, 80))
        elif kind == "photo":
            ew, eh = int(rng.integers(120, 360)), int(rng.integers(80, 200))
        else:  # rule
            ew, eh = W - 40, 2
        if y + eh > H - 20:
            break
        x = 0 if kind == "header" else int(rng.integers(20, max(21, W - ew - 20)))

        if kind == "text":
            put_text(x - l, y - t, text, f, dark(), "dark-on-light")
        elif kind == "muted":
            g = int(rng.integers(115, 166))
            put_text(x - l, y - t, text, f, (g, g, g), "low-contrast")
        elif kind == "button":
            fill = DARK_FILLS[rng.integers(len(DARK_FILLS))]
            d.rounded_rectangle((x, y, x + ew, y + eh), radius=int(rng.integers(0, 9)), fill=fill)
            w_ = int(rng.integers(235, 256))
            put_text(x + px - l, y + py - t, text, f, (w_, w_, w_), "light-on-dark")
        elif kind == "header":
            d.rectangle((0, y, W, y + eh), fill=DARK_FILLS[rng.integers(len(DARK_FILLS))])
            put_text(int(rng.integers(20, 200)) - l, y + py - t, text, f, (255, 255, 255),
                     "light-on-dark")
        elif kind == "banner":
            d.rectangle((x, y, x + ew, y + eh), fill=LIGHT_FILLS[rng.integers(len(LIGHT_FILLS))])
            put_text(x + px - l, y + py - t, text, f, dark(), "dark-on-light")
        elif kind == "hero":
            on_dark = rng.random() < 0.6
            lo, hi = (20, 120) if on_dark else (150, 245)
            img.paste(Image.fromarray(smooth_patch(rng, eh, ew, lo, hi)), (x, y))
            colour = (255, 255, 255) if on_dark else tuple(int(c) for c in rng.integers(0, 50, 3))
            tx = x + int(rng.integers(10, max(11, ew - tw - 10)))
            put_text(tx - l, y + (eh - th) // 2 - t, text, f, colour, "on-image")
        elif kind == "input":
            border = (tuple(int(c) for c in rng.integers(150, 210, 3)) if rng.random() < 0.7
                      else DARK_FILLS[rng.integers(len(DARK_FILLS))])
            d.rectangle((x, y, x + ew, y + eh), outline=border, width=int(rng.integers(1, 3)),
                        fill=(255, 255, 255))
            if rng.random() < 0.7:
                pf = font(12, 17)
                pl, pt, pr, pb = d.textbbox((0, 0), text, font=pf)
                g = int(rng.integers(115, 166))
                pad = int(rng.integers(5, 13))   # real inputs: about 6-12 px padding
                put_text(x + pad - pl, y + (eh - (pb - pt)) // 2 - pt, text, pf, (g, g, g),
                         "low-contrast")
        elif kind == "checkbox":
            d.rectangle((x, y, x + 14, y + 14), outline=(110, 110, 110), width=1, fill=(255, 255, 255))
            put_text(x + 24 - l, y - t, text, f, dark(), "dark-on-light")
        elif kind == "icon":
            d.ellipse((x, y, x + ew, y + eh), fill=DARK_FILLS[rng.integers(len(DARK_FILLS))])
        elif kind == "photo":
            img.paste(Image.fromarray(smooth_patch(rng, eh, ew, 30, 230)), (x, y))
        else:
            d.line((x, y, x + ew, y), fill=(200, 200, 200), width=int(rng.integers(1, 3)))
        y += eh + int(rng.integers(10, 40))
    strokes = np.asarray(stroke_img) > 127
    if with_text:
        return np.asarray(img, dtype=np.float64), gt, strokes, texts
    return np.asarray(img, dtype=np.float64), gt, strokes


def evaluate(gt, gt_strokes, res: P.Result, shape, t_recall=0.6, t_precision=0.5, tol=2):
    """Two levels of scoring.

    Region level (in the spirit of ICDAR DetEval area matching): a ground-truth
    line is found if >= 60% of its box is covered by detections; a detection is
    correct if >= 50% of it lies on ground-truth text (boxes dilated by `tol`).

    Stroke level (DIBCO F-measure): the recovered stroke mask is compared pixel
    by pixel with the rendered text. This is what OCR actually receives, and it
    exposes polarity errors that region boxes hide: a single-pass system marks
    the background around white letters, which still yields a correct box."""
    det = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in res.boxes:
        det[y0:y1, x0:x1] = True
    gt_area = np.zeros(shape, dtype=bool)
    for (x0, y0, x1, y1), _ in gt:
        gt_area[max(0, y0 - tol):y1 + tol, max(0, x0 - tol):x1 + tol] = True

    m = res.text_mask
    found = {c: [] for c in CATEGORIES}
    stroke = {c: [0, 0] for c in CATEGORIES}          # [recovered, total] stroke pixels
    for (x0, y0, x1, y1), cat in gt:
        a = det[y0:y1, x0:x1]
        found[cat].append(bool(a.size) and a.mean() >= t_recall)
        g = gt_strokes[y0:y1, x0:x1]
        stroke[cat][0] += int((g & m[y0:y1, x0:x1]).sum())
        stroke[cat][1] += int(g.sum())
    correct = [gt_area[y0:y1, x0:x1].mean() >= t_precision for x0, y0, x1, y1 in res.boxes]
    return found, correct, stroke, int((m & gt_strokes).sum()), int(m.sum()), int(gt_strokes.sum())


def f1(p, r):
    return 2 * p * r / max(1e-9, p + r)


def run_synth(pages: int, seed: int = TEST_SEED):
    rng = np.random.default_rng(seed)
    data = [synth_page(rng) for _ in range(pages)]
    counts = {c: sum(cat == c for _, g, _ in data for _, cat in g) for c in CATEGORIES}
    print(f"synthetic benchmark (seed {seed}): {pages} pages, lines per category {counts}")
    rows = []
    for name, params in VARIANTS.items():
        hit = {c: 0 for c in CATEGORIES}; tot = {c: 0 for c in CATEGORIES}
        srec = {c: 0 for c in CATEGORIES}; stot = {c: 0 for c in CATEGORIES}
        n_det = n_ok = tp = n_mask = n_gt = 0; ms = []
        for rgb, gt, strokes in data:
            res = P.run(rgb, params)
            ms.append(sum(res.timings.values()) * 1000)
            found, ok, st, a, b, c_ = evaluate(gt, strokes, res, rgb.shape[:2])
            for c in CATEGORIES:
                hit[c] += sum(found[c]); tot[c] += len(found[c])
                srec[c] += st[c][0]; stot[c] += st[c][1]
            n_det += len(ok); n_ok += sum(ok); tp += a; n_mask += b; n_gt += c_
        R, Pr = sum(hit.values()) / sum(tot.values()), n_ok / max(1, n_det)
        sR, sP = tp / max(1, n_gt), tp / max(1, n_mask)
        row = {"variant": name,
               "region_recall": R, "region_precision": Pr, "region_f1": f1(Pr, R),
               "stroke_recall": sR, "stroke_precision": sP, "stroke_f": f1(sP, sR),
               **{f"stroke_recall_{c}": srec[c] / max(1, stot[c]) for c in CATEGORIES},
               **{f"region_recall_{c}": hit[c] / max(1, tot[c]) for c in CATEGORIES},
               "ms_median": statistics.median(ms)}
        rows.append(row)
        print(f"  {name:36s} region P/R/F1 {Pr:.3f}/{R:.3f}/{row['region_f1']:.3f} | "
              f"stroke P/R/F {sP:.3f}/{sR:.3f}/{row['stroke_f']:.3f} | "
              + " ".join(f"{c}={row['stroke_recall_' + c]:.2f}" for c in CATEGORIES)
              + f" | {row['ms_median']:.0f} ms")
    write_csv(OUT / "synth_results.csv", rows)
    plot_synth_example(seed)
    return rows


def plot_synth_example(seed: int = TEST_SEED):
    """First held-out page: ground truth (dashed) vs detections of the final configuration."""
    rgb, gt, _ = synth_page(np.random.default_rng(seed))
    res = P.run(rgb, VARIANTS[FINAL])
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(rgb.astype(np.uint8)); ax.axis("off")
    for (x0, y0, x1, y1), _ in gt:
        ax.add_patch(Rectangle((x0 - 2, y0 - 2), x1 - x0 + 4, y1 - y0 + 4, fill=False, ls="--",
                               lw=1, ec="#00b894"))
    draw_boxes(ax, res.regions)
    ax.set_title("Synthetic page: ground truth (aqua, dashed) vs. detections "
                 "(blue = dark text, orange = light text)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "fig_synth_example.png", dpi=130); plt.close(fig)


# ============================================================ real screenshots
class VisibleText(HTMLParser):
    """Rough equivalent of BeautifulSoup.get_text(): text nodes outside
    script/style/head. Attribute text such as input placeholders is NOT
    included, exactly like ordinary markup-free text extraction."""
    SKIP = {"script", "style", "noscript", "head", "template", "svg", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth, self.parts = 0, []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth:
            self.parts.append(data)


def html_word_count(path: Path) -> int:
    if not path.exists():
        return -1
    parser = VisibleText()
    try:
        parser.feed(path.read_bytes().decode("utf-8", errors="ignore"))
    except Exception:
        pass
    return len(re.findall(r"\w+", " ".join(parser.parts)))


def run_real(data_dir: Path, n: int, variant: str):
    test = sorted(p for p in (data_dir / "test").iterdir() if p.is_dir())
    phish = [p for p in test if p.name.startswith("P")]
    legit = [p for p in test if p.name.startswith("L")]
    rng = np.random.default_rng(7)
    sample = ([phish[i] for i in rng.choice(len(phish), n // 2, replace=False)]
              + [legit[i] for i in rng.choice(len(legit), n - n // 2, replace=False)])
    params = VARIANTS[variant]
    rows = []
    for folder in sample:
        shot = folder / "SCREEN-SHOT" / "screen_shoot.png"
        if not shot.exists():
            continue
        res = P.run(shot, params)
        rows.append({
            "page": folder.name,
            "label": "phishing" if folder.name.startswith("P") else "legitimate",
            "text_lines": len(res.regions),
            "light_on_dark_lines": sum(r.polarity == "light-on-dark" for r in res.regions),
            "html_words": html_word_count(folder / "RAW-HTML" / "index.html"),
            "ms": sum(res.timings.values()) * 1000,
        })
    write_csv(OUT / "real_phish360.csv", rows)

    summary = {"variant": variant}
    for label in ("phishing", "legitimate"):
        rs = [r for r in rows if r["label"] == label]
        summary[label] = {
            "pages": len(rs),
            "median_text_lines": float(statistics.median(r["text_lines"] for r in rs)),
            "pct_pages_with_light_on_dark_text": float(100 * np.mean(
                [r["light_on_dark_lines"] > 0 for r in rs])),
            "pct_share_of_lines_light_on_dark": float(100 * sum(r["light_on_dark_lines"] for r in rs)
                                                      / max(1, sum(r["text_lines"] for r in rs))),
            "pct_html_le5_words_but_ge3_visible_lines": float(100 * np.mean(
                [0 <= r["html_words"] <= 5 and r["text_lines"] >= 3 for r in rs])),
        }
    ms = np.array([r["ms"] for r in rows])
    summary["runtime_ms"] = {"p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95))}
    (OUT / "real_summary.json").write_text(json.dumps(summary, indent=2))
    print("real Phish360 sample:", json.dumps(summary, indent=2))
    return rows, summary


# ============================================================ runtime study
def run_timing(data_dir: Path):
    gray = P.to_gray(P.load_rgb(data_dir / "test" / EXAMPLE / "SCREEN-SHOT" / "screen_shoot.png"))
    rows = []
    for w in (9, 17, 33, 49):
        t_int = []
        for _ in range(3):
            t0 = time.perf_counter(); P.sauvola_threshold(gray, w, 0.2, 128.0)
            t_int.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        box = np.ones((w, w)) / (w * w)     # direct sliding window: w^2 operations per pixel
        m = ndi.convolve(gray, box, mode="nearest")
        m2 = ndi.convolve(gray * gray, box, mode="nearest")
        _ = m * (1 + 0.2 * (np.sqrt(np.maximum(m2 - m * m, 0)) / 128 - 1))
        t_dir = time.perf_counter() - t0
        rows.append({"window": w, "integral_s": statistics.median(t_int), "direct_s": t_dir})
        print(f"  window {w:3d}: integral {rows[-1]['integral_s']:.3f} s   direct {t_dir:.3f} s")
    write_csv(OUT / "timing.csv", rows)
    ink, ink2 = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ws = [r["window"] for r in rows]
    for key, colour, label in (("direct_s", "#257de0", "direct window sums, O(w²) per pixel"),
                               ("integral_s", "#f47230", "integral images, O(1) per pixel")):
        ys = [r[key] for r in rows]
        ax.plot(ws, ys, "-o", color=colour, lw=2, ms=6, label=label, zorder=3)
        ax.text(ws[-1] + 1.2, ys[-1], label.split(",")[0], va="center", fontsize=8, color=ink)
    ax.set_xlim(5, 66)
    ax.set_xlabel("Sauvola window size w (pixels)", color=ink2)
    ax.set_ylabel("seconds per 1280×960 image", color=ink2)
    ax.yaxis.grid(True, color="#e7e7e7", lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2"); ax.tick_params(colors=ink2, length=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Sauvola threshold computation time vs. window size", fontsize=10,
                 color=ink, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "fig_timing.png", dpi=170); plt.close(fig)
    return rows


# ============================================================ figures
def draw_boxes(ax, regions, dx=0, dy=0):
    for r in regions:
        x0, y0, x1, y1 = r.box
        ax.add_patch(Rectangle((x0 - dx, y0 - dy), x1 - x0, y1 - y0, fill=False, lw=1.6,
                               ec="#f47230" if r.polarity == "light-on-dark" else "#257de0"))


def run_figures(data_dir: Path):
    rgb = P.load_rgb(data_dir / "test" / EXAMPLE / "SCREEN-SHOT" / "screen_shoot.png")
    p = VARIANTS[FINAL]
    res = P.run(rgb, p, keep_stages=True)
    s = p.scale
    cx0, cy0, cx1, cy1 = 470, 170, 830, 510                     # the login card
    crop = lambda a: a[int(cy0 * s):int(cy1 * s), int(cx0 * s):int(cx1 * s)]

    panels = [
        ("(a) luminance Y", crop(res.stages["gray"]), "gray"),
        ("(b) Sauvola ink, image", crop(res.stages["ink_dark-on-light"]), "gray_r"),
        ("(c) Sauvola ink, negative image", crop(res.stages["ink_light-on-dark"]), "gray_r"),
        ("(d) frames: line opening + reconstruction", crop(res.stages["lines_dark-on-light"]), "gray_r"),
        ("(e) closing 1×7 after frame removal", crop(res.stages["closed_dark-on-light"]), "gray_r"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4))
    for ax, (title, img, cmap) in zip(axes.flat, panels):
        ax.imshow(img, cmap=cmap); ax.set_title(title, fontsize=10); ax.axis("off")
    ax = axes.flat[5]
    ax.imshow(rgb[cy0:cy1, cx0:cx1].astype(np.uint8)); ax.axis("off")
    ax.set_title("(f) final text regions", fontsize=10)
    draw_boxes(ax, res.regions, cx0, cy0)
    fig.tight_layout(); fig.savefig(OUT / "fig_stages.png", dpi=140); plt.close(fig)

    # what the recogniser would receive: recovered stroke masks of three variants
    names = ["Otsu (global), 1 pass", "Sauvola, 1 pass", FINAL]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.0),
                             gridspec_kw={"height_ratios": [1, 0.42]})
    for col, name in enumerate(names):
        r_ = P.run(rgb, VARIANTS[name], keep_stages=True)
        ax = axes[0, col]
        ax.imshow(rgb[cy0:cy1, cx0:cx1].astype(np.uint8)); ax.axis("off")
        draw_boxes(ax, r_.regions, cx0, cy0)
        ax.set_title(f"{name}\n{len(r_.regions)} text regions", fontsize=10)
        ax = axes[1, col]
        if name == FINAL:
            ax.imshow(~r_.text_mask[180:220, 480:815], cmap="gray", vmin=0, vmax=1)
            ax.set_title("header bar: recovered strokes (pass B)", fontsize=9)
        else:
            ax.imshow(~r_.stages["ink_dark-on-light"][180:220, 480:815], cmap="gray", vmin=0, vmax=1)
            ax.set_title("header bar: the only ink map (letters = holes/halo)\n"
                         "→ removed as a frame, no text region", fontsize=9)
        ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "fig_compare.png", dpi=140); plt.close(fig)
    print("figures written to", OUT)


def run_chart():
    """Stroke recall per text type for the three binarisation strategies."""
    with open(OUT / "synth_results.csv", encoding="utf-8") as fh:
        rows = {r["variant"]: r for r in csv.DictReader(fh)}
    series = [("Otsu (global), 1 pass", "#257de0"), ("Sauvola, 1 pass", "#f47230"),
              (FINAL, "#00b894")]
    ink, ink2, grid = "#191919", "#666666", "#e7e7e7"
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(CATEGORIES)); bw = 0.26
    for j, (name, colour) in enumerate(series):
        vals = [float(rows[name][f"stroke_recall_{c}"]) for c in CATEGORIES]
        bars = ax.bar(x + (j - 1) * bw, vals, bw - 0.03, color=colour, label=name, zorder=2)
        for b, v in zip(bars, vals):
            if name == FINAL or v < 0.05:   # headline series, and bars too short to see
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center",
                        va="bottom", fontsize=8, color=ink)
    ax.set_xticks(x, [c.replace("-", "‑") for c in CATEGORIES], color=ink)
    ax.set_ylim(0, 1.12); ax.set_ylabel("stroke pixels recovered (recall)", color=ink2)
    ax.yaxis.grid(True, color=grid, lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=ink2, length=0)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13))
    ax.set_title("Stroke recall by text type, 60 held-out synthetic pages", fontsize=10,
                 color=ink, loc="left", pad=26)
    fig.tight_layout(); fig.savefig(OUT / "fig_recall_by_type.png", dpi=170); plt.close(fig)
    print("chart written")


# ============================================================ helpers
def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def check_data(data_dir: Path) -> None:
    """Stop with a clear message when the Phish360 folder is missing."""
    if not (data_dir / "test").is_dir():
        sys.exit(f"Phish360 not found at {data_dir}\n"
                 "Pass --data <folder that contains test/> or set PHISH360_DIR.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["synth", "real", "timing", "figures", "chart", "all"])
    ap.add_argument("--pages", type=int, default=60)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=TEST_SEED)
    ap.add_argument("--variant", default=FINAL, choices=list(VARIANTS))
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    a = ap.parse_args()
    if a.what in ("timing", "figures", "real", "all"):
        check_data(a.data)
    OUT.mkdir(exist_ok=True)
    if a.what in ("synth", "all"):
        run_synth(a.pages, a.seed)
    if a.what in ("timing", "all"):
        run_timing(a.data)
    if a.what in ("figures", "all"):
        run_figures(a.data)
        if a.what == "figures":
            plot_synth_example(a.seed)
    if a.what in ("real", "all"):
        run_real(a.data, a.n, a.variant)
    if a.what in ("chart", "all"):
        run_chart()


if __name__ == "__main__":
    main()
