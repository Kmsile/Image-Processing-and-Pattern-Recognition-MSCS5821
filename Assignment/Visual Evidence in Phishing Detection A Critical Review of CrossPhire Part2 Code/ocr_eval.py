"""Recognition (OCR) stage measurements for Part 2.

  python ocr_eval.py synth [--pages 60]   held-out synthetic pages (seed 2027): CER, word recall
  python ocr_eval.py real  [--n 150]      Phish360 sample: OCR words vs HTML text, latency
  python ocr_eval.py all

All analysis choices below (systems, metrics, the confidence rule and the keyword
list) were fixed before Tesseract was installed and before any OCR output was seen.
Outputs go to ./results.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiments as E  # noqa: E402
import pipeline as P  # noqa: E402

OUT = E.OUT
DETECT = E.VARIANTS[E.FINAL]

# kind, settings: "page" = Tesseract on the whole screenshot (page segmentation mode),
# "regions" = Tesseract --psm 7 on each line found by the proposed pipeline
SYSTEMS = {
    "Full page, Tesseract psm 3 (auto layout)": ("page", 3),
    "Full page, Tesseract psm 11 (sparse text)": ("page", 11),
    "Proposed regions, raw crop": ("regions", {"scale": 1.0, "invert": False}),
    "Proposed regions, x3 bicubic, no inversion": ("regions", {"scale": 3.0, "invert": False}),
    "Proposed regions, x3 bicubic + inversion": ("regions", {"scale": 3.0, "invert": True}),
}
DESIGNED = "Proposed regions, x3 bicubic + inversion"
BASELINE = "Full page, Tesseract psm 11 (sparse text)"

TOKEN = re.compile(r"[a-z0-9]+")
LETTERS = re.compile(r"[a-z]{2,}")
MIN_CONF = 60   # real pages: keep recognised words with Tesseract confidence >= 60
# credential / urgency vocabulary for the real-page analysis (fixed in advance)
KEYWORDS = {"password", "login", "log", "sign", "signin", "verify", "account", "email",
            "username", "bank", "payment", "card", "billing", "update", "confirm", "secure",
            "security", "suspended", "locked", "expired", "wallet", "invoice"}


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def tokens(s: str) -> list[str]:
    return TOKEN.findall(s.lower())


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def assign(words: list[P.Word], gt, tol: int = 3):
    """Attach each recognised word to the ground-truth line whose box (grown by
    tol pixels) contains the word's centre. Same rule for every system, so
    full-page and region OCR are scored identically. Unattached words are spurious."""
    lines: list[list[P.Word]] = [[] for _ in gt]
    spurious = []
    for w in words:
        cx, cy = (w.box[0] + w.box[2]) / 2, (w.box[1] + w.box[3]) / 2
        hit = next((i for i, ((x0, y0, x1, y1), _) in enumerate(gt)
                    if x0 - tol <= cx <= x1 + tol and y0 - tol <= cy <= y1 + tol), None)
        (lines[hit] if hit is not None else spurious).append(w)
    texts = [" ".join(w.text for w in sorted(ws, key=lambda w: w.box[0])) for ws in lines]
    return texts, spurious


def recognise(kind, cfg, rgb, res):
    if kind == "page":
        return P.ocr_page(rgb, cfg)
    return [w for ws in P.ocr_regions(rgb, res, **cfg) for w in ws]


# ============================================================ synthetic pages
def run_synth(pages: int, seed: int = E.TEST_SEED):
    rng = np.random.default_rng(seed)
    data = [E.synth_page(rng, with_text=True) for _ in range(pages)]
    dets = []
    for rgb, *_ in data:
        t0 = time.perf_counter()
        dets.append((P.run(rgb, DETECT), time.perf_counter() - t0))
    print(f"OCR on {pages} held-out synthetic pages (seed {seed}), "
          f"{sum(len(d[1]) for d in data)} text lines")

    rows, line_rows = [], []
    for name, (kind, cfg) in SYSTEMS.items():
        edits, chars, wf, wt, exact, n = (Counter() for _ in range(6))
        spurious, ms = 0, []
        for p_i, ((rgb, gt, _, texts), (res, t_det)) in enumerate(zip(data, dets)):
            t0 = time.perf_counter()
            words = recognise(kind, cfg, rgb, res)
            ms.append((time.perf_counter() - t0 + (t_det if kind == "regions" else 0)) * 1000)
            got, spur = assign(words, gt)
            spurious += sum(len(tokens(w.text)) for w in spur)
            for (_, cat), ref, hyp in zip(gt, texts, got):
                r, h = norm(ref), norm(hyp)
                e = levenshtein(r, h)
                rt, ht = Counter(tokens(r)), Counter(tokens(h))
                for c in (cat, "all"):
                    edits[c] += e; chars[c] += len(r); n[c] += 1; exact[c] += r == h
                    wf[c] += sum((rt & ht).values()); wt[c] += sum(rt.values())
                if name in (DESIGNED, BASELINE):
                    line_rows.append({"system": name, "page": p_i, "category": cat,
                                      "reference": ref, "recognised": hyp,
                                      "cer": e / max(1, len(r))})
        row = {"system": name,
               "cer": edits["all"] / chars["all"],
               "word_recall": wf["all"] / wt["all"],
               "line_exact": exact["all"] / n["all"],
               **{f"cer_{c}": edits[c] / max(1, chars[c]) for c in E.CATEGORIES},
               **{f"word_recall_{c}": wf[c] / max(1, wt[c]) for c in E.CATEGORIES},
               "spurious_words_per_page": spurious / pages,
               "ms_median": statistics.median(ms), "ms_p95": float(np.percentile(ms, 95))}
        rows.append(row)
        print(f"  {name:44s} CER {row['cer']:.3f}  word recall {row['word_recall']:.3f}  "
              f"exact lines {row['line_exact']:.3f}  spurious/page "
              f"{row['spurious_words_per_page']:.1f}  {row['ms_median']:.0f} ms | word recall by type "
              + " ".join(f"{c}={row['word_recall_' + c]:.2f}" for c in E.CATEGORIES))
    E.write_csv(OUT / "ocr_synth.csv", rows)
    E.write_csv(OUT / "ocr_synth_lines.csv", line_rows)
    return rows


# ============================================================ real screenshots
def html_tokens(path: Path) -> set[str]:
    if not path.exists():
        return set()
    parser = E.VisibleText()
    try:
        parser.feed(path.read_bytes().decode("utf-8", errors="ignore"))
    except Exception:
        pass
    return set(LETTERS.findall(" ".join(parser.parts).lower()))


def ocr_tokens(words: list[P.Word]) -> set[str]:
    return {t for w in words if w.conf >= MIN_CONF for t in LETTERS.findall(w.text.lower())}


def sample_pages(data_dir: Path, n: int) -> list[Path]:
    """Exactly the sample of experiments.run_real (same seed and order)."""
    test = sorted(p for p in (data_dir / "test").iterdir() if p.is_dir())
    phish = [p for p in test if p.name.startswith("P")]
    legit = [p for p in test if p.name.startswith("L")]
    rng = np.random.default_rng(7)
    return ([phish[i] for i in rng.choice(len(phish), n // 2, replace=False)]
            + [legit[i] for i in rng.choice(len(legit), n - n // 2, replace=False)])


def run_real(data_dir: Path, n: int):
    kind, cfg = SYSTEMS[DESIGNED]
    rows = []
    for folder in sample_pages(data_dir, n):
        shot = folder / "SCREEN-SHOT" / "screen_shoot.png"
        if not shot.exists():
            continue
        rgb = P.load_rgb(shot)
        t0 = time.perf_counter()
        res = P.run(rgb, DETECT)
        t1 = time.perf_counter()
        reg_words = recognise(kind, cfg, rgb, res)
        t2 = time.perf_counter()
        page_words = P.ocr_page(rgb, 11)
        t3 = time.perf_counter()
        html = html_tokens(folder / "RAW-HTML" / "index.html")
        o_reg, o_page = ocr_tokens(reg_words), ocr_tokens(page_words)
        rows.append({
            "page": folder.name,
            "label": "phishing" if folder.name.startswith("P") else "legitimate",
            "html_words": E.html_word_count(folder / "RAW-HTML" / "index.html"),
            "text_lines": len(res.regions),
            "ocr_tokens": len(o_reg),
            "ocr_tokens_not_in_html": len(o_reg - html),
            "ocr_agreement_with_html": len(o_reg & html) / max(1, len(o_reg)),
            "keywords_only_in_screenshot": " ".join(sorted((o_reg & KEYWORDS) - html)),
            "page_ocr_tokens": len(o_page),
            "page_ocr_tokens_not_in_html": len(o_page - html),
            "page_keywords_only_in_screenshot": " ".join(sorted((o_page & KEYWORDS) - html)),
            "detect_ms": (t1 - t0) * 1000, "region_ocr_ms": (t2 - t1) * 1000,
            "page_ocr_ms": (t3 - t2) * 1000,
        })
        print(f"  {folder.name}: {rows[-1]['text_lines']} lines, {rows[-1]['ocr_tokens']} OCR words "
              f"({rows[-1]['ocr_tokens_not_in_html']} not in HTML), "
              f"{rows[-1]['region_ocr_ms']:.0f} ms OCR", flush=True)
    E.write_csv(OUT / "ocr_real.csv", rows)

    def med(rs, k):
        return float(statistics.median(r[k] for r in rs)) if rs else None

    def pct(rs, pred):
        return float(100 * np.mean([pred(r) for r in rs])) if rs else None

    summary = {"system": DESIGNED, "min_conf": MIN_CONF, "keywords": sorted(KEYWORDS)}
    for label in ("phishing", "legitimate"):
        rs = [r for r in rows if r["label"] == label]
        low = [r for r in rs if 0 <= r["html_words"] < 50]
        rich = [r for r in rs if r["html_words"] >= 50]
        summary[label] = {
            "pages": len(rs), "pages_html_lt50": len(low),
            "median_ocr_words": med(rs, "ocr_tokens"),
            "median_ocr_words_not_in_html": med(rs, "ocr_tokens_not_in_html"),
            "median_ocr_words_not_in_html_lowhtml": med(low, "ocr_tokens_not_in_html"),
            "pct_pages_keyword_only_in_screenshot": pct(rs, lambda r: bool(r["keywords_only_in_screenshot"])),
            "pct_lowhtml_pages_keyword_only_in_screenshot":
                pct(low, lambda r: bool(r["keywords_only_in_screenshot"])),
            "median_agreement_with_html_richhtml": med(rich, "ocr_agreement_with_html"),
            "page_ocr_median_words": med(rs, "page_ocr_tokens"),
            "page_ocr_pct_pages_keyword_only_in_screenshot":
                pct(rs, lambda r: bool(r["page_keywords_only_in_screenshot"])),
        }
    for k in ("detect_ms", "region_ocr_ms", "page_ocr_ms"):
        v = np.array([r[k] for r in rows])
        summary[k] = {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
    v = np.array([r["detect_ms"] + r["region_ocr_ms"] for r in rows])
    summary["detect_plus_ocr_ms"] = {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
    (OUT / "ocr_real_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    example(data_dir)
    return rows, summary


def example(data_dir: Path):
    """What each approach reads on the light-on-dark example page."""
    rgb = P.load_rgb(data_dir / "test" / E.EXAMPLE / "SCREEN-SHOT" / "screen_shoot.png")
    res = P.run(rgb, DETECT)
    kind, cfg = SYSTEMS[DESIGNED]
    per_region = P.ocr_regions(rgb, res, **cfg)
    raw = P.ocr_regions(rgb, res, scale=3.0, invert=False)
    out = {"page": E.EXAMPLE,
           "regions": [{"box": list(r.box), "polarity": r.polarity,
                        "designed": " ".join(w.text for w in ws),
                        "no_inversion": " ".join(w.text for w in ws2)}
                       for r, ws, ws2 in zip(res.regions, per_region, raw)],
           "full_page_psm11": " ".join(w.text for w in P.ocr_page(rgb, 11)),
           "full_page_psm3": " ".join(w.text for w in P.ocr_page(rgb, 3))}
    (OUT / "ocr_example.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["synth", "real", "example", "all"])
    ap.add_argument("--pages", type=int, default=60)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--data", type=Path, default=E.DEFAULT_DATA)
    a = ap.parse_args()
    if P.tesseract_cmd() is None:
        sys.exit("Tesseract is not installed (set TESSERACT_CMD or add it to PATH).")
    if a.what in ("real", "example", "all"):
        E.check_data(a.data)
    OUT.mkdir(exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")
    if a.what in ("synth", "all"):
        run_synth(a.pages)
    if a.what in ("real", "all"):
        run_real(a.data, a.n)
    if a.what == "example":
        example(a.data)


if __name__ == "__main__":
    main()
