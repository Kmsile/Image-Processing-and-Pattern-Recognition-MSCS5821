"""Block diagram of the text-recovery pipeline (Part 2 deliverable 1).

Drawn as a top-to-bottom flow sized for a portrait page (7.5 in wide), so the text
stays readable when the figure is printed at the report's text width.

    python diagram.py      -> results/fig_pipeline.png (and .pdf for the report)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "results"
INK, INK2 = "#191919", "#666666"
# one colour per assignment stage, fixed categorical order (validated palette)
STAGE = {"prep": "#257de0", "transform": "#f47230", "feature": "#00b894", "decision": "#f2a600"}
BAND = 2.8          # height of the coloured title band, data units
BODY_PT, TITLE_PT, NOTE_PT = 8.6, 9.0, 7.4


def box(ax, x, y, w, h, title, body, colour=INK2, dashed=False, cplx=None, cplx_side="right"):
    """Rounded box with a tinted title band; optional complexity caption under one corner."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8",
                                fc="#ffffff", ec=colour, lw=1.5, ls="--" if dashed else "-"))
    ax.add_patch(FancyBboxPatch((x, y + h - BAND), w, BAND, boxstyle="square,pad=0",
                                fc=colour, ec="none", alpha=0.18))
    ax.text(x + w / 2, y + h - BAND / 2, title, ha="center", va="center", fontsize=TITLE_PT,
            weight="bold", color=INK)
    ax.text(x + w / 2, y + (h - BAND) / 2, body, ha="center", va="center", fontsize=BODY_PT,
            color=INK, linespacing=1.35)
    if cplx:
        cx, ha = (x + w, "right") if cplx_side == "right" else (x, "left")
        ax.text(cx, y - 0.9, cplx, ha=ha, va="top", fontsize=NOTE_PT, color=INK2, style="italic")


def arrow(ax, p, q, dashed=False, text=None, text_side="left"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2,
                                                    ls="--" if dashed else "-",
                                                    shrinkA=2, shrinkB=2))
    if text:
        dx = -1.5 if text_side == "left" else 1.5
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + 0.8, text,
                ha="right" if text_side == "left" else "left", va="center",
                fontsize=BODY_PT, color=INK, weight="bold")


def main():
    fig, ax = plt.subplots(figsize=(7.5, 8.4))
    ax.set_xlim(0, 100); ax.set_ylim(-9, 118); ax.axis("off")
    cx = 50                                   # centre line of the main chain

    # row 1: trigger -> raw input
    box(ax, 2, 106, 24, 10, "Trigger", "HTML text < τ words\n(non-random text loss)",
        dashed=True)
    arrow(ax, (26.4, 111), (31.6, 111), dashed=True)
    box(ax, 32, 106, 36, 10, "Raw input", "webpage screenshot, RGB\n1280 × 960 (Phish360)",
        cplx="N = 1.23 M pixels")
    arrow(ax, (cx, 105.6), (cx, 98.9))

    # row 2: preparation
    box(ax, 32, 88.5, 36, 10, "1  Preparation",
        "luminance Y = 0.299R + 0.587G + 0.114B\nnative resolution",
        colour=STAGE["prep"], cplx="O(N)")

    # split into the two polarity passes
    xA, xB, wP = 3, 53, 44
    arrow(ax, (44, 88.1), (xA + wP / 2, 80.4), text="I", text_side="left")
    arrow(ax, (56, 88.1), (xB + wP / 2, 80.4), text="255 − I", text_side="right")

    for x, tag, side in ((xA, "A: dark text on the image I", "left"),
                         (xB, "B: light text, on 255 − I", "right")):
        mid = x + wP / 2
        box(ax, x, 66, wP, 14, "2  Transformation",
            f"Sauvola, pass {tag}\nT = m (1 + k (s/R − 1))\nink: I < T  and  m − I ≥ δ\n"
            "m, s from integral images",
            colour=STAGE["transform"], cplx="O(N), any window size", cplx_side=side)
        arrow(ax, (mid, 65.6), (mid, 57.9))
        box(ax, x, 43.5, wP, 14, "3  Feature extraction",
            "frames: opening 1×L, L×1 + reconstruction\nclosing 1×7 → 8-connected components\n"
            "descriptors: h, aspect, fill, pieces,\ndominance, stroke ratio (EDT)",
            colour=STAGE["feature"], cplx="O(N)", cplx_side=side)
        arrow(ax, (mid, 43.1), (cx - 8 if x == xA else cx + 8, 35.4))

    # row 5: decision
    box(ax, 27, 21, 46, 14, "4  Decision",
        "word candidates → line grouping (gap ≤ 0.5 h)\nrules on each line (Table 3)\n"
        "polarity test: ring vs. box mean\nmerge passes A + B",
        colour=STAGE["decision"], cplx="O(n²) on n ≪ N candidates")
    arrow(ax, (cx, 20.6), (cx, 12.9))

    # row 6: output -> recognition (designed interface)
    box(ax, 32, 2.5, 36, 10, "Output", "text-line boxes\n+ polarity + stroke mask")
    arrow(ax, (68.4, 7.5), (73.6, 7.5), dashed=True)
    box(ax, 74, 1.5, 24, 12, "Recognition",
        "ROI only: bicubic ×3\nTesseract 5.4, psm 7\n→ text → MPNet",
        dashed=True)

    ax.text(1, -2.2, "Dashed: interface to the phishing detector. Trigger not evaluated here;\n"
            "recognition measured in Section 2.4. N = pixels per page, n = candidate words;\n"
            "L = 30 px, δ = 12, k = 0.2, R = 128, w = 15.",
            fontsize=NOTE_PT, color=INK2, va="top", linespacing=1.3)
    ax.set_title("Screenshot text-recovery pipeline: raw screenshot → text-line regions",
                 fontsize=10, color=INK, loc="left")
    OUT.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pipeline.png", dpi=200)
    fig.savefig(OUT / "fig_pipeline.pdf")
    plt.close(fig)
    print("saved", OUT / "fig_pipeline.png")


if __name__ == "__main__":
    main()
