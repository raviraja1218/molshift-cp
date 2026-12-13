"""Figure 1: the protocol schematic.

A pipeline with stages and dependencies is a diagram, never a table or a list.
Layout carries the dependency: each partition sits directly above the stage that
consumes it, so train -> model, calibration -> interval, test -> shift reads
without crossing arrows. Counts are read from the frozen artefacts.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from src.common import paths

TICK, ANNOT = 7, 8
INK, META, EDGE = "#1A1A1A", "#6B6B6B", "#9A9A9A"
F_DATA, F_PROC, F_OUT = "#EFEFEF", "#DCE6F2", "#2B6CB0"
W = 7.2
OUT = paths.RESULTS / "figures"
BOXES = []


def box(ax, x, y, w, h, text, fill, fg=INK, size=TICK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, linewidth=0.8, edgecolor=EDGE,
                                facecolor=fill, zorder=2,
                                boxstyle="round,pad=0.004,rounding_size=0.010"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=fg, zorder=3, linespacing=1.4)
    BOXES.append((text.split("\n")[0], (x, y, w, h)))
    return (x, y, w, h)


def arrow(ax, a, b, rad=0.0, vertical=False):
    p0 = (a[0] + a[2] / 2, a[1]) if vertical else (a[0] + a[2], a[1] + a[3] / 2)
    p1 = (b[0] + b[2] / 2, b[1] + b[3]) if vertical else (b[0], b[1] + b[3] / 2)
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7,
                                 linewidth=0.8, color="#7A7A7A", zorder=1,
                                 shrinkA=1.5, shrinkB=1.5,
                                 connectionstyle=f"arc3,rad={rad}"))


def main() -> int:
    man = pd.read_csv(paths.RESULTS / "metrics" / "endpoint_manifest.csv")
    aud = pd.read_csv(paths.RESULTS / "tables" / "tab_S1_dataset_audit.csv")
    leak = pd.read_csv(paths.RESULTS / "metrics" / "leakage_audit.csv")
    siz = pd.read_csv(paths.RESULTS / "metrics" / "split_sizes.csv")
    n_ch = int((man.source == "chembl35").sum())
    n_td = int((man.source == "tdc").sum())

    plt.rcParams.update({"savefig.dpi": 400, "savefig.bbox": "tight",
                         "pdf.fonttype": 42, "font.size": 9})
    fig, ax = plt.subplots(figsize=(W, 3.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    a1 = box(ax, 0.00, 0.860, 0.150, 0.095, f"ChEMBL 35\n{n_ch} targets", F_DATA)
    a2 = box(ax, 0.00, 0.735, 0.150, 0.095, f"TDC ADMET\n{n_td} endpoints", F_DATA)
    a3 = box(ax, 0.205, 0.775, 0.165, 0.145, "Curation\nassay-aware\naggregation", F_PROC)
    a4 = box(ax, 0.425, 0.775, 0.190, 0.145,
             f"{n_ch + n_td} endpoints\n{int(aud.n.sum()):,} compounds", F_DATA)
    a5 = box(ax, 0.670, 0.775, 0.200, 0.145,
             f"Five split regimes\n{int(siz.n_units.notna().sum())} pairs", F_PROC)
    arrow(ax, a1, a3, -0.10); arrow(ax, a2, a3, 0.10)
    arrow(ax, a3, a4); arrow(ax, a4, a5)

    xs, w = (0.000, 0.360, 0.720), 0.280
    parts = [box(ax, x, 0.520, w, 0.085, t, F_DATA)
             for x, t in zip(xs, ("Train  60%", "Calibration  20%", "Test  20%"))]
    for p in parts:
        ax.add_patch(FancyArrowPatch((a5[0] + a5[2] / 2, a5[1]),
                                     (p[0] + p[2] / 2, p[1] + p[3]),
                                     arrowstyle="-|>", mutation_scale=7,
                                     linewidth=0.8, color="#7A7A7A", zorder=1,
                                     shrinkA=1.5, shrinkB=1.5,
                                     connectionstyle="arc3,rad=0.10"))

    cons = [box(ax, x, 0.300, w, 0.130, t, F_PROC) for x, t in zip(xs, (
        "Models\nRF · XGBoost · D-MPNN\nChemBERTa-2",
        "Conformal intervals\nsplit · normalised\nMondrian · weighted",
        "Shift metric\nmean Tanimoto distance\nto 5 nearest train"))]
    for p, q in zip(parts, cons):
        arrow(ax, p, q, vertical=True)

    res = box(ax, 0.00, 0.095, 1.00, 0.090, "Coverage versus shift decile",
              F_OUT, fg="white", size=ANNOT)
    for q in cons:
        arrow(ax, q, res, vertical=True)

    ax.text(0.5, 0.035, "Does the conformal guarantee survive the shift it was "
            "never promised under?", ha="center", va="center", fontsize=TICK,
            color=META, style="italic")
    ax.text(0.0, 0.975, f"{int(leak.n_test.sum()):,} test molecules carry a shift value",
            ha="left", va="bottom", fontsize=TICK, color=META)

    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "fig01__protocol_schematic.png"
    fig.savefig(png); fig.savefig(OUT / "fig01__protocol_schematic.pdf")

    hits = [(BOXES[i][0], BOXES[j][0])
            for i in range(len(BOXES)) for j in range(i + 1, len(BOXES))
            if (BOXES[i][1][0] < BOXES[j][1][0] + BOXES[j][1][2]
                and BOXES[j][1][0] < BOXES[i][1][0] + BOXES[i][1][2]
                and BOXES[i][1][1] < BOXES[j][1][1] + BOXES[j][1][3]
                and BOXES[j][1][1] < BOXES[i][1][1] + BOXES[i][1][3])]
    dpi = round(Image.open(png).info.get("dpi", (0,))[0], 1) or 400
    print(f"saved {round(Image.open(png).size[0] / dpi, 2)} in wide (target {W})")
    print(f"overlapping boxes: {len(hits)} {hits if hits else ''}")
    checks = OUT / "checks"; checks.mkdir(exist_ok=True)
    im = Image.open(png); px = round(W * 100)
    im.resize((px, round(im.height * px / im.width))).save(checks / "fig01_whole.png")
    print(f"wrote {checks}/fig01_whole.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
