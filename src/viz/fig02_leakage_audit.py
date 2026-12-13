"""Figure 2: the leakage audit. Shift distribution per split regime.

The figure a referee reads to decide whether the splits are honest. Two panels:
(a) pooled shift distribution per regime as a ridgeline - stacked rather than
overlaid because butina (0.684) and umap (0.712) nearly coincide and an overlay
would hide the comparison the figure exists to make; (b) the fraction of test
molecules with a near-twin in training, one point per endpoint, the independent
check that the ordering reflects real separation and not a metric artefact.

Styled by hand: this runs on a machine without the figure-style helpers, so the
size ladder, palette contrast, frame and layout checks are set out explicitly
below rather than inherited.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from matplotlib.text import Text                                 # noqa: E402
from PIL import Image                                            # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from src.common import paths  # noqa: E402

REGIMES = ["random", "scaffold", "butina", "umap", "temporal"]
PRETTY = {"random": "Random", "scaffold": "Scaffold", "butina": "Butina cluster",
          "umap": "Embedding cluster", "temporal": "Temporal"}
# Grey ramp encodes severity; temporal is set apart because it is NOT on the
# ladder - 30 endpoints, and outside the monotonicity requirement, so colouring
# it as a fifth rung would assert an ordering the data does not support.
# Every value clears 3:1 against white, so a solid mark carrying the message is
# legible, and each regime also has a direct text label or axis position, so
# colour is never the only differentiator.
COLOR = {"random": "#8E8E8E", "scaffold": "#6E6E6E", "butina": "#4F4F4F",
         "umap": "#2F2F2F", "temporal": "#2B6CB0"}
META = "#6B6B6B"
BASE, ANNOT, TICK = 9, 8, 7
FINAL_W = 7.2
OUT = paths.RESULTS / "figures"


def style() -> None:
    plt.rcParams.update({
        "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": BASE, "axes.labelsize": BASE, "axes.titlesize": BASE,
        "legend.fontsize": ANNOT, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.grid": False, "axes.linewidth": 0.8,
    })


def load():
    vals, rows = {}, []
    for r in REGIMES:
        parts = [pd.read_parquet(f, columns=["shift_k5"]).shift_k5.to_numpy()
                 for f in sorted((paths.RESULTS / "shift").glob(f"*__{r}__shift.parquet"))]
        vals[r] = np.concatenate(parts)
        rows.append(dict(regime=r, n_mol=len(vals[r]), n_pairs=len(parts),
                         median=float(np.median(vals[r]))))
    audit = pd.read_csv(paths.RESULTS / "metrics" / "leakage_audit.csv")
    return vals, pd.DataFrame(rows).set_index("regime"), audit


def strip_with_median(ax, groups, series, colors, jitter=0.12) -> None:
    rng = np.random.default_rng(0)
    for i, (v, c) in enumerate(zip(series, colors)):
        ax.scatter(i + rng.uniform(-jitter, jitter, len(v)), v,
                   s=7, color=c, alpha=0.55, linewidths=0, zorder=3)
        m = float(np.median(v))
        ax.plot([i - 0.26, i + 0.26], [m, m], color=c, linewidth=1.8,
                zorder=4, solid_capstyle="butt")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.6, len(groups) - 0.4)


def panel_letter(ax, letter, dx) -> None:
    ax.text(dx, 1.03, letter, transform=ax.transAxes, fontsize=BASE + 1,
            fontweight="bold", va="bottom", ha="left")


def overlap_check(fig) -> list[tuple[str, str]]:
    """The useful part of the helper check: text bounding boxes that collide."""
    fig.canvas.draw()
    items = [t for t in fig.findobj(Text)
             if t.get_text().strip() and t.get_visible()]
    boxes = []
    for t in items:
        try:
            boxes.append((t.get_text()[:26], t.get_window_extent()))
        except Exception:                                        # noqa: BLE001
            pass
    hits = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a.overlaps(b):
                hits.append((boxes[i][0], boxes[j][0]))
    return hits


def main() -> int:
    style()
    vals, summary, audit = load()

    fig = plt.figure(figsize=(FINAL_W, 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.36)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # ---- panel a: ridgeline ----
    bins = np.linspace(0.0, 1.0, 121)
    centres = 0.5 * (bins[:-1] + bins[1:])
    for i, r in enumerate(REGIMES):
        y0 = float(len(REGIMES) - 1 - i)
        dens, _ = np.histogram(vals[r], bins=bins, density=True)
        dens = dens / dens.max() * 0.86
        ax_a.fill_between(centres, y0, y0 + dens, color=COLOR[r], alpha=0.9,
                          linewidth=0.6, edgecolor="white", zorder=3 + i)
        med = summary.loc[r, "median"]
        ax_a.plot([med, med], [y0, y0 + 0.86], color="white", linewidth=1.5,
                  zorder=20 + i, solid_capstyle="butt")
        ax_a.plot([med, med], [y0, y0 + 0.86], color="#1A1A1A", linewidth=0.7,
                  zorder=21 + i, solid_capstyle="butt")
        ax_a.text(0.015, y0 + 0.42, PRETTY[r], va="center", ha="left",
                  fontsize=BASE, zorder=30)

    ax_a.set_yticks([])
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(-0.42, float(len(REGIMES)))
    ax_a.set_xlabel("Shift: mean Tanimoto distance to 5 nearest training neighbours")
    ax_a.set_title("Pooled across endpoints, held-out molecules sit\nfurther from training as the regime hardens")
    ax_a.spines["left"].set_visible(False)
    # inside the axes: a note hanging off the left widens the tight bounding box
    # past the page width, which rule 3.7 forbids fixing by shrinking the type
    ax_a.text(0.985, 0.02,
              f"{int(summary.n_mol.sum()):,} test molecules   |   tick = pooled median",
              transform=ax_a.transAxes, ha="right", va="bottom",
              fontsize=ANNOT, color=META)

    # ---- panel b: near-duplicate fraction, one point per endpoint ----
    series = [audit.loc[audit.split == r, "pct_above_sim_0_9"].to_numpy() for r in REGIMES]
    strip_with_median(ax_b, [PRETTY[r] for r in REGIMES], series,
                      [COLOR[r] for r in REGIMES])
    ax_b.set_ylabel("Test molecules with a near-twin\nin training (%)")
    n_leaky = int((audit[audit.split == "random"].pct_above_sim_0_9 > 0).sum())
    n_rand = int((audit.split == "random").sum())
    ax_b.set_title(f"Random splits leave near-twins in training\non {n_leaky} of {n_rand} endpoints")
    # no negative tick: a negative percentage of molecules does not exist
    top = float(audit.pct_above_sim_0_9.max())
    ax_b.set_ylim(-0.6, top * 1.16)
    ax_b.set_yticks([t for t in ax_b.get_yticks() if t >= 0])
    plt.setp(ax_b.get_xticklabels(), rotation=32, ha="right")

    # the headline number sits on its own mark; the leader has to reach it
    worst = audit[audit.split == "random"].nlargest(1, "pct_above_sim_0_9").iloc[0]
    ax_b.annotate(f"{worst.pct_above_sim_0_9:.1f}%",
                  xy=(0.13, worst.pct_above_sim_0_9),
                  xytext=(0.62, worst.pct_above_sim_0_9),
                  fontsize=ANNOT, va="center", ha="left", color="#1A1A1A",
                  arrowprops=dict(arrowstyle="-", color=META, linewidth=0.6,
                                  shrinkA=0, shrinkB=2))

    panel_letter(ax_a, "a", -0.05)
    panel_letter(ax_b, "b", -0.34)

    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "fig02__leakage_audit.png"
    fig.savefig(png)
    fig.savefig(OUT / "fig02__leakage_audit.pdf")

    # ---- geometric checks, by hand ----
    hits = overlap_check(fig)
    dpi = round(Image.open(png).info.get("dpi", (0,))[0], 1) or 400
    saved_w = round(Image.open(png).size[0] / dpi, 2)
    print(f"layout check: {saved_w} in wide (target {FINAL_W} in)")
    print(f"  smallest text        : {TICK} pt at {FINAL_W} in  (floor for print is 7 pt)")
    print(f"  colliding text boxes : {len(hits)}")
    for h in hits[:12]:
        print(f"     {h[0]!r}  <->  {h[1]!r}")

    # ---- crops, for a look by eye ----
    checks = OUT / "checks"
    checks.mkdir(exist_ok=True)
    for stale in checks.glob("*.png"):
        stale.unlink()
    im = Image.open(png)
    w = round(FINAL_W * 100)
    im.resize((w, round(im.height * w / im.width))).save(checks / "whole.png")
    for letter, ax in (("a", ax_a), ("b", ax_b)):
        bb = ax.get_tightbbox(fig.canvas.get_renderer())
        box = (max(0, int(bb.x0) - 8), max(0, int(im.height - bb.y1) - 8),
               min(im.width, int(bb.x1) + 8), min(im.height, int(im.height - bb.y0) + 8))
        im.crop(box).save(checks / f"crop_{letter}.png")
    print(f"  wrote {checks}/whole.png, crop_a.png, crop_b.png")

    print("\n=== pooled summary ===")
    print(summary.round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
