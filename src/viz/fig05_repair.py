"""Figure 5 - repair effectiveness, and what each repair costs.

A: conditional spread. The H3 statistic. Vanilla sits far above zero; only
   mondrian_shift collapses to it. The normalised variants overshoot to
   equally-wrong negative values, which is why H3 is tested on |spread| -
   on signed spread, overshooting scores as improvement.
   ens_sd has no conditional spread in h3_repair and is omitted from A.

B: coverage gain, as reported (open) and among finitely-predicted molecules
   (filled). Only `weighted` abstains (frac_inf > 0), so only its markers
   separate. On umap it reports +0.0161 while refusing 19.0% of molecules;
   among those it actually predicts the gain is -0.0117.

C: mean interval width relative to vanilla - the price of each repair.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from src.common import paths

ALPHA = 0.10
ORDER = ["random", "scaffold", "butina", "umap", "temporal"]
NICE = {"random": "Random", "scaffold": "Scaffold", "butina": "Butina",
        "umap": "UMAP", "temporal": "Temporal"}
COLOR = {"vanilla": "#444444", "mondrian_shift": "#009E73", "weighted": "#0072B2",
         "shift_k5": "#E69F00", "guo_sim": "#D55E00", "ens_sd": "#CC79A7"}
LABEL = {"vanilla": "Vanilla", "mondrian_shift": "Mondrian (shift)",
         "weighted": "Covariate-shift weighted", "shift_k5": "Normalised (shift)",
         "guo_sim": "Normalised (Guo)", "ens_sd": "Normalised (ensemble SD)"}


def series(d, variant, col):
    t = d[d.variant == variant].set_index("split")
    return np.array([t[col].get(s, np.nan) for s in SPLITS], dtype=float)


def main() -> None:
    d = pd.read_csv(paths.RESULTS / "metrics" / "h3_repair.csv")
    d = d[np.isclose(d.alpha, ALPHA)].copy()
    global SPLITS
    SPLITS = [s for s in ORDER if s in set(d["split"])]
    print(f"{len(d)} rows at alpha={ALPHA} | variants {sorted(d.variant.unique())}")
    ab = d[d.frac_inf > 0]
    print("abstaining cells:",
          ab[["variant", "split", "frac_inf"]].to_string(index=False) or "none")

    mpl.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(7.2, 3.0),
                                        constrained_layout=True)
    x = np.arange(len(SPLITS))

    # --- A: conditional spread -------------------------------------------
    for v in COLOR:
        y = series(d, v, "cond_spread")
        if np.all(np.isnan(y)):
            continue
        axA.plot(x, y, color=COLOR[v], lw=1.4, marker="o", ms=3.2, mew=0,
                 zorder=3 if v != "vanilla" else 2)
    axA.axhline(0, color="0.3", lw=1.0, ls=(0, (4, 3)), zorder=1)
    axA.set_ylabel("conditional coverage spread")
    axA.set_title("Repair: spread toward zero", pad=4)

    # --- B: gain, as reported vs among finite ----------------------------
    for v in COLOR:
        if v == "vanilla":
            continue
        rep, fin = series(d, v, "gain_as_reported"), series(d, v, "gain_among_finite")
        gap = np.abs(rep - fin) > 1e-6
        axB.plot(x[gap], rep[gap], color=COLOR[v], marker="o", ms=4.2,
                 mfc="white", mew=1.2, lw=0, zorder=4)
        for xi, a, b in zip(x[gap], rep[gap], fin[gap]):
            axB.plot([xi, xi], [a, b], color=COLOR[v], lw=1.0, zorder=3)
        axB.plot(x, fin, color=COLOR[v], lw=1.4, marker="o", ms=3.2, mew=0, zorder=3)
    axB.axhline(0, color="0.3", lw=1.0, ls=(0, (4, 3)), zorder=1)
    axB.set_ylabel("coverage gain over vanilla")
    axB.set_title("Gain, and what abstention hides", pad=4)
    w_umap = d[(d.variant == "weighted") & (d["split"] == "umap")]
    if not w_umap.empty and "umap" in SPLITS:
        r = w_umap.iloc[0]
        axB.annotate(f"{r.frac_inf:.0%} refused", xy=(SPLITS.index("umap"), r.gain_as_reported),
                     xytext=(-6, 9), textcoords="offset points", fontsize=6.5,
                     color=COLOR["weighted"], ha="right")

    # --- C: width ratio ---------------------------------------------------
    for v in COLOR:
        if v == "vanilla":
            continue
        axC.plot(x, series(d, v, "width_ratio"), color=COLOR[v], lw=1.4,
                 marker="o", ms=3.2, mew=0, zorder=3)
    axC.axhline(1.0, color="0.3", lw=1.0, ls=(0, (4, 3)), zorder=1)
    axC.set_ylabel("mean width relative to vanilla")
    axC.set_title("Cost: wider intervals", pad=4)

    for ax in (axA, axB, axC):
        ax.set_xticks(x)
        ax.set_xticklabels([NICE.get(s, s) for s in SPLITS], rotation=30, ha="right")
        ax.set_xlim(-0.4, len(SPLITS) - 0.6)
        ax.margins(y=0.12)

    handles = [mpl.lines.Line2D([], [], color=COLOR[v], lw=1.4, marker="o",
                                ms=3.2, label=LABEL[v]) for v in COLOR]
    handles.append(mpl.lines.Line2D([], [], color="0.3", lw=0, marker="o", ms=4.2,
                                    mfc="white", mew=1.2, label="as reported"))
    fig.legend(handles=handles, frameon=False, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.13), handlelength=1.3, columnspacing=1.2)

    out = paths.RESULTS / "figures"; out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out / f"fig05__repair.{ext}"
        fig.savefig(p); print(f"wrote {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
