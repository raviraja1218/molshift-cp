"""Figure 4 - the headline: empirical coverage against shift decile.

Reads only frozen artefacts and imports the analysis estimator itself
(src.conformal.h1.run_slopes) rather than reimplementing it, so the figure
and the manuscript cannot report different slopes.

Curves are the mean across runs of per-decile coverage; deciles hold nearly
equal n by construction, so this matches the weighting inside wls_slope.
Bootstrap resamples endpoints, the unit of independence.

LIMITATION: coverage_by_shift_decile.csv is a Phase 6 artefact and holds only
rf, xgb and dmpnn. No decile-resolved coverage exists for the language models
(conformal_lm/coverage_chemberta.csv has no decile column), so H4 was tested
on marginal coverage, not on this gradient. The caption must say so.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from src.common import paths
from src.conformal.h1 import run_slopes

ALPHA, VARIANT, CONVENTION = 0.10, "vanilla", "within_split"
H1_SLOPE, H1_RUNS, TOL = -0.015114, 2790, 1e-5
N_BOOT = 1000
RNG = np.random.default_rng(0)

ORDER = ["random", "scaffold", "butina", "umap", "temporal"]
NICE = {"random": "Random", "scaffold": "Scaffold", "butina": "Butina cluster",
        "umap": "UMAP cluster", "temporal": "Temporal"}
COLOR = {"rf": "#0072B2", "xgb": "#56B4E9", "dmpnn": "#009E73"}
LABEL = {"rf": "Random forest", "xgb": "XGBoost", "dmpnn": "D-MPNN"}


def load() -> pd.DataFrame:
    d = pd.read_csv(paths.RESULTS / "metrics" / "coverage_by_shift_decile.csv")
    d = d[(d["variant"] == VARIANT) & np.isclose(d["alpha"], ALPHA)
          & (d["decile_convention"] == CONVENTION)].copy()
    print(f"kept {len(d):,} rows | {d.endpoint_id.nunique()} endpoints | "
          f"models {sorted(d.model.unique())}")
    return d


def curve(cell: pd.DataFrame):
    """Mean per-decile coverage across runs, with a cluster bootstrap over endpoints."""
    w = (cell.pivot_table(index=["endpoint_id", "split", "model", "seed"],
                          columns="decile", values="coverage")
             .sort_index(axis=1))
    y = w.to_numpy(dtype=float)
    eps = w.index.get_level_values("endpoint_id").to_numpy()
    uniq = np.unique(eps)
    rows_for = [np.flatnonzero(eps == e) for e in uniq]

    point = np.nanmean(y, axis=0)
    draws = np.empty((N_BOOT, y.shape[1]))
    for b in range(N_BOOT):
        pick = RNG.integers(0, len(uniq), len(uniq))
        draws[b] = np.nanmean(y[np.concatenate([rows_for[i] for i in pick])], axis=0)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return point, lo, hi


def main() -> None:
    d = load()

    sl = run_slopes(d)
    got = float(np.nanmean(sl.slope))
    print(f"self-check: {len(sl)} runs (locked {H1_RUNS}), "
          f"mean slope {got:+.6f} (locked {H1_SLOPE:+.6f})")
    if len(sl) != H1_RUNS or abs(got - H1_SLOPE) > TOL:
        raise SystemExit(
            "REFUSING TO DRAW: this figure's data does not reproduce the locked "
            f"H1 result ({len(sl)} runs / {got:+.6f} vs {H1_RUNS} / {H1_SLOPE:+.6f}).")

    mpl.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    splits = [s for s in ORDER if s in set(d["split"])]
    models = [m for m in COLOR if m in set(d["model"])]
    fig, axes = plt.subplots(1, len(splits), figsize=(7.2, 2.95),
                             sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    x = np.arange(10)

    for ax, sp in zip(axes, splits):
        ax.axhline(1 - ALPHA, color="0.3", lw=1.0, ls=(0, (4, 3)), zorder=1)
        for m in models:
            cell = d[(d["split"] == sp) & (d["model"] == m)]
            if cell.empty:
                continue
            pt, lo, hi = curve(cell)
            ax.fill_between(x, lo, hi, color=COLOR[m], alpha=0.15, lw=0, zorder=2)
            ax.plot(x, pt, color=COLOR[m], lw=1.6, marker="o", ms=2.6, mew=0, zorder=3)
        s_sp = float(np.nanmean(run_slopes(d[d["split"] == sp]).slope))
        ax.set_title(f"{NICE.get(sp, sp)}\nslope {s_sp:+.4f}", pad=4, fontsize=8)
        ax.set_xticks([0, 3, 6, 9]); ax.set_xlim(-0.5, 9.5); ax.margins(y=0.08)

    axes[0].set_ylabel("empirical coverage  (nominal 0.90)")
    fig.supxlabel("distribution-shift decile   (0 = most similar to training)",
                  fontsize=8)
    handles = [mpl.lines.Line2D([], [], color=COLOR[m], lw=1.6, label=LABEL[m])
               for m in models]
    axes[-1].legend(handles=handles, frameon=False, loc="lower left",
                    borderaxespad=0.2, handlelength=1.4, labelspacing=0.25)

    out = paths.RESULTS / "figures"; out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out / f"fig04__coverage_vs_shift.{ext}"
        fig.savefig(p); print(f"wrote {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
