"""Figure 3 - point accuracy by model family across the five split regimes.

Regression: RMSE relative to the same endpoint's random-split RMSE. Absolute
RMSE cannot be pooled - endpoints sit on different label scales and the two
raw-scale endpoints would dominate any average. Ratio >1 means worse than the
random-split baseline.

Classification: AUROC directly; it is already comparable across endpoints.

Unit of independence is the endpoint, so the bootstrap resamples endpoints.
Seeds are averaged within a run first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from src.common import paths

N_BOOT = 2000
RNG = np.random.default_rng(0)
ORDER = ["random", "scaffold", "butina", "umap", "temporal"]
NICE = {"random": "Random", "scaffold": "Scaffold", "butina": "Butina",
        "umap": "UMAP", "temporal": "Temporal"}
COLOR = {"rf": "#0072B2", "xgb": "#56B4E9", "dmpnn": "#009E73"}
LABEL = {"rf": "Random forest", "xgb": "XGBoost", "dmpnn": "D-MPNN"}


def boot_mean(by_endpoint: pd.Series):
    """Mean with a 95% bootstrap interval, resampling endpoints."""
    v = by_endpoint.to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return np.nan, np.nan, np.nan
    draws = np.array([np.mean(RNG.choice(v, v.size, replace=True))
                      for _ in range(N_BOOT)])
    return float(v.mean()), *np.percentile(draws, [2.5, 97.5])


def main() -> None:
    d = pd.read_csv(paths.RESULTS / "metrics" / "p4_accuracy.csv")
    print(f"{len(d):,} rows | {d.endpoint_id.nunique()} endpoints | "
          f"tasks {d.task.value_counts().to_dict()}")

    # average seeds within each (endpoint, split, model)
    g = (d.groupby(["endpoint_id", "split", "model", "task"], as_index=False)
           .agg(rmse=("rmse_measured", "mean"), auroc=("auroc_measured", "mean")))

    reg = g[g.task == "regression"].copy()
    base = (reg[reg["split"] == "random"]
            .set_index(["endpoint_id", "model"])["rmse"])
    reg["ratio"] = reg["rmse"] / reg.set_index(["endpoint_id", "model"]).index.map(base)
    clf = g[g.task != "regression"].copy()
    print(f"regression endpoints {reg.endpoint_id.nunique()} | "
          f"classification {clf.endpoint_id.nunique()}")

    mpl.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.2, 2.9),
                                   constrained_layout=True)

    models = [m for m in COLOR if m in set(g.model)]
    offs = np.linspace(-0.22, 0.22, len(models))

    for ax, frame, col, ylab, ref in (
        (axL, reg, "ratio", "RMSE relative to random split", 1.0),
        (axR, clf, "auroc", "AUROC", 0.5),
    ):
        splits = [s for s in ORDER if s in set(frame["split"])]
        for off, m in zip(offs, models):
            xs, ys, los, his = [], [], [], []
            for i, sp in enumerate(splits):
                cell = frame[(frame["split"] == sp) & (frame.model == m)]
                mu, lo, hi = boot_mean(cell.groupby("endpoint_id")[col].mean())
                xs.append(i + off); ys.append(mu); los.append(lo); his.append(hi)
            ys = np.array(ys)
            ax.errorbar(xs, ys, yerr=[ys - np.array(los), np.array(his) - ys],
                        fmt="o", ms=3.4, lw=0, elinewidth=1.1, capsize=1.8,
                        color=COLOR[m], ecolor=COLOR[m], zorder=3)
        ax.axhline(ref, color="0.4", lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.set_xticks(range(len(splits)))
        ax.set_xticklabels([NICE.get(s, s) for s in splits])
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.5, len(splits) - 0.5)
        ax.margins(y=0.14)

    axL.set_title("Regression", pad=4)
    axR.set_title("Classification", pad=4)
    handles = [mpl.lines.Line2D([], [], color=COLOR[m], marker="o", ms=3.4,
                                lw=0, label=LABEL[m]) for m in models]
    axL.legend(handles=handles, frameon=False, loc="upper left",
               handlelength=1.0, labelspacing=0.25, borderaxespad=0.2)

    out = paths.RESULTS / "figures"; out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out / f"fig03__accuracy_by_split.{ext}"
        fig.savefig(p); print(f"wrote {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
