"""Figure 6 - H4: does scale and pre-training buy calibration under shift?

It does not. Coverage is indistinguishable across model families (corrected
p 1.000); the language models are WORSE on accuracy and BETTER on ENCE. The
figure reports the null as a null rather than implying a relationship.

Seeds are matched to 0-2: classical models ran 5 seeds, the language models 3.
Panel C uses a per-endpoint ratio because two endpoints are on raw scales and
a pooled RMSE difference would be dominated by them.

The span annotation in A is the point of the whole figure: the entire spread
across five model families is ~0.0135, against ~0.166 across shift deciles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from src.common import paths

MATCHED_SEEDS = (0, 1, 2)
SHIFT_SPAN = 0.166          # vanilla conditional spread, h3_repair / H1
N_BOOT = 2000
RNG = np.random.default_rng(0)

ORDER = ["random", "scaffold", "butina", "umap", "temporal"]
NICE = {"random": "Random", "scaffold": "Scaffold", "butina": "Butina",
        "umap": "UMAP", "temporal": "Temporal"}
COLOR = {"rf": "#0072B2", "xgb": "#56B4E9", "dmpnn": "#009E73",
         "chemberta": "#E69F00", "molformer": "#D55E00"}
LABEL = {"rf": "Random forest", "xgb": "XGBoost", "dmpnn": "D-MPNN",
         "chemberta": "ChemBERTa-2", "molformer": "MoLFormer-XL"}


def boot_ci(v):
    v = np.asarray(v, dtype=float); v = v[np.isfinite(v)]
    if v.size < 3:
        return np.nan, np.nan, np.nan
    dr = np.array([RNG.choice(v, v.size, replace=True).mean() for _ in range(N_BOOT)])
    return float(v.mean()), *np.percentile(dr, [2.5, 97.5])


def main() -> None:
    d = pd.read_csv(paths.RESULTS / "metrics" / "h4_scale_vs_calibration.csv")
    d = d[d.seed.isin(MATCHED_SEEDS)].copy()
    print(f"matched to seeds {MATCHED_SEEDS}: {len(d):,} rows | "
          f"{d.endpoint_id.nunique()} endpoints")
    print(d.groupby(["family", "model"]).size().to_string())

    splits = [s for s in ORDER if s in set(d["split"])]
    models = [m for m in COLOR if m in set(d.model)]

    # per-endpoint RMSE ratio against the classical mean on the same cell
    cls = (d[d.family == "classical"]
           .groupby(["endpoint_id", "split"], as_index=False)["rmse"].mean()
           .rename(columns={"rmse": "rmse_classical"}))
    rat = d.merge(cls, on=["endpoint_id", "split"], how="left")
    rat["ratio"] = rat["rmse"] / rat["rmse_classical"]

    # The headline span, in the locked convention: span across MODELS within a
    # regime, maximised over regimes. Pooling across regimes first averages the
    # differences away and understates it (0.0038), which would flatter the
    # claim this figure is making.
    by = d.groupby(["split", "model"])["coverage_0.10"].mean().unstack()
    per_split = (by.max(axis=1) - by.min(axis=1))
    span = float(per_split.max())
    print(f"\nper-regime across-model span:\n{per_split.to_string()}")
    print(f"max {span:.4f} (locked 0.0135) vs shift span {SHIFT_SPAN:.3f} "
          f"({SHIFT_SPAN/span:.1f}x)")
    if abs(span - 0.0135) > 5e-4:
        raise SystemExit(
            f"REFUSING TO DRAW: across-model span {span:.4f} does not reproduce "
            f"the locked H4 value 0.0135.")

    mpl.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(7.2, 3.0),
                                        constrained_layout=True)
    x = np.arange(len(splits))
    offs = np.linspace(-0.26, 0.26, len(models))

    for off, m in zip(offs, models):
        for ax, frame, col in ((axA, d, "coverage_0.10"), (axB, d, "ence"),
                               (axC, rat, "ratio")):
            mu, lo, hi = [], [], []
            for sp in splits:
                cell = frame[(frame["split"] == sp) & (frame.model == m)]
                a, b, c = boot_ci(cell.groupby("endpoint_id")[col].mean())
                mu.append(a); lo.append(b); hi.append(c)
            mu = np.array(mu)
            ax.errorbar(x + off, mu, yerr=[mu - np.array(lo), np.array(hi) - mu],
                        fmt="o", ms=3.2, lw=0, elinewidth=1.0, capsize=1.6,
                        color=COLOR[m], ecolor=COLOR[m], zorder=3)

    axA.axhline(0.90, color="0.3", lw=1.0, ls=(0, (4, 3)), zorder=1)
    axA.set_ylabel("empirical coverage  (nominal 0.90)")
    axA.set_title("Coverage: no family effect", pad=4)
    axA.annotate(f"span across models  {span:.4f}\nspan across shift  {SHIFT_SPAN:.3f}   ({SHIFT_SPAN/span:.0f}x)",
                 xy=(0.02, 0.04), xycoords="axes fraction", fontsize=6.5,
                 color="0.25", va="bottom")

    axB.set_ylabel("ENCE  (lower is better)")
    axB.set_title("Calibration: language models win", pad=4)

    axC.axhline(1.0, color="0.3", lw=1.0, ls=(0, (4, 3)), zorder=1)
    axC.set_ylabel("RMSE relative to classical mean")
    axC.set_title("Accuracy: language models lose", pad=4)

    for ax in (axA, axB, axC):
        ax.set_xticks(x)
        ax.set_xticklabels([NICE.get(s, s) for s in splits], rotation=30, ha="right")
        ax.set_xlim(-0.5, len(splits) - 0.5)
        ax.margins(y=0.12)

    handles = [mpl.lines.Line2D([], [], color=COLOR[m], marker="o", ms=3.2,
                                lw=0, label=LABEL[m]) for m in models]
    fig.legend(handles=handles, frameon=False, ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, -0.11), handlelength=1.0, columnspacing=1.2)

    out = paths.RESULTS / "figures"; out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out / f"fig06__scale_calibration.{ext}"
        fig.savefig(p); print(f"wrote {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
