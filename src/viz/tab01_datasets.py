"""Table 1 - dataset characteristics, one row per endpoint.

Compound counts, label range and year span come from the frozen processed
tables; noise estimates from label_noise_estimates.csv. Nothing is recomputed
from raw data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from src.common import paths


def main() -> None:
    proc = paths.ROOT / "artifacts" / "processed" / "v2"
    noise = pd.read_csv(paths.RESULTS / "metrics" / "label_noise_estimates.csv")

    rows = []
    for f in sorted(proc.glob("*.parquet")):
        d = pd.read_parquet(f, columns=["endpoint_id", "source", "label", "task",
                                        "censored", "assay_type", "n_assays",
                                        "year_first", "year_last"])
        eid = d.endpoint_id.iloc[0]
        at = d.assay_type.value_counts()
        yrs = pd.concat([d.year_first, d.year_last]).dropna()
        rows.append({
            "endpoint_id": eid,
            "source": d.source.iloc[0],
            "task": d.task.iloc[0],
            "n_compounds": len(d),
            "label_min": float(d.label.min()),
            "label_max": float(d.label.max()),
            "assay_type": at.index[0] if len(at) else "--",
            "n_assay_types": int(at.size),
            "year_first": int(yrs.min()) if len(yrs) else np.nan,
            "year_last": int(yrs.max()) if len(yrs) else np.nan,
            "pct_censored": 100.0 * float((d.censored != 0).mean()),
        })
    t = pd.DataFrame(rows).merge(
        noise[["endpoint_id", "label_units", "noise_estimate",
               "noise_ci_lo", "noise_ci_hi", "noise_quality"]],
        on="endpoint_id", how="left")
    t = t.sort_values(["task", "endpoint_id"]).reset_index(drop=True)

    out = paths.RESULTS / "tables"; out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "table1__datasets.csv", index=False)

    def esc(s):
        return str(s).replace("_", r"\_")

    tex = ["\\begin{tabular}{llrrrlr}", "\\toprule",
           "Endpoint & Task & $n$ & Label range & Years & Units & "
           "Noise \\\\", "\\midrule"]
    for _, r in t.iterrows():
        yr = ("--" if not np.isfinite(r.year_first)
              else f"{int(r.year_first)}--{int(r.year_last)}")
        ns = ("--" if not np.isfinite(r.noise_estimate)
              else f"{r.noise_estimate:.3f}")
        tex.append(f"{esc(r.endpoint_id)} & {r.task[:4]} & {r.n_compounds:,} & "
                   f"{r.label_min:.2f}--{r.label_max:.2f} & {yr} & "
                   f"{esc(r.label_units if isinstance(r.label_units, str) else '--')} & "
                   f"{ns} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out / "table1__datasets.tex").write_text("\n".join(tex) + "\n")

    print(t.to_string(index=False, max_colwidth=16,
                      float_format=lambda v: f"{v:.3f}"))
    print(f"\n{len(t)} endpoints | wrote {out/'table1__datasets.csv'} and .tex")


if __name__ == "__main__":
    main()
