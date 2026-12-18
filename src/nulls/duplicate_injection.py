"""Phase 8.3: duplicate-injection null control.

Known near-duplicates are leaked into the training set of real, frozen splits
and the Phase 3 audit is re-run against the result.

What this can and cannot establish. The audit computes maximum Tanimoto
similarity from each test molecule to the training set, so a molecule injected
at similarity 0.92 is detected by arithmetic - there is no statistical question
to answer. What it validates is the CODE PATH end to end: that the audit reads
the right train and test index sets, unpacks the packed fingerprints correctly,
chunks without dropping rows, and applies its threshold the way the Phase 3
report claims. An indexing bug there would have silently understated leakage
across the whole project.

Two arms, because detection alone is only half a validation:
  - positive: partners injected at similarity at or above 0.90 must be caught
  - negative: partners injected BELOW 0.90 must not raise the flag, and
    un-injected test molecules must keep their original status

The negative arm is not in the plan. Without it, an audit that flagged
everything would score 100% detection and look perfect.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.common import paths
from src.splits import similarity as SIM
from src.models import schema as S

OUT = paths.RESULTS / "metrics" / "null_duplicate_injection.csv"
FEAT = paths.ARTIFACTS / "features"
THRESHOLD = 0.90
EPS = 1e-9   # Tanimoto is a ratio of integers; exact 0.9 lands just below in float
BANDS = [(0.95, 1.01), (0.90, 0.95), (0.85, 0.90), (0.80, 0.85)]
N_PER_BAND = 10
SOLO = True   # inject one partner at a time: a batch lets one molecule's
              # partner be a near-duplicate of ANOTHER picked test molecule
RNG = np.random.default_rng(0)


def bits_for(eid: str) -> np.ndarray:
    side = json.loads((FEAT / f"{eid}__features.json").read_text())
    packed = np.load(FEAT / f"{eid}__ecfp4.npy")
    return np.unpackbits(packed, axis=1, bitorder="big")[:, :side["n_bits"]]


def max_sim_to_train(test_bits, train_bits) -> np.ndarray:
    """The audit's own computation, via the Phase 3 similarity module."""
    out = np.zeros(len(test_bits))
    for i in range(0, len(test_bits), SIM.CHUNK):
        blk = SIM.tanimoto_block(test_bits[i:i + SIM.CHUNK], train_bits)
        out[i:i + SIM.CHUNK] = blk.max(axis=1)
    return out


def main() -> None:
    sizes = pd.read_csv(paths.RESULTS / "metrics" / "split_sizes.csv")
    pairs = sizes[sizes.n_units.notna()][["endpoint_id", "split"]].drop_duplicates()
    # a spread of regimes and sizes, not the whole grid: this is an integration
    # test of one function, not a sweep
    sel = (pairs.groupby("split", group_keys=False)
           .apply(lambda g: g.sample(min(3, len(g)), random_state=0), include_groups=False)
           .join(pairs[["split"]]).reset_index(drop=True))
    sel = pairs.merge(sel[["endpoint_id"]].drop_duplicates(), on="endpoint_id")
    sel = sel.groupby("split", group_keys=False).head(3)
    print(f"  {len(sel)} endpoint-split pairs across {sel.split.nunique()} regimes",
          flush=True)

    rows = []
    for pair in sel.itertuples():
        eid, split = pair.endpoint_id, pair.split
        spec = S.load_split(eid, split)
        tr = np.asarray(spec["indices"]["train"])
        te = np.asarray(spec["indices"]["test"])
        bits = bits_for(eid)
        base = max_sim_to_train(bits[te], bits[tr])
        base_flag = base >= THRESHOLD

        # candidates to inject: molecules in the endpoint that are NOT in train
        pool = np.setdiff1d(np.arange(len(bits)), tr)
        for lo, hi in BANDS:
            # pick test molecules not already flagged, and a partner in-band
            cand = np.where(~base_flag)[0]
            RNG.shuffle(cand)
            picks, partners, sims = [], [], []
            for ti in cand:
                if len(picks) >= N_PER_BAND:
                    break
                s = SIM.tanimoto_block(bits[te[ti]][None, :], bits[pool])[0]
                ok = np.where((s >= lo) & (s < hi) & (pool != te[ti]))[0]
                if len(ok):
                    j = int(ok[np.argmax(s[ok])])
                    picks.append(ti); partners.append(int(pool[j])); sims.append(float(s[j]))
            if not picks:
                rows.append({"endpoint_id": eid, "split": split, "band_lo": lo,
                             "band_hi": hi, "n_injected": 0, "n_detected": 0,
                             "detection_rate": np.nan, "detection_rate_eps": np.nan,
                             "mean_injected_sim": np.nan,
                             "false_positives": 0, "n_clean": 0})
                continue
            det = det_eps = fp = n_clean = 0
            for ti, pj in zip(picks, partners):
                tr2 = np.concatenate([tr, [pj]])
                nm = max_sim_to_train(bits[te], bits[tr2])
                det += int(nm[ti] >= THRESHOLD)
                det_eps += int(nm[ti] >= THRESHOLD - EPS)
                clean = np.setdiff1d(np.arange(len(te)), np.array([ti]))
                fp += int(((nm[clean] >= THRESHOLD) & ~base_flag[clean]).sum())
                n_clean += len(clean)
            rows.append({"endpoint_id": eid, "split": split, "band_lo": lo,
                         "band_hi": hi, "n_injected": len(picks), "n_detected": det,
                         "detection_rate": det / len(picks),
                         "detection_rate_eps": det_eps / len(picks),
                         "mean_injected_sim": float(np.mean(sims)),
                         "false_positives": fp, "n_clean": n_clean})
        del bits
        print(f"  {eid:24s} {split:9s} done", flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False)
    print("\n=== DETECTION BY INJECTED SIMILARITY BAND ===")
    g = t[t.n_injected > 0].groupby(["band_lo", "band_hi"]).agg(
        pairs=("endpoint_id", "size"), injected=("n_injected", "sum"),
        detected=("n_detected", "sum"), mean_sim=("mean_injected_sim", "mean"),
        rate_eps=("detection_rate_eps", "mean"))
    g["rate"] = g.detected / g.injected
    print(g.round(4).to_string())
    pos = g.loc[g.index.get_level_values("band_lo") >= 0.90]
    neg = g.loc[g.index.get_level_values("band_lo") < 0.90]
    pr = pos.detected.sum() / pos.injected.sum() if pos.injected.sum() else np.nan
    nr = neg.detected.sum() / neg.injected.sum() if neg.injected.sum() else np.nan
    print(f"\n  POSITIVE arm (injected at >= 0.90): {pr:.4f} detected  "
          f"{'PASS' if pr >= 0.95 else 'FAIL'} against the 0.95 bar")
    print(f"  NEGATIVE arm (injected below 0.90): {nr:.4f} flagged  "
          f"{'PASS' if nr <= 0.05 else 'FAIL'} - a detector that flags "
          f"everything is not a detector")
    print(f"  false positives on un-injected molecules: "
          f"{int(t.false_positives.sum())} of {int(t.n_clean.sum()):,}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
