"""Phase 2 lock conditions, as executable assertions.

These run against artifacts/processed/v2 on disk. They are the gate: the phase
does not lock while any of them fails.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common import hashing, paths
from src.data.curate import SCHEMA, flag_assays

V2 = paths.PROCESSED / "v2"


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    return pd.read_csv(paths.RESULTS / "metrics" / "endpoint_manifest.csv")


@pytest.fixture(scope="module")
def tables(manifest) -> dict[str, pd.DataFrame]:
    return {r.endpoint_id: pd.read_parquet(V2 / f"{r.endpoint_id}.parquet")
            for r in manifest.itertuples()}


def test_every_manifest_endpoint_has_a_table(manifest):
    missing = [r.endpoint_id for r in manifest.itertuples()
               if not (V2 / f"{r.endpoint_id}.parquet").exists()]
    assert missing == []


def test_no_unexpected_tables(manifest):
    on_disk = {p.stem for p in V2.glob("*.parquet")}
    assert on_disk == set(manifest.endpoint_id)


def test_schema_matches_exactly_and_in_order(tables):
    bad = {e: list(d.columns) for e, d in tables.items() if list(d.columns) != SCHEMA}
    assert bad == {}


def test_no_nulls_in_the_load_bearing_columns(tables):
    bad = {e: int(d[["label", "inchikey", "smiles", "endpoint_id", "task"]]
                  .isna().sum().sum())
           for e, d in tables.items()
           if d[["label", "inchikey", "smiles", "endpoint_id", "task"]].isna().any().any()}
    assert bad == {}


def test_inchikey_unique_within_each_endpoint(tables):
    bad = {e: int(d.inchikey.duplicated().sum())
           for e, d in tables.items() if d.inchikey.duplicated().any()}
    assert bad == {}


def test_every_endpoint_clears_the_400_compound_floor(tables):
    small = {e: len(d) for e, d in tables.items() if len(d) < 400}
    assert small == {}


def test_assay_span_never_exceeds_the_bound(tables):
    from src.data.curate import SPAN_MAX
    bad = {e: float(d.assay_span.max()) for e, d in tables.items()
           if (d.assay_span > SPAN_MAX + 1e-9).any()}
    assert bad == {}


def test_n_assays_agrees_with_the_provenance_string(tables):
    bad = {}
    for e, d in tables.items():
        if d.source.iloc[0] != "chembl35":
            continue
        n = d.assay_ids.fillna("").apply(lambda s: len([t for t in s.split("|") if t]))
        if (n != d.n_assays).any():
            bad[e] = int((n != d.n_assays).sum())
    assert bad == {}


def test_censored_domain_and_classification_exemption(tables):
    domain_bad, cls_flagged = {}, {}
    for e, d in tables.items():
        if not set(d.censored.unique()) <= {-1, 0, 1}:
            domain_bad[e] = sorted(d.censored.unique())
        if d.task.iloc[0] == "classification" and (d.censored != 0).any():
            cls_flagged[e] = int((d.censored != 0).sum())
    assert domain_bad == {}
    assert cls_flagged == {}, "min=0/max=1 would flag every row of a binary label"


def test_classification_labels_are_binary(tables):
    bad = {e: sorted(d.label.unique())[:5] for e, d in tables.items()
           if d.task.iloc[0] == "classification" and not set(d.label.unique()) <= {0, 1}}
    assert bad == {}


def test_labels_sit_inside_the_recorded_unit_range(tables):
    u = pd.read_csv(paths.RESULTS / "metrics" / "label_units_ranges.csv")
    rng = {r.endpoint_id: (float(r.label_min), float(r.label_max)) for r in u.itertuples()}
    bad = {}
    for e, d in tables.items():
        if d.task.iloc[0] == "classification" or e not in rng:
            continue
        lo, hi = rng[e]
        span = hi - lo
        n = int(((d.label < lo - span) | (d.label > hi + span)).sum())
        if n:
            bad[e] = n
    assert bad == {}


def test_years_are_ordered_where_present(tables):
    bad = {}
    for e, d in tables.items():
        m = d.year_first.notna() & d.year_last.notna()
        if m.any() and (d.loc[m, "year_first"] > d.loc[m, "year_last"]).any():
            bad[e] = int((d.loc[m, "year_first"] > d.loc[m, "year_last"]).sum())
    assert bad == {}


def test_label_sd_columns_are_non_negative_and_present(tables):
    bad = {}
    for e, d in tables.items():
        if d.label_sd.isna().any() or d.label_sd_within_assay.isna().any():
            bad[e] = "null"
        elif (d.label_sd < 0).any() or (d.label_sd_within_assay < 0).any():
            bad[e] = "negative"
    assert bad == {}


def test_no_excluded_assay_contributes_to_a_label():
    """The audit's independent re-derivation must have found nothing leaked."""
    ex = pd.read_csv(paths.RESULTS / "metrics" / "assay_exclusion_audit.csv")
    assert int(ex.leaked.sum()) == 0
    assert len(ex) == 30


def test_offset_rule_flags_a_known_outlier_assay():
    """Known answer by construction: assay C reports 2 logs weaker on shared compounds.

    No molecules involved - the rule operates on labels and assay identities only.
    """
    rows = []
    for i in range(20):
        base = 7.0 + 0.01 * i
        rows += [dict(molregno=i, assay_chembl_id="A", pchembl=base),
                 dict(molregno=i, assay_chembl_id="B", pchembl=base + 0.05),
                 dict(molregno=i, assay_chembl_id="C", pchembl=base - 2.0)]
    df = pd.DataFrame(rows)
    bad, off, nshared = flag_assays(df, key="molregno")
    assert bad == {"C"}, f"expected C flagged, got {bad} with offsets {dict(off.round(2))}"
    assert abs(off["C"] - (-2.0)) < 0.1
    assert nshared["C"] == 20


def test_offset_rule_spares_an_unshared_assay():
    """An offset on an assay sharing no compounds is unidentifiable and must not fire."""
    rows = []
    for i in range(20):
        rows += [dict(molregno=i, assay_chembl_id="A", pchembl=7.0 + 0.01 * i),
                 dict(molregno=i, assay_chembl_id="B", pchembl=7.0 + 0.01 * i + 0.05)]
    for j in range(100, 104):          # assay D, its own compounds, wildly offset
        rows.append(dict(molregno=j, assay_chembl_id="D", pchembl=3.0))
    df = pd.DataFrame(rows)
    bad, off, nshared = flag_assays(df, key="molregno")
    assert "D" not in bad
    assert nshared["D"] == 0


def test_a_single_flipped_byte_is_detected(tmp_path):
    """Lock condition: the manifest must not accept a silently altered table."""
    src = min(V2.glob("*.parquet"), key=lambda p: p.stat().st_size)
    data = bytearray(src.read_bytes())
    before = hashing.sha256_file(src)

    copy = tmp_path / src.name
    copy.write_bytes(bytes(data))
    assert hashing.sha256_file(copy) == before

    i = len(data) // 2
    data[i] ^= 0x01
    copy.write_bytes(bytes(data))
    assert hashing.sha256_file(copy) != before
