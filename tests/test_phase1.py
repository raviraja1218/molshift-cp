"""Phase 1 validation: properties of the utilities, not of the code that wrote them."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.common import hashing, manifest, paths, seeds


# --- paths -----------------------------------------------------------------

def test_root_resolves_to_project():
    assert (paths.ROOT / "src" / "common").is_dir()
    assert (paths.ROOT / "env").is_dir()


@pytest.mark.skipif(
    not paths.DATA_RAW.exists(),
    reason="local dataset symlink; cannot exist in a fresh clone",
)
def test_dataset_symlink_resolves_and_is_readable():
    paths.assert_layout()
    target = paths.DATA_RAW.resolve()
    assert target == Path.home() / "Research" / "Datasets" / "MolShiftCP"
    list(target.iterdir())  # must be listable; empty is fine before Phase 2


def test_artifact_name_matches_the_convention():
    assert (
        paths.artifact_name("CHEMBL204", "butina", "dmpnn", 3)
        == "CHEMBL204__butina__dmpnn__seed03__predictions.parquet"
    )
    assert paths.figure_name(4, "coverage_vs_shift") == "fig04__coverage_vs_shift.pdf"
    stem = paths.artifact_name("CHEMBL204", "umap", "rf", 11).split(".")[0]
    assert stem.split("__") == ["CHEMBL204", "umap", "rf", "seed11", "predictions"]


# --- hashing ---------------------------------------------------------------

def test_sha256_is_stable_and_content_sensitive(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"molshift")
    first = hashing.sha256_file(f)
    assert first == hashing.sha256_file(f)
    f.write_bytes(b"molshifu")
    assert hashing.sha256_file(f) != first


def test_sha256_handles_a_file_larger_than_one_chunk(tmp_path):
    f = tmp_path / "big.bin"
    f.write_bytes(b"x" * (3 * hashing.CHUNK + 17))
    assert len(hashing.sha256_file(f)) == 64


def test_env_hash_is_deterministic():
    assert hashing.env_hash() == hashing.env_hash()


# --- manifest: the round trip ----------------------------------------------

@pytest.fixture
def fake_phase(tmp_path, monkeypatch):
    """A throwaway project root, so no test ever touches real artefacts."""
    (tmp_path / "env").mkdir()
    (tmp_path / "env" / "requirements.txt").write_text("numpy==2.4.6\n")
    (tmp_path / "locks").mkdir()
    data = tmp_path / "artifacts"
    data.mkdir()
    target = data / "CHEMBL204__random__rf__seed01__predictions.csv"
    target.write_text("mol_id,y_true,y_pred\n1,5.1,5.0\n2,6.3,6.4\n")

    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "LOCKS", tmp_path / "locks")
    monkeypatch.setattr(paths, "ENV", tmp_path / "env")
    return target


def test_manifest_writes_hash_size_and_rowcount(fake_phase):
    out = manifest.write_manifest(99, [fake_phase])
    entry = json.loads(out.read_text())["artifacts"][0]
    assert entry["sha256"] == hashing.sha256_file(fake_phase)
    assert entry["bytes"] == fake_phase.stat().st_size
    assert entry["rows"] == 2


def test_manifest_verifies_clean(fake_phase):
    manifest.write_manifest(99, [fake_phase])
    ok, problems = manifest.verify_manifest(99)
    assert ok, problems


def test_manifest_detects_a_single_changed_byte(fake_phase):
    """LOCK CONDITION 4. If this ever passes vacuously, every later gate is worthless."""
    manifest.write_manifest(99, [fake_phase])

    content = bytearray(fake_phase.read_bytes())
    content[-3] = content[-3] ^ 0x01
    fake_phase.write_bytes(bytes(content))

    ok, problems = manifest.verify_manifest(99)
    assert not ok
    assert any(p.startswith("CHANGED") for p in problems)


def test_manifest_detects_a_deleted_artifact(fake_phase):
    manifest.write_manifest(99, [fake_phase])
    fake_phase.unlink()
    ok, problems = manifest.verify_manifest(99)
    assert not ok
    assert any(p.startswith("MISSING") for p in problems)


def test_require_raises_rather_than_warning(fake_phase):
    manifest.write_manifest(99, [fake_phase])
    fake_phase.write_text("mol_id,y_true,y_pred\n1,0.0,0.0\n")
    with pytest.raises(RuntimeError, match="Phase entry check FAILED"):
        manifest.require(99)


def test_require_reports_a_missing_manifest(fake_phase):
    with pytest.raises(RuntimeError):
        manifest.require(42)


# --- seeds -----------------------------------------------------------------

def test_seeding_makes_numpy_reproducible():
    import numpy as np
    seeds.set_all_seeds(7)
    first = np.random.rand(5).tolist()
    seeds.set_all_seeds(7)
    assert np.random.rand(5).tolist() == first


def test_seeding_makes_torch_reproducible():
    torch = pytest.importorskip("torch")
    seeds.set_all_seeds(7)
    first = torch.randn(5).tolist()
    seeds.set_all_seeds(7)
    assert torch.randn(5).tolist() == first


def test_seed_record_names_what_it_set():
    record = seeds.set_all_seeds(13)
    assert record["seed"] == 13
    assert record["numpy"] is True
