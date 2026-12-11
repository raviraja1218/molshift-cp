"""Every path in MolShift-CP, resolved once, plus the artefact naming convention."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# read-only, by convention: nothing in the pipeline writes here
DATA_RAW = ROOT / "data_raw"

ARTIFACTS = ROOT / "artifacts"
PROCESSED = ARTIFACTS / "processed"
SPLITS = ARTIFACTS / "splits"
SHIFT = ARTIFACTS / "shift"
FEATURES = ARTIFACTS / "features"
PREDICTIONS = ARTIFACTS / "predictions"
RESIDUALS = ARTIFACTS / "residuals"
CONFORMAL = ARTIFACTS / "conformal"

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
STATS = RESULTS / "stats"
METRICS = RESULTS / "metrics"

CONFIGS = ROOT / "configs"
LOCKS = ROOT / "locks"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
CHECKPOINTS = ROOT / "checkpoints"
ENV = ROOT / "env"


def version_dir(base: Path, version: str = "v1") -> Path:
    """artifacts/processed/v1 and friends. A frozen artefact is never edited;
    a corrected one becomes v2 here and every consumer is re-run deliberately."""
    return base / version


def artifact_name(
    endpoint: str,
    split: str | None = None,
    model: str | None = None,
    seed: int | None = None,
    artifact: str = "predictions",
    ext: str = "parquet",
) -> str:
    """{endpoint}__{split}__{model}__seed{NN}__{artifact}.{ext}

    >>> artifact_name("CHEMBL204", "butina", "dmpnn", 3)
    'CHEMBL204__butina__dmpnn__seed03__predictions.parquet'
    """
    parts = [endpoint]
    if split:
        parts.append(split)
    if model:
        parts.append(model)
    if seed is not None:
        parts.append(f"seed{seed:02d}")
    parts.append(artifact)
    return "__".join(parts) + f".{ext}"


def figure_name(number: int, slug: str, ext: str = "pdf") -> str:
    """fig04__coverage_vs_shift.pdf - the number keeps the paper mapping unambiguous."""
    return f"fig{number:02d}__{slug}.{ext}"


def ensure(*paths: Path) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def assert_layout() -> None:
    """Called at the top of every phase entry script."""
    if not DATA_RAW.is_symlink():
        raise RuntimeError(
            f"{DATA_RAW} is not a symlink - datasets must not be copied into the project"
        )
    target = DATA_RAW.resolve()
    if not target.is_dir():
        raise RuntimeError(f"dataset symlink does not resolve: {DATA_RAW} -> {target}")
