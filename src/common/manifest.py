"""Write, verify and require phase manifests - the contract between phases."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from . import hashing, paths


def _row_count(path: Path) -> int | None:
    try:
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq
            return pq.ParquetFile(path).metadata.num_rows
        if path.suffix in {".csv", ".tsv"}:
            with open(path, "r", encoding="utf-8") as fh:
                return max(sum(1 for _ in fh) - 1, 0)
    except Exception:  # noqa: BLE001 - a row count is metadata, never a hard failure
        return None
    return None


def write_manifest(
    phase: int,
    files: Iterable[Path],
    configs: Iterable[Path] = (),
    notes: dict | None = None,
) -> Path:
    entries = []
    for f in sorted(Path(f) for f in files):
        entries.append({
            "path": str(f.relative_to(paths.ROOT)),
            "sha256": hashing.sha256_file(f),
            "bytes": f.stat().st_size,
            "rows": _row_count(f),
        })

    manifest = {
        "phase": phase,
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": hashing.git_commit(),
        "env_hash": hashing.env_hash(),
        "configs": [
            {"path": str(Path(c).relative_to(paths.ROOT)),
             "sha256": hashing.sha256_file(Path(c))}
            for c in configs
        ],
        "artifacts": entries,
        "notes": notes or {},
    }

    paths.LOCKS.mkdir(parents=True, exist_ok=True)
    out = paths.LOCKS / f"phase{phase}.lock.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out


def verify_manifest(phase: int) -> tuple[bool, list[str]]:
    """Returns (ok, problems). Never raises on a mismatch - the caller decides."""
    path = paths.LOCKS / f"phase{phase}.lock.json"
    if not path.exists():
        return False, [f"no manifest for phase {phase} at {path}"]

    manifest = json.loads(path.read_text())
    problems: list[str] = []

    for entry in manifest["artifacts"]:
        f = paths.ROOT / entry["path"]
        if not f.exists():
            problems.append(f"MISSING  {entry['path']}")
            continue
        actual = hashing.sha256_file(f)
        if actual != entry["sha256"]:
            problems.append(
                f"CHANGED  {entry['path']}\n"
                f"           expected {entry['sha256'][:16]}...\n"
                f"           found    {actual[:16]}..."
            )

    current_env = hashing.env_hash()
    if current_env != manifest["env_hash"]:
        problems.append(
            f"ENV      environment changed since phase {phase} was locked "
            f"({manifest['env_hash'][:12]} -> {current_env[:12]})"
        )

    return not problems, problems


def require(*phases: int, allow_env_drift: bool = False) -> None:
    """First action of every phase: re-verify the manifests it depends on."""
    failures: list[str] = []
    for phase in phases:
        ok, problems = verify_manifest(phase)
        if allow_env_drift:
            problems = [p for p in problems if not p.startswith("ENV")]
            ok = not problems
        if not ok:
            failures.append(f"--- phase {phase} ---\n" + "\n".join(problems))
    if failures:
        raise RuntimeError(
            "Phase entry check FAILED. Frozen inputs changed; do not produce "
            "results on top of them.\n\n" + "\n\n".join(failures)
        )
