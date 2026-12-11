"""Phase 1.3 - verify every project library by import, not by install log."""
from __future__ import annotations

import importlib
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQ = ROOT / "env" / "requirements.txt"
OUT = ROOT / "reports" / "phase1_import_check.txt"

# import name -> distribution name; these differ often enough to matter
PACKAGES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "sklearn": "scikit-learn",
    "xgboost": "xgboost",
    "umap": "umap-learn",
    "rdkit": "rdkit",
    "torch": "torch",
    "chemprop": "chemprop",
    "lightning": "lightning",
    "transformers": "transformers",
    "peft": "peft",
    "mapie": "mapie",
    "crepes": "crepes",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "mlflow": "mlflow",
    "snakemake": "snakemake",
    # "torch_geometric": "torch-geometric",  # uncomment only if the 3D arm is kept
}


def pinned_versions() -> dict[str, str]:
    pins: dict[str, str] = {}
    if not REQ.exists():
        return pins
    for line in REQ.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        name, _, version = line.partition("==")
        pins[name.strip().lower().replace("_", "-")] = version.strip()
    return pins


def main() -> int:
    pins = pinned_versions()
    rows, failures = [], 0

    for import_name, dist_name in sorted(PACKAGES.items()):
        key = dist_name.lower().replace("_", "-")
        pin = pins.get(key, "-")
        try:
            importlib.import_module(import_name)
        except Exception as exc:  # noqa: BLE001 - any failure here is a stop condition
            rows.append(("FAIL", import_name, "-", pin, f"{type(exc).__name__}: {exc}"[:60]))
            failures += 1
            continue
        try:
            installed = metadata.version(dist_name)
        except metadata.PackageNotFoundError:
            installed = "unknown"
        if pin not in ("-", installed):
            rows.append(("MISMATCH", import_name, installed, pin, ""))
            failures += 1
        else:
            rows.append(("OK", import_name, installed, pin, ""))

    width = max(len(r[1]) for r in rows)
    lines = [
        "MolShift-CP Phase 1.3 import check",
        f"generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"python:    {sys.version.split()[0]}  ({sys.executable})",
        "",
    ]
    for status, name, installed, pin, note in rows:
        lines.append(
            f"{status:9} {name:<{width}}  installed={installed:<14} pinned={pin:<14} {note}"
        )
    lines += ["", f"{len(rows) - failures}/{len(rows)} packages verified by import"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
