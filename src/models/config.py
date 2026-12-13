"""Phase 4.1: load a frozen config and hash it by meaning, not by bytes.

The hash goes into all 3,510 prediction files. Hashing the raw text would
invalidate every one of them when a comment is reflowed; hashing the parsed
config as canonical JSON invalidates them when, and only when, a value changes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from src.common import paths

CONFIG_DIR = paths.RESULTS.parent / "configs" / "p4"
FAMILIES = ("rf", "xgb", "dmpnn")

REQUIRED_TOP = {"family", "implementation", "feature_set",
                "needs_validation_set", "hyperparameters"}


def canonical_sha256(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def load_common() -> dict:
    return yaml.safe_load((CONFIG_DIR / "common.yaml").read_text())


def load(family: str) -> dict:
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
    cfg = yaml.safe_load((CONFIG_DIR / f"{family}.yaml").read_text())
    missing = REQUIRED_TOP - set(cfg)
    if missing:
        raise ValueError(f"{family}.yaml missing keys: {sorted(missing)}")
    if cfg["family"] != family:
        raise ValueError(f"{family}.yaml declares family={cfg['family']!r}")
    if not cfg["hyperparameters"]:
        raise ValueError(f"{family}.yaml has an empty hyperparameters block")
    cfg["_common"] = load_common()
    cfg["config_sha256"] = canonical_sha256(
        {"family": cfg["family"], "feature_set": cfg["feature_set"],
         "hyperparameters": cfg["hyperparameters"], "common": cfg["_common"]})
    return cfg


def all_configs() -> dict[str, dict]:
    return {f: load(f) for f in FAMILIES}
