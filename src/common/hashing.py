"""SHA-256 for artefacts, plus the environment and commit identity of a run."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

from . import paths

CHUNK = 1 << 20  # 1 MiB; a 5 GB SQLite file must not be read into memory


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def env_hash() -> str:
    """Identity of the environment that produced an artefact. Goes into every
    manifest, so a downstream phase can tell its inputs were made elsewhere."""
    req = paths.ENV / "requirements.txt"
    payload = sys.version.split()[0] + "\n" + (req.read_text() if req.exists() else "")
    return sha256_text(payload)


def git_commit() -> str:
    try:
        head = subprocess.run(
            ["git", "-C", str(paths.ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(paths.ROOT), "status", "--porcelain"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"
