"""Lock condition 2: does `make reproduce` give back what is committed?

Hashes every generated table, regenerates everything, hashes again, and
reports anything that moved. Tables must be byte-identical - every generator
seeds its bootstrap with default_rng(0), so a difference means a real change
in the data or the code, not sampling noise.

Figures are NOT byte-compared: matplotlib writes a creation timestamp into
both PDF and PNG metadata, so identical plots hash differently. They are
checked for existence and non-trivial size; visual identity is the 9.2 review.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

from src.common import paths

TABLES = sorted((paths.RESULTS / "tables").glob("table*.*"))
FIGS = ["fig01__protocol_schematic", "fig02__leakage_audit",
        "fig03__accuracy_by_split", "fig04__coverage_vs_shift",
        "fig05__repair", "fig06__scale_calibration"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> int:
    before = {p.name: sha(p) for p in TABLES if p.is_file()}
    print(f"hashed {len(before)} table files before regeneration")

    for target in ("tables", "figures"):
        print(f"\n--- make {target} ---", flush=True)
        r = subprocess.run(["make", target], cwd=paths.ROOT)
        if r.returncode != 0:
            print(f"FAIL: make {target} exited {r.returncode}")
            return 1

    after = {p.name: sha(p) for p in sorted((paths.RESULTS/"tables").glob("table*.*"))
             if p.is_file()}

    changed = [k for k in before if k in after and before[k] != after[k]]
    added = sorted(set(after) - set(before))
    missing = sorted(set(before) - set(after))

    print("\n" + "=" * 62)
    print(f"tables compared   {len(before)}")
    print(f"byte-identical    {len(before) - len(changed) - len(missing)}")
    print(f"changed           {len(changed)}  {changed if changed else ''}")
    print(f"added             {len(added)}  {added if added else ''}")
    print(f"missing           {len(missing)}  {missing if missing else ''}")

    bad = []
    for f in FIGS:
        for ext in ("pdf", "png"):
            p = paths.RESULTS / "figures" / f"{f}.{ext}"
            if not p.exists() or p.stat().st_size < 4096:
                bad.append(p.name)
    print(f"figures present   {len(FIGS)*2 - len(bad)}/{len(FIGS)*2}"
          f"  {bad if bad else ''}")
    print("=" * 62)

    ok = not changed and not missing and not bad
    print("LOCK CONDITION 2:", "PASS" if ok else "FAIL")

    out = paths.ROOT / "reports" / "phase9_reproduce_check.txt"
    out.write_text(
        f"tables compared {len(before)}\nchanged {changed}\n"
        f"added {added}\nmissing {missing}\nfigures missing {bad}\n"
        f"verdict {'PASS' if ok else 'FAIL'}\n")
    print(f"wrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
