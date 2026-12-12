# Phase 1 LOCK - environment and toolchain verification

Date: 2026-12-11
Git commit: 0ddcc1599214839b1dd6d6b943cd4df719de394f
Environment hash: 2d6065e4aabcd8ed966a9d8bd55225601fac5101c0e3b985311f69e09ebc1c4f
Machine: ASUS TUF Gaming, RTX 4050 Laptop (6 GB), Ubuntu on WSL2

## Lock conditions

| # | Condition | Measured value | Status |
|---|-----------|----------------|--------|
| 1 | All pinned packages import at pinned version | 19/19 packages OK | PASS |
| 2 | CUDA available and GPU op completes | torch 2.14.1+cu130 / CUDA 13.0 / NVIDIA GeForce RTX 4050 Laptop GPU; matmul max abs diff 6.10e-05 | PASS |
| 3 | Dataset symlink resolves and is readable | data_raw -> /home/raviraja/Research/Datasets/MolShiftCP | PASS |
| 4 | Manifest tamper detection works | 1-byte flip detected, deletion detected, require() raises | PASS |
| 5 | This report written and committed | - | PASS |

## Measured environment

- Python: 3.11.18
- torch: 2.14.1+cu130 (built for CUDA 13.0), bf16 supported: yes
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 6.0 GiB total, compute capability 8.9
- NVIDIA driver: 610.88 (CUDA UMD 13.3)
- WSL kernel: 6.18.58.1-microsoft-standard-WSL2
- CPU threads: 16
- RAM visible to WSL: 9 GB total, 8 GB available
- Free disk on home: 745 GB before cache clean, 750 GB after
- GPU state at measurement (temp, SM clock, power, memory used): 69, 285 MHz, 6.80 W, 851 MiB
- Peak allocation in the GPU smoke test: 0.20 GiB

## Deviations from the written plan

1. Python 3.11 instead of 3.10. Chemprop v2 supports 3.11 and 3.12 only, and current
   PyTorch releases require 3.11 or later. No downstream effect.
2. torch pinned to 2.14.1+cu130. The default resolution, 2.15.0+cu132, segfaults inside
   torch.cuda.is_available() at CUDA initialisation on this driver. The driver itself is
   healthy: cuDriverGetVersion returns 13030 and cuInit(0) returns 0 via ctypes, and the
   crash survives a clean LD_LIBRARY_PATH. Guarded by env/constraints.txt.
3. Directory tree merged from the two plan documents. Canonical from here on.
4. snakemake installed with pip, not conda. Running conda install into an environment
   already full of pip packages invites a silent torch downgrade.
5. torch-geometric deliberately not installed. It is needed only by the 3D/QM9 arm,
   which is third on the cut list. torch-scatter and torch-sparse never installed:
   they would attempt to compile against a CUDA toolkit this machine must not have.
6. LD_LIBRARY_PATH pinned to /usr/lib/wsl/lib on the conda environment, keeping the
   machine's CUDA 12.6, magma and OpenFOAM library paths out of this environment.

## Known errors outstanding

None.

## Environment defects recorded, not fixed

- The distro carries a native Linux NVIDIA driver (libnvidia-compute-580 and -535) and
  two CUDA toolkits (NVIDIA 12.6, Ubuntu 12.0). None of this belongs in a WSL distro.
  Investigated and ruled out as the cause of the torch segfault, so left untouched per
  the rule against touching system folders. Logged in reports/future_work.md.
- The GPU is not idle: roughly 850 MiB and 54-75 percent utilisation from a process not
  visible inside WSL. Phase 7 is therefore budgeted against about 5.3 GB usable VRAM,
  and overnight thermal headroom is tighter than the plan's 20 percent assumption.

## Test harness honesty check

Empty suite: pytest reported "collected 0 items", exit code 5. Not a pass.

## Consumed by

Every later phase. The environment hash above is written into every manifest, so a
phase whose inputs were produced under a different environment reports it at entry.
Phase 2 begins with manifest.require(1).

## Amendment, 2026-12-11 - environment damaged and restored

PyTDC was installed into the project environment for Phase 2.1 acquisition. Its
dependency tree downgraded numpy (2.4.6 -> 1.26.4), rdkit (2026.9.2 -> 2023.9.6),
pandas, transformers, umap-learn and accelerate, breaking chemprop (RDKit shared
library mismatch) and pyarrow (numpy 2.x required). env/constraints.txt pinned only
torch, which survived; nothing else was protected.

locks/phase1.lock.json was re-written against the damaged environment before the
damage was noticed, and briefly recorded a broken state as verified. The environment
was restored from the pinned requirements.txt committed at 482b914. During cleanup an
over-broad uninstall also removed multiprocess and dill, which are chemprop
dependencies rather than PyTDC-only, briefly breaking chemprop again; re-asserting the
pins restored them. Restored state re-verified at 19/19 imports, GPU PASS, 15 tests.

Known defect, scheduled: PyTDC's dependency tree (approximately 40 packages including
tiledb, cellxgene-census, scanpy, datasets, s3fs) remains installed but unused, so
env/requirements.txt lists packages this project does not use. To be cleared by a clean
rebuild from env/environment.yml at the Phase 2 gate, which also exercises the rebuild
claim this project makes about its own reproducibility.

Rules adopted for the rest of the project:
1. Acquisition tooling is never installed into the project environment. It goes in a
   throwaway environment and only the resulting data files enter the store.
2. env/constraints.txt pins the full verified set, not torch alone, and is regenerated
   from a fresh pip freeze after any restore - never from a requirements file whose
   state is unknown.
3. After any install, run check_imports.py before anything else. A torch check alone
   does not detect a broken environment.

### Restore completed

multiprocess (a chemprop dependency absent from the original pin file by that name) was
reinstalled and pinned. Final restored state: 19/19 imports verified, GPU PASS, 15 tests
passing. env/constraints.txt now pins multiprocess and dill explicitly so the gap cannot
recur.
