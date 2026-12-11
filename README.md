# MolShift-CP

Conformal prediction for molecular bioactivity under realistic distribution shift.

Nine phases, each ending in a hashed, frozen, read-only artefact set.
No phase starts until the previous lock is signed.

- Environment: one conda env, `molshift`, Python 3.11. Conda only, never venv.
- Datasets: `~/Research/Datasets/MolShiftCP`, reached through `./data_raw`. Read-only.
- Derived data: `artifacts/<kind>/v1/`. Frozen artefacts are versioned, never edited.
- Phase records: `locks/phaseN.lock.json` (machine-checked), `reports/phaseN_LOCK.md` (human).

Run a phase from the VS Code command palette, or `snakemake -c8 phaseN`.
