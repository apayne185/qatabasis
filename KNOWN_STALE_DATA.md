# Known stale/invalidated result data

Index of result files found to be stale, contaminated, or affected by a
since-fixed bug, during the Nov 2026 paper fact-check pass. Each entry below
also has a `README-INVALIDATED.md` in its own directory where one was
written at the time; this file is the single place to check all of them at
once before citing a result in the paper. Add a new entry here whenever a
stale/corrupted data point is found, even if it's a one-line note -- don't
rely on remembering which directories already have their own README.

## 1. `results/scaling/scaling_p{1,2,4,8}.log` — wrong expectation path at P>=2

Generated 2026-09-04, before that day's MPI-safe-default fix (commit
`90008c9`) landed. All four files use the GPU-native expectation path at
every rank count, including P>=2, where it should fall back to the
CPU-side path. This inflates $T_{\text{accel}}$, which inflates any
masking-metric $M$ derived from them. Found while re-verifying Experiment
5's simulator-path $M_{\min}/M_{\max}$ table.

- **Do not cite.**
- **Correct replacement**: `results/a100-sxm4-40gb-exp3-local-test-run-2026-11-09/run_P{1,2,4,8}.log`.
- Full writeup: `results/scaling/README-INVALIDATED.md`.

## 2. `results/a100-sxm4-40gb/scaling/weak_scaling_P{2,4,8}.txt` — 2026-09-04 contamination, since restored

A 2026-09-04 commit (`377f5a6`, "morning MAX_ITERS=100 sweep") briefly
overwrote these three files with values from a run that commit's own
message already flagged as invalidated by the same MPI regression as
incident #1 above. Traced and restored on 2026-09-17 (commit `8bebbbe`)
from the original, pre-regression 2026-08-06 values (commit `08c5c4b`).

- **Current repo state is correct** — this is a closed incident, not an
  open one. Listed here so the history is visible if these files are ever
  touched again.
- If citing these files in the paper, note the restoration in the
  `% FILE USED` comment (already done in Experiment 3's Weak Scaling
  section as of this writing).

## 3. Experiment 2 (External Baseline Comparison) — N2/Lightning-GPU miscitation, since fixed

Not a data defect — the underlying data was always fine — but the
`% FILE USED` block cited the wrong N2 files for `hpchybrid`
(`N2_20261103_205036.json`, 79.30s) and `aer-mpi` (`N2_20260901_122713.json`,
222.73s), both of which the paper's own prose already calls out as stale
outliers. 5 of 6 Lightning-GPU molecules had no citation at all; the only
two available dates included one (`_20260901_*`) explicitly invalidated by
an ansatz-parity bug (see `results/baseline_comparison_gpuexpect/lightning/README-INVALIDATED.md`).

- **Correct source for N2 (all three backends)**:
  `results/n2-three-backend-2026-11-16/{hpchybrid,lightning,aer-mpi_result/aer-mpi}/N2_20261116_*.json`.
- **Correct source for Lightning-GPU H2/LiH/BeH2/H2O/NH3**:
  `results/baseline_comparison_gpuexpect/lightning/*_20260921_*.json`.
- Already corrected in the paper's `% FILE USED` block as of this writing.

## 5. `results/a100-sxm4-40gb-exp3-POSTFIX-exp1-clean-2026-11-09-WRONGSCRIPT-DO-NOT-CITE/`

Killed mid-run on 2026-11-09: the wrong script (`exp1_clean_sweep.py`,
which only supports P=1/P=2 by design) was used for a P=4/P=8 rerun.
Self-labeled in its own directory name; full incident writeup in
`EXP2_EXP3_RERUN_STATUS_2026-11-09.md`'s "Experiment 3... NOT DONE, wrong
script used" section.

- **Do not cite.** Kept as a labeled record of the discarded attempt, not
  for active cleanup.
- **Correct replacement**: `results/a100-sxm4-40gb-exp3-local-test-run-2026-11-09/`.

## 6. `results/a100-sxm4-40gb-exp3-sparsefix-exp1-clean-2026-11-03/`

Its `distributed_P4.json`/`distributed_P8.json` pair predates the
`max_qubits_fit` fix and shows a nonsensical regression at higher rank
counts. Documented in `EXP2_EXP3_RERUN_STATUS_2026-11-09.md`: "This fully
replaces the stale `distributed_P4.json`/`distributed_P8.json` pair in
[this directory]... use the `-local-test-run-2026-11-09/` directory for
all four rank counts going forward, not a mix of old and new files."

- **Do not cite.**
- **Correct replacement**: `results/a100-sxm4-40gb-exp3-local-test-run-2026-11-09/`.

## 4. Pre-existing: `results/baseline_comparison_gpuexpect/lightning/` (2026-09-01/03 batch)

Ansatz-parity bug (`entanglement="linear"` instead of `"full"`, raw `reps`
instead of `adaptive_reps`) made Lightning run on a ~25% smaller ansatz
than the `hpchybrid` comparison side. Found and documented before this
Nov 2026 pass; listed here only so all four known issues live in one place.

- **Do not cite** the `_20260901_*`/`_20260903_*` Lightning files.
- Full writeup: `results/baseline_comparison_gpuexpect/lightning/README-INVALIDATED.md`.

## 7. GPU-path label "cuStateVec" in all logs/JSONs before 2026-12-12 — wrong label, numbers valid

Every log and result JSON written before 2026-12-12 labels the GPU path
"cuStateVec": `[Stack] GPU statevector (cuStateVec) available`,
`SV_backend=GPU (cuStateVec)`, the `GPU-cuStateVec+{native,cpu}-expect`
path strings, and `"device": "gpu-custatevec"` in
`results/baseline_comparison*/` JSONs and paper tables. The label was a
hard-coded string. The image's Aer (0.17.2, built from source with
`AER_THRUST_BACKEND=CUDA` only) has no cuStateVec support and the stack
never passed `cuStateVec_enable=True`, so all of these runs used Aer's
CUDA Thrust kernels.

- **The numbers are still citable.** Only the kernel label is wrong. Read
  `cuStateVec` / `gpu-custatevec` in these files as "Aer GPU (Thrust)".
- **Renamed** on branch `fix/gpu-backend-labels` (commit `66af695`):
  `Aer GPU (Thrust)`, `GPU-AerThrust+...`, `gpu-aer-thrust`.
- **Evidence and impact:** `results/a100-sxm4-40gb/custatevec_vs_thrust/README.md`
  on that branch. ⟨H⟩ is identical (3e-14). cuStateVec would be slower at
  ≤20q and 1.20–1.36x faster at 24–28q.
