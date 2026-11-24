# scaling_p{1,2,4,8}.log — INVALIDATED, do not cite (found 2026-11-24)

All four files (`scaling_p1.log`, `scaling_p2.log`, `scaling_p4.log`,
`scaling_p8.log`) were generated on 2026-09-04, in the narrow window before
that day's MPI-safe-default fix (commit `90008c9`, 12:44:33) landed.

**The defect**: every iteration in every one of these four files uses
`Path: GPU-cuStateVec+native-expect MPI-distributed (N ranks)` — including
at P=2, P=4, and P=8. The native-expect (GPU-native `save_expectation_value`)
path is only correct at P=1; at P>=2 it should fall back to
`GPU-cuStateVec+cpu-expect` to avoid per-rank GPU contention under MPI (see
`src/api/interface.py`'s routing comment, and `docs/GPU_EXPECTATION_FIX.md`).
Confirmed directly: `scaling_p8.log`'s NH3 block runs at ~1.03-1.09s/iter,
roughly 12x slower than the known-clean `run_P8.log` (~0.089s/iter) for the
same molecule, rank count, and iteration count.

**Effect on any derived quantity**: $T_{\text{accel}}$ is inflated by the
contention, which inflates $M = T_{\text{accel}}/T_{\text{comm}}$. Any
masking-metric ($M$) value computed from these four files is too high, not
too low, at every rank count above P=1.

**Correct replacement**: `results/a100-sxm4-40gb-exp3-local-test-run-2026-11-09/run_P1.log`,
`run_P2.log`, `run_P4.log`, `run_P8.log` — same 5-molecule sweep (H2, LiH,
BeH2, H2O, NH3), confirmed clean: correct path routing at every rank count,
and LiH's final energy ($-7.546284\,E_h$) matches the already-verified
`distributed_P{N}.json` sibling files in that directory exactly.

This was caught while re-verifying Experiment 5 (Communication Masking)'s
$M_{\min}/M_{\max}$ table, which had cited these four files. See
`KNOWN_STALE_DATA.md` at the repo root for the full incident log.

**Do not delete these files** — they remain useful as a reference for what
the native-expect-under-MPI bug's symptom looks like, and this README is
there to make sure they're never re-cited.
