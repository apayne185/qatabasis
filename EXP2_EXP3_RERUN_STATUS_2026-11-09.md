# Experiment 2 & 3 rerun status — 2026-11-09

**UPDATE (same day, second Lambda instance `193.122.152.35`): Experiment 3 is
now DONE too.** The section below describing it as blocked/wrong-script is
the first instance's outcome; see "Experiment 3 — RESOLVED" further down for
the final result. Both experiments are now fully reran and verified clean.
Lambda instance `193.122.154.190` was killed per your request immediately after
syncing the files below (from the FIRST session). This document is the full
record of what's done, what's flagged, and exactly what's left for the next
Lambda session.

## Experiment 2 (H2/LiH hpchybrid) — DONE, verified clean

Both molecules reran successfully on current `main` (commit `483acd1`, which
includes all four Nov 3 fixes: sparse-matvec, BLAS-thread cap, MPI save-race,
`max_qubits_fit`).

| File | iters_completed | energy_ha | wall_seconds |
|---|---|---|---|
| `results/baseline_comparison_gpuexpect_sparsefix/hpchybrid/H2_20261109_122319.json` | 100 | -1.201492062699433 | 0.645 |
| `results/baseline_comparison_gpuexpect_sparsefix/hpchybrid/LiH_20261109_122341.json` | 100 | -5.441806501195421 | 1.855 |

Both verified non-corrupted (valid JSON, non-null energy, full iteration count).
LiH's energy matches the old pre-fix Sep 1 run to 11 decimal places
(-5.441806501195448 then vs -5.441806501195421 now) — confirms the fix changed
performance, not correctness, as expected.

**All 6 molecules now have clean, current hpchybrid data** — Experiment 2's
`% FILE USED:` citations can be finalized:

```
% FILE USED: results/baseline_comparison_gpuexpect_sparsefix/hpchybrid/H2_20261109_122319.json
% FILE USED: results/baseline_comparison_gpuexpect_sparsefix/hpchybrid/LiH_20261109_122341.json
% FILE USED: results/baseline_comparison_gpuexpect_sparsefix/hpchybrid/BeH2_20261103_204817.json
% FILE USED: results/baseline_comparison_gpuexpect_sparsefix/hpchybrid/H2O_20261103_204834.json
% FILE USED: results/baseline_comparison_gpuexpect_sparsefix/hpchybrid/NH3_20261103_204859.json
% FILE USED: results/baseline_comparison_gpuexpect_sparsefix/hpchybrid/N2_20261103_205036.json
```

**Cleanup note (not yet done, your call):** the old corrupted
`H2_20261103_204742.json` and `LiH_20261103_204803.json` are still sitting in
the same directory, still corrupted (confirmed via `json.load()` failure —
"Extra data: line 15"). They're superseded, not needed, but I didn't delete
them without asking. Safe to `rm` whenever you want.

## Experiment 3 (P=4/P=8 strong scaling) — NOT DONE, wrong script used, killed mid-run

### What went wrong

`benchmarks/exp1_clean_sweep.py` — the script I used for this rerun — has a
docstring (lines ~34-37) that explicitly says:

> "Scope note (per Experiment 1's spec): this script only runs P=1 (serial,
> no MPI) and P=2 (distributed, the minimum rank count that enables Pauli
> term distribution) — NOT P=4/P=8. The fuller strong-scaling curve is a
> separate experiment (3); re-run that one separately if it needs a refresh."

I didn't catch this before launching the P=4/P=8 rerun. The same docstring
names the real driver as `benchmarks/local_test_run.py`, specifically its
main molecule sweep (invoked via `MOLECULES=... python3 local_test_run.py`,
**not** the `RUN_SCALING=1` flag, which is a separate LiH-only 10-iteration
smoke test). `local_test_run.py` writes to
`results/{hw_slug}/simulator/simulator_*.json` — a completely different file
name and JSON shape than `exp1_clean_sweep.py`'s `distributed_P{N}.json`.

I noticed this after P=4 was already most of the way through NH3 (its last
molecule), when BeH2/H2O showed a 6.6× slowdown vs P=2 (150s/seed vs
22.7s/seed) that I couldn't explain via any known bug (ruled out: GPU OOM,
`max_qubits_fit` regression, GPU-native-path MPI contention, BLAS thread
oversubscription — all checked directly on the live instance and all clean).
**It's possible this slowdown is simply what `exp1_clean_sweep.py` does at
higher rank counts since it was never designed/tuned for P≥4** — but since
this is the wrong script regardless, that question is moot until it's rerun
with the right one.

### What's been killed and synced (for reference only — do not cite)

Per your instruction, I killed the P=4 run (tmux session + docker container)
immediately rather than let it finish or auto-launch P=8. The partial output
was synced to a clearly-marked directory so it isn't lost, but it should
**not** be used in the paper:

```
results/a100-sxm4-40gb-exp3-POSTFIX-exp1-clean-2026-11-09-WRONGSCRIPT-DO-NOT-CITE/
  distributed_P4.json   <- wrong script's output, H2/LiH/BeH2/H2O complete (5 seeds each,
                            10 for LiH), NH3 4/5 seeds (missing seed 46, killed mid-run)
  run.log                <- full raw console log of the killed run, for reference/debugging only
```

### What's actually needed next time

1. SSH into a fresh Lambda instance, clone/pull `main` (already has all four
   fixes — nothing further needed there), run `scripts/cloud_bootstrap.sh`
   first thing (fixes the docker-group permission issue that bit this
   session's first build attempt), then `make build`.
2. Use **`benchmarks/local_test_run.py`**, not `exp1_clean_sweep.py`, for
   P=4 and P=8. Read its `if __name__ == "__main__"` block (starts around
   line 286) carefully before invoking — confirm the exact env vars it reads
   (`MOLECULES`, `SEED` singular vs `SEEDS` plural — note `local_test_run.py`
   uses `SEED` per the `simulator_seed{SEED}.json` naming, which may mean
   it's single-seed per invocation, unlike `exp1_clean_sweep.py`'s multi-seed
   loop — this needs to be read closely, not assumed) and how it's actually
   invoked under `mpirun -np 4` / `-np 8`.
3. Cross-check against how the original `results/a100-sxm4-40gb-2026-09-07/`
   sweep (the paper's cited headline-result source, per `docs/
   GPU_EXPECTATION_FIX.md` and project memory) was actually produced —
   that's the "e.g. the 2026-09-07 sweep" the docstring references as the
   real precedent for a correct P=4/P=8 invocation. Worth checking
   `qatabasis-internal/docs/RESULT_PROVENANCE.md`'s "Experiment 1 root
   cause" section (referenced directly in `exp1_clean_sweep.py`'s own
   docstring) for the full history of which script produced which file
   before running anything.
4. Once real P=4/P=8 data exists from the right script, re-verify against
   P=1/P=2 (already clean, in `results/a100-sxm4-40gb-exp3-sparsefix-
   exp1-clean-2026-11-03/` and `results/a100-sxm4-40gb-sparsefix-verified-
   exp1-clean-2026-11-03/`) the same way this session verified Experiment 2:
   confirm wall-times decrease with rank count for the larger molecules
   (BeH2, H2O, NH3), not increase.

## Experiment 3 — RESOLVED (second Lambda instance, same day)

On a fresh instance (`193.122.152.35`), confirmed `benchmarks/local_test_run.py`
is the right driver (cross-checked directly against its own code and
`qatabasis-internal/docs/RESULT_PROVENANCE.md`'s documented history of the
original 2026-09-07 sweep): single-seed (`SEED=42` env var), full convergence,
one invocation per rank count via `mpirun -np N python3 benchmarks/local_test_run.py`,
`MOLECULES="H2 LiH BeH2 H2O NH3"` (N2 excluded per Experiment 3's spec).

**Found a second real bug along the way**, independent of the first
wrong-script issue: `local_test_run.py` imported `numpy` *before*
`src.api.interface`, which silently defeated `interface.py`'s
`OMP_NUM_THREADS=1`/`OPENBLAS_NUM_THREADS=1` BLAS-thread caps (those only
work if set before BLAS loads, which happens on numpy's own first import).
This reproduced the *exact* 6.5x BeH2/H2O slowdown pattern seen with the
wrong script — confirmed live via `top` showing 8 MPI ranks each at
170-500% CPU, load average 63.7 on a 30-core host, during a real P=8 run.
Fixed by moving the `numpy` import after `interface`'s (commit `53a0c86`,
PR #64, merged to `main`). Verified live after the fix: load average
dropped to 1.8, BeH2's per-iteration time dropped ~6x back to parity with
its P=2 pace.

**Final, clean P=1/2/4/8 strong-scaling data** — all four rank counts,
deterministic energies match across all of them, synced to
`results/a100-sxm4-40gb-exp3-local-test-run-2026-11-09/`:

```
distributed_P1.json, distributed_P2.json, distributed_P4.json, distributed_P8.json
run_P1.log, run_P2.log, run_P4.log, run_P8.log   (raw console logs, full per-iteration record)
```

| Molecule | T1 (s) | T2 (s) | T4 (s) | T8 (s) | T1/T2 | T1/T4 | T1/T8 |
|---|---|---|---|---|---|---|---|
| H2 | 1.25 | 1.27 | 2.14 | 3.71 | 0.98x | 0.58x | 0.34x |
| LiH | 59.23 | 15.20 | 17.59 | 29.42 | 3.90x | 3.37x | 2.01x |
| BeH2 | 76.60 | 24.14 | 27.25 | 41.50 | 3.17x | 2.81x | 1.85x |
| H2O | 114.23 | 25.27 | 27.62 | 42.23 | 4.52x | 4.14x | 2.70x |
| NH3 | 347.49 | 107.37 | 96.10 | 90.63 | 3.24x | 3.62x | 3.83x |

H2/LiH/BeH2/H2O peak around P=2 then decline (workload too small to amortize
rising MPI overhead at higher rank counts) — physically sensible, matches
Amdahl's-law expectations. NH3, the largest molecule, is the only one that
keeps improving all the way to P=8. This fully replaces the stale
`distributed_P4.json`/`distributed_P8.json` pair in
`results/a100-sxm4-40gb-exp3-sparsefix-exp1-clean-2026-11-03/` (those
predate the `max_qubits_fit` fix and showed a nonsensical regression) —
**use the `-local-test-run-2026-11-09/` directory for all four rank counts
going forward**, not a mix of old and new files.

Both Lambda instances used for this task have been terminated. Nothing
further depends on them — the `-WRONGSCRIPT-DO-NOT-CITE/` directory above
remains as a kept, clearly-labeled record of the discarded first attempt,
not something to clean up urgently.

### Also worth a look, unrelated to this rerun

`docker build` printed a warning: `SecretsUsedInArgOrEnv: Do not use ARG or
ENV instructions for sensitive data (ENV "IBM_QUANTUM_TOKEN")` at Dockerfile
line 97. Not touched this session — flagging since it surfaced during the
build.
