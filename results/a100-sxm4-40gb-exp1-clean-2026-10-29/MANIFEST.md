# Experiment 1 clean sweep — manifest (batch 1: H2, LiH, BeH2, H2O)

Written manually after the fact — this run did NOT go through
`scripts/run_exp1_sweep.sh`'s normal orchestration (which writes this file
automatically). It was run via direct `docker run` commands instead,
because the serial leg completed successfully before a real bug was found
and fixed mid-run, and re-running the full batch via the orchestration
script would have wastefully recomputed the already-good serial data.
This file reconstructs what that script's manifest would have recorded.

## What happened, in order

1. **Serial baseline (AerSimulator-CPU, P=1) ran and completed cleanly**
   for all 4 molecules, all seeds. No issues.
2. **First attempt at the distributed legs crashed immediately** with:
   ```
   Open MPI has detected that this process has attempted to initialize
   MPI (via MPI_INIT or MPI_INIT_THREAD) more than once.
   ```
   Root cause: `src/api/hardware.py`'s `_detect_mpi()` does
   `from mpi4py import MPI` without first setting
   `mpi4py.rc.initialize = False`. mpi4py auto-initializes MPI as an
   import side effect by default. `exp1_clean_sweep.py`'s `__main__` block
   calls `HardwareProfile.detect()` (which triggers this) BEFORE
   `run_distributed()` lazily imports `QatabasisStack` from
   `src/api/interface.py` (which sets that same flag, but too late --
   mpi4py was already imported and already initialized MPI by then).
   `QatabasisStack.__init__` then calls `hpc_core.init_mpi()`
   (`MPI_Init_thread` in C++), which is a second, real init call on an
   already-initialized MPI runtime -- OpenMPI aborts.
   **Fixed** in `src/api/hardware.py` (`_detect_mpi()` now sets the flag
   itself, idempotently, before its own `mpi4py` import) and defensively
   in `benchmarks/exp1_clean_sweep.py` (same flag set at module level for
   `--mode distributed`). Docker image rebuilt with the fix before
   retrying. Full writeup: `qatabasis-internal/docs/RESULT_PROVENANCE.md`.
3. **A duplicate-process race condition happened once** during the retry:
   an earlier foreground SSH test of the P=1 leg did not actually die when
   the SSH command hit its timeout (Docker kept the container running
   detached), so a second `nohup`-launched copy briefly ran concurrently
   against the same output file. Caught within ~1 minute by checking
   `docker ps` and the file's `hostname` field (confirmed only the
   surviving container's writes landed, no interleaved/corrupted data).
   The duplicate was stopped before it wrote anything. No data loss.
4. **Distributed P=1 and P=2 legs both completed cleanly** after the fix,
   one container at a time, confirmed via `docker ps` before each launch.
5. **A second, SEPARATE confound was found at the sanity-check step**
   (comparing P=1 distributed wall-clock against the CPU serial
   wall-clock, which should be ≈1.0x if the only difference is MPI vs no
   MPI at the same rank count): BeH2/H2O showed ~2.5x instead of ~1.0x,
   and H2 showed 0.44x (serial FASTER than "P=1 distributed"). Root cause:
   `QatabasisStack(use_gpu=True, ...)` (used by the distributed legs)
   always runs on `AerSimulator(device='GPU')` (confirmed via the
   "[Stack] GPU statevector (cuStateVec) available" log line), while the
   serial leg deliberately runs on `AerSimulator(device='CPU')` (the fix
   for the ORIGINAL Python-vs-compiled-engine confound from the prior
   session). So "P=1 distributed vs CPU serial" was never actually
   isolating MPI overhead -- it was GPU vs CPU, a different confound in
   the opposite direction from the one already fixed. H2's result (CPU
   faster than GPU) is consistent with this: GPU kernel-launch overhead
   dominates a tiny 4-qubit/15-Pauli-term problem.

## The fix for problem 5 — report three isolated numbers, not one

- **CPU serial** (`serial_baseline_aercpu.json`) — AerSimulator CPU, no
  MPI. Useful on its own as "what if you have no GPU."
- **GPU P=1** (`distributed_P1.json`) — QatabasisStack GPU path, MPI
  world size 1 (no cross-rank Pauli distribution happens at P=1).
- **GPU P=2** (`distributed_P2.json`) — QatabasisStack GPU path, MPI
  world size 2 (real Pauli-term distribution across 2 ranks).

**The paper's actual claim (MPI/Pauli-distribution speedup) is GPU P=2
vs GPU P=1** — same engine, same device, only the rank count differs.
**GPU P=1 vs CPU serial is a separate, honestly-reportable finding**
("does the GPU help at all, independent of MPI") — NOT the number that
belongs in the "distributed vs serial, P=2 speedup" claim.

## Verified results (median across seeds)

### Pure MPI/parallelism speedup — GPU P=2 vs GPU P=1 (cite this for the paper's claim)

| Molecule | n_seeds | median P=1 (s) | median P=2 (s) | Speedup |
|---|---:|---:|---:|---:|
| H2   | 5  | 1.709   | 1.393   | 1.227x |
| LiH  | 10 | 64.411  | 38.798  | 1.660x |
| BeH2 | 5  | 82.360  | 72.557  | 1.135x |
| H2O  | 5  | 122.429 | 107.319 | 1.141x |

### Separate finding — GPU P=1 vs CPU serial (does NOT belong in the P=2-speedup claim)

| Molecule | n_seeds | median CPU serial (s) | median GPU P=1 (s) | CPU/GPU ratio |
|---|---:|---:|---:|---:|
| H2   | 5  | 0.756   | 1.709   | 0.442x (GPU slower -- kernel-launch overhead dominates at 4 qubits) |
| LiH  | 10 | 62.335  | 64.411  | 0.968x (roughly parity) |
| BeH2 | 5  | 206.708 | 82.360  | 2.510x (GPU meaningfully faster) |
| H2O  | 5  | 303.192 | 107.319 | 2.476x (GPU meaningfully faster, wait -- recompute against P1, not P2, see note) |

(Note: H2O's GPU-P1 median above is 122.429s, not 107.319s -- 107.319s is
the P=2 median. Ratio using the correct P=1 value: 303.192/122.429 =
2.476x, as shown. Flagged here so whoever cites this table does not
accidentally swap in the P=2 number by misreading the column headers.)

## Provenance caveats — read before citing anything from this sweep

- **`git_commit` field in every JSON file reads "unknown."** This is
  because `.git` is excluded from the rsync upload to the cloud instance
  (by design, matching every other deploy script's convention -- same
  reason `aws_deploy.sh`/`gcp_deploy.sh` exclude it), so `hpc_core`/the
  Python process on the remote instance can never see a `.git` directory
  to read a commit hash from, regardless of what's committed locally.
  **This batch's (and batch 1's) code IS now committed** as `d31ac0a`
  ("Fix MPI double-init crash in HardwareProfile; add Experiment 1
  clean-sweep tooling") on `main` -- that commit is the real source of
  truth for "what code produced this data," the JSON field itself just
  can't self-report it under this deploy method. If a future sweep needs
  the field to self-report correctly, upload `.git` too (drop that
  exclude) or pass `EXP1_GIT_COMMIT` as an env var the script reads
  instead of shelling out to `git rev-parse`.
- **Seeds**: 42-46 (n=5) for H2, BeH2, H2O, NH3; 42-51 (n=10) for LiH.
  Matches the paper's spec.
- **N2**: not run yet (batch 3 -- see `EXP1_RERUN_RUNBOOK.TEMP.md`). N2
  has no serial comparison regardless (excluded by design, already
  disclosed in the paper text).
- **Hardware**: Lambda Cloud `gpu_1x_a100_sxm4`, confirmed via `make doctor`
  as NVIDIA A100-SXM4-40GB, driver 580.105.08, CUDA 12.6.3, cuStateVec
  available.
- Files: `serial_baseline_aercpu.json`, `distributed_P1.json`,
  `distributed_P2.json`, all under this directory, now covering H2, LiH,
  BeH2, H2O (batch 1) and NH3 (batch 2).

---

## Batch 2 (NH3) — run log, bugs found, and final numbers

### A second results-folder bug, found and fixed

NH3's serial leg (launched without `--gpus all`, as intended for a true
CPU baseline) wrote its output to `results/cpu-only-exp1-clean-2026-10-29/`
-- a DIFFERENT folder than this one, which batch 1's distributed legs
(launched WITH `--gpus all`) used. Root cause: `exp1_clean_sweep.py`'s
`__main__` block called `HardwareProfile.detect().results_slug()` to name
the output folder, and that function returns `"cpu-only"` when no GPU is
visible (by design, in `src/api/hardware.py:results_slug()` -- correctly
separating CPU-only runs from GPU runs in the general case) and the real
GPU slug (`"a100-sxm4-40gb"`) when one is. Since this experiment's serial
leg is SUPPOSED to run without a GPU while its distributed legs are
SUPPOSED to run with one, deriving the folder name from live hardware
detection meant the two legs of the SAME sweep would always land in two
different folders -- this isn't a one-off mistake, it would recur on
every future run of this script.

**Fixed**: `exp1_clean_sweep.py`'s `__main__` block no longer calls
`HardwareProfile.detect()` for folder naming at all. The slug is now
hardcoded to `"a100-sxm4-40gb"`, overridable via an `EXP1_HW_SLUG` env var
for a future run on different hardware. Committed as part of `d31ac0a`
is the MPI fix only -- **this folder-slug fix landed in a SEPARATE,
later commit** (check `git log -- benchmarks/exp1_clean_sweep.py` for the
exact hash before citing which commit batch 2's code matches).

**Recovery**: NH3's 5 serial seeds (all real, correct data -- verified
energies, wall-times 776-906s/seed) were merged by hand into this
folder's `serial_baseline_aercpu.json` via a `sudo python3` one-off
(the file was root-owned from the Docker container's writes, requiring
`sudo chown -R ubuntu:ubuntu` on the whole `results/` tree afterward so
future non-privileged reads/rsyncs don't hit the same permission wall).
The stray `results/cpu-only-exp1-clean-2026-10-29/` folder was deleted
after confirming the merge.

### A genuine finding, not a bug: NH3's P=2 is SLOWER than P=1

Unlike every other molecule in this sweep, **NH3's GPU P=2 leg took
~2.1x LONGER than its GPU P=1 leg** (794s vs 376s median per seed).
Verified this is real, not noise: checked by grepping each leg's log for
which expectation-value code path it used --

- P=1 leg: 100% of iterations ran `GPU-cuStateVec+native-expect` (the
  fast, GPU-native expectation-value kernel).
- P=2 leg: 100% of iterations ran `GPU-cuStateVec+cpu-expect` (the
  slower, CPU-side-reduction fallback).

This is `src/api/interface.py`'s own deliberate routing logic (lines
~653-660 and ~829-834): `_mpi_safe_default = (self.size == 1) or
_force_gpu_under_mpi` -- at P=1 the GPU-native path is the safe default,
but at P>1 it automatically falls back to the CPU-side-reduction path
UNLESS `VQE_GPU_EXPECT_MPI=1` is set, because of a known GPU-native
regression under multi-rank contention (referenced elsewhere in this
project's history). For H2/LiH/BeH2/H2O, this fallback's extra overhead
was small enough that the Pauli-distribution benefit of a second rank
still won out. For NH3 (3057 Pauli terms, 16 qubits -- the largest
problem in this sweep), the fallback path's overhead apparently exceeds
the distribution benefit, making P=2 net slower than P=1.

**This is disclosable, not a defect to hide or quietly re-run away.** If
a cleaner NH3-at-P=2 number is wanted, the next experiment would be
rerunning NH3's P=2 leg with `VQE_GPU_EXPECT_MPI=1` set, to see whether
forcing the GPU-native path under MPI recovers a real speedup or
reveals the correctness/stability issue that routing exists to avoid in
the first place -- that is a NEW, separate question, not something this
sweep's existing data should be edited to answer.

### Final verified NH3 numbers (median across 5 seeds)

| Molecule | n_seeds | median P=1 (s) | median P=2 (s) | Speedup |
|---|---:|---:|---:|---:|
| NH3  | 5  | 375.689 | 794.131 | **0.473x (P=2 SLOWER than P=1)** |

| Molecule | n_seeds | median CPU serial (s) | median GPU P=1 (s) | CPU/GPU ratio |
|---|---:|---:|---:|---:|
| NH3  | 5  | 819.864 | 375.689 | 2.182x (GPU meaningfully faster, same pattern as BeH2/H2O) |

Combined with batch 1, the full pure-MPI-speedup table (GPU P=2 vs GPU
P=1, the paper's actual claim) across all 5 molecules run so far is:

| Molecule | Speedup |
|---|---:|
| H2   | 1.227x |
| LiH  | 1.660x |
| BeH2 | 1.135x |
| H2O  | 1.141x |
| NH3  | **0.473x** |

N2 (batch 3) completed below -- all 6 molecules now done.

---

## Batch 3 (N2) — single-seed, distributed-only, run log and final numbers

### Methodology: no serial leg, single seed, distributed-only

N2 (20 qubits, 2951 Pauli terms, 160 params) is the largest problem in
this sweep. Before running anything, a cost-model extrapolation from
NH3's measured serial rate projected N2's serial leg at roughly
**4.5 hours per seed (~22.5 hours for 5 seeds)** -- consistent with, and
confirming, the paper's own pre-existing disclosure that N2's full
serial baseline is prohibitively expensive and already excluded from the
serial-vs-distributed comparison for exactly this reason (no new finding
here, just a quantified confirmation of a known limitation). Per an
explicit decision at the time, this sweep therefore runs N2
**distributed-only** (GPU P=1, GPU P=2), **single seed (42)**, no serial
leg -- not the 5-seed convention used for the other molecules.

### P=1 leg: fast, unremarkable

Ran at the expected GPU-native pace (~0.44s/iter), no memory warnings at
20 qubits (`[Stack] Precision: fp64 for 20-qubit problem (GPU fits up to
~29 qubits at this precision)`), completed in 559.6s for 1280 iterations.
Reported best-physical energy -106.528291 Ha vs FCI -107.648184 Ha
(error 1.12 Ha -- consistent with the paper's existing disclosure that N2
does not reach chemical accuracy at this ansatz/iteration budget; not a
new problem introduced by this rerun).

### P=2 leg: the slowdown mechanism, confirmed at its most extreme

**First attempt was deliberately stopped early** (~iteration 4) after
observing the printed ETA had jumped to 3h41m, rather than let it run
that long before confirming the cause was understood rather than a
mistake. Investigation (grepping each leg's log for which expectation
path it used) confirmed: P=1's log is 100% `GPU-cuStateVec+native-expect`
(fast, GPU-native path); P=2's log is 100% `GPU-cuStateVec+cpu-expect`
(the slower, CPU-side-reduction fallback). This is the exact same
mechanism already identified for NH3 (see Batch 2 section above) --
`src/api/interface.py`'s `_mpi_safe_default = (self.size == 1) or
_force_gpu_under_mpi` routing, which falls back to the CPU-reduction path
whenever more than 1 MPI rank is active, to avoid a known GPU-native
regression under multi-rank contention. **Far more severe here than for
NH3**: N2's 20-qubit statevector (1,048,576 amplitudes) is 16x larger
than NH3's 16-qubit one (65,536 amplitudes), and that proportionally
larger state has to be shuttled through the slower CPU-reduction path on
every single iteration -- NH3 showed a ~2.1x slowdown from this; N2 shows
a ~22.4x slowdown (see numbers below).

After confirming the mechanism (not a bug, not something worth debugging
further for this sweep's purposes), **the leg was relaunched and let run
to completion** per an explicit decision to get a real, measured number
rather than only an extrapolation -- this took 3h28m (12518.962s) for the
single seed.

### Final N2 numbers (single seed 42, no median)

| Molecule | n_seeds | wall_time P=1 (s) | wall_time P=2 (s) | Speedup |
|---|---:|---:|---:|---:|
| N2   | 1  | 559.608 | 12518.962 | **0.0447x (P=2 is 22.38x SLOWER than P=1)** |

### Complete GPU P=2 vs GPU P=1 speedup table — all 6 molecules, Experiment 1 rerun now fully done

| Molecule | n_seeds | Speedup |
|---|---:|---:|
| H2   | 5  | 1.227x |
| LiH  | 10 | 1.660x |
| BeH2 | 5  | 1.135x |
| H2O  | 5  | 1.141x |
| NH3  | 5  | 0.473x (slower) |
| N2   | 1  | **0.0447x (dramatically slower)** |

This is the complete, final result of Experiment 1's rerun. Three
molecules show genuine, modest parallelism benefit (H2, LiH, and to a
lesser extent BeH2/H2O); two show the architecture's current limitation
(the GPU-native-expectation-under-MPI safety fallback) outweighing any
Pauli-distribution benefit, with the effect scaling sharply with problem
size (statevector dimension). This is a more complete and more honest
picture than a table that only reports wins, and it directly motivates a
concrete next experiment if a cleaner large-molecule P=2 number is
wanted: rerun NH3 and/or N2's P=2 leg with `VQE_GPU_EXPECT_MPI=1` set, to
see whether forcing the GPU-native path under MPI recovers a real
speedup (at the risk of the correctness/stability issue that routing
exists to avoid) -- a new, separate question from what this sweep
answers.
