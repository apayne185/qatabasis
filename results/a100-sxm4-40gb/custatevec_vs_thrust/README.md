# Aer GPU: Thrust kernels vs cuStateVec (A100, 2026-12-12)

**Question.** The paper and older logs called the stack's GPU path "cuStateVec". Was it?

**Answer: no.** Every GPU number the stack has produced came from Qiskit Aer's own CUDA Thrust kernels.

- The image (`Dockerfile`) builds `qiskit-aer==0.17.2` from source with only `AER_THRUST_BACKEND=CUDA`, without `AER_ENABLE_CUQUANTUM`.
- In that image, `AerSimulator(method="statevector", device="GPU", cuStateVec_enable=True)` raises `RuntimeError: Simulation device "GPU" does not support cuStateVec on this system`. No Aer shared object links or contains cuStateVec.
- `custatevec-cu12 1.15.1` is installed in the image only as a dependency of `pennylane-lightning-gpu`. Aer does not use it.
- The stack never passed `cuStateVec_enable=True`. The "cuStateVec" strings in logs and result JSONs before 2026-12-12 were hard-coded labels.

The PyPI `qiskit-aer-gpu` 0.18.4 wheel does link cuStateVec (`libcustatevec.so.1` from `cuquantum-cu12 24.8.0`). With that wheel, `cuStateVec_enable=True` is honoured: the result metadata reports `cuStateVec_enable: True`. No `qiskit-aer-gpu` wheel exists for 0.17.2. This allows a same-build Thrust vs cuStateVec comparison.

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB, driver 580.105.08, Lambda Cloud |
| Workload | Stack's native GPU expectation path: bound `EfficientSU2(reps=2, entanglement="linear")` (HWE tier), statevector built on the GPU, `save_expectation_value` of a 3n−1-term Pauli sum on the same GPU state |
| Precision | fp64 (the stack's A100 default) |
| Timing | 2 warm-up runs, then the median of 7 timed `sim.run(...).result()` calls (wall clock), seed 42 |
| Script | `benchmarks/custatevec_vs_thrust.py` |
| Environments | `aer0172_source_pip_freeze.txt` (the paper's image), `aer0184_wheel_pip_freeze.txt` (the same image with the Aer source build swapped for the `qiskit-aer-gpu==0.18.4` wheel) |

## Results (median wall clock per evaluation)

| Qubits | Gates | 0.17.2 source, Thrust (paper build) | 0.18.4 wheel, Thrust | 0.18.4 wheel, cuStateVec | cuStateVec speedup vs Thrust (same build) | Max ⟨H⟩ difference across the 3 configs |
|---|---|---|---|---|---|---|
| 12 | 94 | 4.12 ms | 4.04 ms | 5.55 ms | 0.73x | 8.9e-15 |
| 16 | 126 | 6.37 ms | 6.48 ms | 7.70 ms | 0.84x | 1.1e-14 |
| 20 | 158 | 9.05 ms | 8.89 ms | 9.67 ms | 0.92x | 1.1e-14 |
| 22 | 174 | 15.82 ms | 14.53 ms | 14.24 ms | 1.02x | 1.4e-14 |
| 24 | 190 | 34.59 ms | 34.72 ms | 28.99 ms | 1.20x | 1.1e-14 |
| 26 | 206 | 121.03 ms | 121.40 ms | 94.55 ms | 1.28x | 2.1e-14 |
| 28 | 222 | 485.41 ms | 485.76 ms | 356.92 ms | 1.36x | 2.8e-14 |

## Reading

1. **The results are identical.** The three configurations agree on ⟨H⟩ to within 3e-14, which is fp64 round-off. The relabel changes no energy result.
2. **The paper's build matches the 0.18.4 wheel's Thrust path.** At every size the two are within 1–9 %. The source build isn't a slow outlier.
3. **cuStateVec only helps above about 22 qubits.** At 12–20 qubits it is 8–27 % *slower*, because it has a fixed per-call overhead. It reaches parity at 22 qubits and is 1.20–1.36x faster at 24–28 qubits, where the statevector is large and the run is limited by memory bandwidth.
4. **For the paper, the Thrust path wasn't a handicap.** The molecules run on the A100 (H2 4q through N2 20q) are all in the range where cuStateVec is slower or no faster. Enabling cuStateVec would matter only for the ≥24-qubit range (e.g. CO2 at 30q).

These are single-evaluation timings on one GPU. They don't include MPI, SPSA or the stack's per-iteration overheads.
