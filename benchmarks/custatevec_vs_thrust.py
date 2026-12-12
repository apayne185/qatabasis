"""Micro-benchmark: Aer GPU statevector with Thrust kernels vs cuStateVec.

Answers the reproducibility question "which GPU kernels produced the paper's
numbers?" The image's Aer 0.17.2 (built from source with
AER_THRUST_BACKEND=CUDA only) rejects cuStateVec_enable=True, so every GPU
number in the paper came from Aer's Thrust kernels. The PyPI qiskit-aer-gpu
0.18.x wheel does link cuStateVec, which lets one build compare both.

Workload = the stack's native GPU expectation path (interface.py
_expectation_on_gpu): bind an EfficientSU2 HWE ansatz (linear entanglement,
the hwe tier in problems.build_ansatz), build the statevector on the GPU,
and evaluate a Pauli sum on the same GPU state via save_expectation_value,
so the 2^n statevector never moves to the host.

Usage:
    python3 benchmarks/custatevec_vs_thrust.py --label <name> \
        --custatevec {0,1} --out results/<hw>/custatevec_vs_thrust/<name>.json
"""
import argparse
import json
import platform
import statistics
import time

import numpy as np
import qiskit
import qiskit_aer
from qiskit.circuit.library import EfficientSU2
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator


def pauli_sum(n: int) -> SparsePauliOp:
    # n Z_i terms + (n-1) Z_i Z_{i+1} terms + n X_i terms: a TFIM-shaped
    # observable with 3n-1 terms, cheap relative to the statevector build.
    terms = []
    for i in range(n):
        terms.append(("Z", [i], 1.0))
        terms.append(("X", [i], 0.5))
    for i in range(n - 1):
        terms.append(("ZZ", [i, i + 1], 0.25))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--custatevec", type=int, choices=[0, 1], required=True)
    ap.add_argument("--qubits", default="12,16,20,22,24,26,28")
    ap.add_argument("--reps", type=int, default=2, help="EfficientSU2 reps")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--precision", default="double", choices=["double", "single"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    opts = dict(method="statevector", device="GPU", precision=a.precision)
    # Only pass the flag when requested, so the 0.17.2 Thrust-only build
    # runs with exactly the options the stack uses (no cuStateVec_enable).
    if a.custatevec:
        opts["cuStateVec_enable"] = True
    sim = AerSimulator(**opts)

    rows = []
    for n in [int(x) for x in a.qubits.split(",")]:
        ansatz = EfficientSU2(n, reps=a.reps, entanglement="linear").decompose()
        rng = np.random.default_rng(a.seed)
        theta = rng.uniform(-0.1, 0.1, ansatz.num_parameters)
        op = pauli_sum(n)
        walls, aer_times, evs, md = [], [], [], {}
        for t in range(a.warmup + a.trials):
            qc = ansatz.assign_parameters(theta)
            qc.save_expectation_value(op, list(range(n)), label="ev")
            t0 = time.perf_counter()
            res = sim.run(qc).result()
            wall = time.perf_counter() - t0
            if not res.success:
                raise RuntimeError(f"n={n}: {res.status}")
            r0 = res.results[0]
            md = r0.metadata
            if t >= a.warmup:
                walls.append(wall)
                aer_times.append(r0.time_taken)
                evs.append(float(np.real(r0.data.ev)))
        row = {
            "num_qubits": n,
            "num_params": ansatz.num_parameters,
            "num_gates": sum(ansatz.count_ops().values()),
            "wall_s_median": statistics.median(walls),
            "wall_s_min": min(walls),
            "wall_s_all": walls,
            "aer_time_taken_s_median": statistics.median(aer_times),
            "expectation_value": evs[0],
            "metadata_cuStateVec_enable": md.get("cuStateVec_enable"),
            "metadata_device": md.get("device"),
            "metadata_method": md.get("method"),
            "metadata_fusion_applied": (md.get("fusion") or {}).get("applied"),
        }
        rows.append(row)
        print(f"[{a.label}] n={n:2d} wall_med={row['wall_s_median']*1e3:9.2f} ms "
              f"aer={row['aer_time_taken_s_median']*1e3:9.2f} ms "
              f"<H>={row['expectation_value']:+.10f} cuSV={row['metadata_cuStateVec_enable']}",
              flush=True)

    out = {
        "label": a.label,
        "custatevec_requested": bool(a.custatevec),
        "qiskit_aer_version": qiskit_aer.__version__,
        "qiskit_version": qiskit.__version__,
        "python": platform.python_version(),
        "precision": a.precision,
        "ansatz": f"EfficientSU2(reps={a.reps}, entanglement='linear').decompose()",
        "observable": "sum_i Z_i + 0.5 X_i + 0.25 sum_i Z_i Z_{i+1}",
        "warmup": a.warmup,
        "trials": a.trials,
        "seed": a.seed,
        "rows": rows,
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[{a.label}] saved {a.out}")


if __name__ == "__main__":
    main()
