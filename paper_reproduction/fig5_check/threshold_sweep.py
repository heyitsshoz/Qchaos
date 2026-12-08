"""K = 0.9, m = 30: Upsilon when the levels closer than tol are merged into one group and averaged with the projector
of the group, for thresholds other than those of the momentum-basis variants of run_variants.py (D: tol = 0;
B: 1e-6).

Eigenvectors from the parity sectors n -> -n (complex Schur, orthonormal), groups |lam_i conj(lam_j) - 1| <= tol,
projector average, W1 to the uniform distribution as in run_variants.py. Merging the levels closer than tol amounts
roughly to averaging over 1/tol kicks.

Usage:  python threshold_sweep.py [tol ...]      (default 1e-9 1e-5; 1.5-2.5 minutes per threshold at m = 30)
Writes results/threshold_sweep_m30_K0.9.json.
"""
import json
import os
import platform
import sys
import time

import numpy as np
import scipy

import common as c

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    tols = [float(t) for t in sys.argv[1:]] or [1e-9, 1e-5]
    m, K = 30, 0.9
    U = c.floquet_bessel(m, K, c.truncations(K)[1])
    _, Phi = c.packets(m)
    lam, V, sector, diag = c.parity_eigensystem(U)
    out = {"m": m, "K": K, "numpy": np.__version__, "scipy": scipy.__version__, "python": platform.python_version(),
           "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
           "parity": diag, "thresholds": {}}
    for tol in tols:
        t0 = time.perf_counter()
        groups = c.groups_of(lam, tol)
        multi = [g for g in groups if g.size > 1]
        P = c.projector_average(m, Phi, c.orthonormalise_groups(V, groups), groups)
        v, solver, width = c.upsilon(P, m)
        out["thresholds"][f"{tol:g}"] = {
            "merged_groups": len(multi), "largest_group": int(max(g.size for g in groups)),
            "all_groups_even_odd_pairs": bool(all(g.size == 2 and sector[g[0]] != sector[g[1]] for g in multi)),
            "total_mass_deviation": float(np.abs(P.sum(1) - 1).max()), **c.summary(v),
            "solver": solver, "largest_relative_interval_width": width,
            "seconds": round(time.perf_counter() - t0, 1)}
        print(f"tol = {tol:g}: {len(multi)} groups merged  {c.fmt(v)}", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "threshold_sweep_m30_K0.9.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
