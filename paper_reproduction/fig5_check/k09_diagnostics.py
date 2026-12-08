"""K = 0.9, m = 30: the operator, its degenerate pairs, and what the formula of qkr.longTimeAvg (commit c828da9)
returns on np.linalg.eig vectors. No transport; under a minute.

Usage:  python k09_diagnostics.py [m]
The eigenvectors LAPACK returns inside pairs that are degenerate to rounding depend on the summation order, so
the negative-entry count, the total masses and the imaginary part change with the number of BLAS threads. To see
this, run the script twice, e.g. with OPENBLAS_NUM_THREADS=1 and with the default, and compare the output files
(results/k09_diagnostics_threads-<n>.json).
"""
import json
import os
import sys

import numpy as np

import common as c

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    N, K = m * m, 0.9
    eye = np.eye(N)
    _, Phi = c.packets(m)
    L_old, L_new = c.truncations(K)
    out = {"m": m, "K": K, "threads": os.environ.get("OPENBLAS_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")}

    U_old = c.floquet_bessel(m, K, L_old)
    lam_o, V_o = np.linalg.eig(U_old)
    mass_o = c.einsum_average(Phi, lam_o, V_o).real.sum(1)
    out["committed_truncation"] = {
        "L": L_old, "unitarity": float(np.abs(U_old.conj().T @ U_old - eye).max()),
        "eigenvalues_off_unit_circle_1e-6": int((np.abs(np.abs(lam_o) - 1) > 1e-6).sum()),
        "smallest_abs_eigenvalue": float(np.abs(lam_o).min()),
        "total_mass_range": [float(mass_o.min()), float(mass_o.max())]}

    U = c.floquet_bessel(m, K, L_new)
    lam, V = np.linalg.eig(U)
    res = c.einsum_average(Phi, lam, V)
    pairs = np.argwhere(np.triu(c.degenerate(lam), 1))
    Be, Bo = c.parity_bases(N)
    le = np.linalg.eigvals(Be.T @ U @ Be)
    lo = np.linalg.eigvals(Bo.T @ U @ Bo)
    close = lambda a, b: np.abs(a[:, None] * b.conj()[None, :] - 1) <= c.TOL
    split = np.abs(le[:, None] * lo.conj()[None, :] - 1)
    split = np.sort(split[split <= c.TOL])
    out["corrected_truncation"] = {
        "L": L_new, "unitarity": float(np.abs(U.conj().T @ U - eye).max()),
        "distance_to_DFT_operator": float(np.abs(U - c.floquet_exact(m, K)).max()),
        "eig_orthonormality": float(np.abs(V.conj().T @ V - eye).max()),
        "pairs_at_1e-6": int(len(pairs)),
        "parity_leak": float(np.abs(Be.T @ U @ Bo).max()),
        "pairs_within_even_sector": int(np.triu(close(le, le), 1).sum()),
        "pairs_within_odd_sector": int(np.triu(close(lo, lo), 1).sum()),
        "even_odd_pairs": int(close(le, lo).sum()),
        "even_odd_splittings": {"min": float(split.min()), "median": float(np.median(split)), "max": float(split.max()),
                                "below_1e-15": int((split < 1e-15).sum()), "below_1e-13": int((split < 1e-13).sum()),
                                "below_1e-10": int((split < 1e-10).sum())},
        "formula_total_mass_range": [float(res.real.sum(1).min()), float(res.real.sum(1).max())],
        "formula_negative_entries": int((res.real < -1e-12).sum()),
        "formula_max_imaginary_part": float(np.abs(res.imag).max()),
        "packets_above_the_1e-6_imaginary_warning": int((np.abs(res.imag).max(1) > 1e-6).sum())}
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"k09_diagnostics_threads-{out['threads'] or 'default'}.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
