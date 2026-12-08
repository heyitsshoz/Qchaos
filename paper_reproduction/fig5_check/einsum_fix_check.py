"""The one-character fix of qkr.longTimeAvg, checked on small grids. Evaluated literally, the fixed string has no
contraction path cheaper than order N^4 (3.3e12 floating-point operations at m = 30 by np.einsum_path, against
2.9e9 for the committed string), so both strings are evaluated here only for m <= 14.

  committed:  np.einsum("ij,kj,ji,ka,aj->ai", V, Delta, V^H, psiE, psiE^H)
  fixed:      np.einsum("ik,kj,ji,ka,aj->ai", V, Delta, V^H, psiE, psiE^H)
with psiE = V^H psi. Both are compared with the projector average sum_G P_G rho P_G; the fixed string needs an
orthonormal basis inside each degenerate group (QR), the committed one is shown on LAPACK's vectors and on that
orthonormal basis. The committed string's deviation depends on the vectors LAPACK returns inside the groups, so it
changes with the number of BLAS threads; the fixed string's does not. Usage:  python einsum_fix_check.py
"""
import json
import os

import numpy as np

import common as c

HERE = os.path.dirname(os.path.abspath(__file__))


def literal(spec, Phi, lam, V):
    D = c.degenerate(lam).astype(float)
    psiE = V.conj().T @ Phi.T
    return np.einsum(spec, V, D, V.conj().T, psiE, psiE.conj().T, optimize=True)


def main():
    rows = []
    threads = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    for m, K in ((10, 0.3), (12, 0.3), (14, 0.5)):
        _, Phi = c.packets(m)
        U = c.floquet_bessel(m, K, c.truncations(K)[1])
        lam, V = np.linalg.eig(U)
        groups = c.groups_of(lam)
        Q = c.orthonormalise_groups(V, groups)
        exact = c.projector_average(m, Phi, Q, groups)
        old_lapack = literal("ij,kj,ji,ka,aj->ai", Phi, lam, V)
        old_orth = literal("ij,kj,ji,ka,aj->ai", Phi, lam, Q)
        new_orth = literal("ik,kj,ji,ka,aj->ai", Phi, lam, Q)
        row = {"m": m, "K": K, "groups": sum(g.size > 1 for g in groups),
               "committed_on_lapack_vectors": float(np.abs(old_lapack - exact).max()),
               "committed_on_lapack_vectors_total_mass": [float(old_lapack.real.sum(1).min()),
                                                          float(old_lapack.real.sum(1).max())],
               "committed_on_orthonormal_basis": float(np.abs(old_orth - exact).max()),
               "fixed_on_orthonormal_basis": float(np.abs(new_orth - exact).max()),
               "fixed_total_mass_deviation": float(np.abs(new_orth.real.sum(1) - 1).max()), "threads": threads}
        rows.append(row)
        print(json.dumps(row), flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "einsum_fix_check.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
