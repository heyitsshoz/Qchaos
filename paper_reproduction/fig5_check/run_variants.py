"""Upsilon = W1(long-time distribution, uniform) for every packet at m = 30, K = 0.9 and 1.5, in five variants:

  A        the formula of qkr.longTimeAvg at commit c828da9 on np.linalg.eig vectors, groups at 1e-6, clipped
           and renormalised as chaoIndic does. It depends on the eigenvectors LAPACK returns inside the
           degenerate groups, so it is one realisation, not a unique value.
  B        projector average over the same groups, each group orthonormalised (merging at 1e-6).
  C        B over Planck cells (FFT inside each momentum block, their phi2Ph).
  D        exact infinite-time average: the parity sectors n -> -n diagonalised separately (complex Schur),
           every level its own group (no merging).
  D_cells  D over Planck cells.

Usage:  python run_variants.py [m]          (m = 30 by default; about 12 minutes at m = 30 with 2 threads)
Writes results/fig5_m<m>_K<K>.csv (one row per packet) and results/summary_m<m>.json.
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
OUT = os.path.join(HERE, "results")


def main():
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    N = m * m
    os.makedirs(OUT, exist_ok=True)
    pts, Phi = c.packets(m)
    report = {"m": m, "N": N, "packets": len(pts), "numpy": np.__version__, "scipy": scipy.__version__,
              "python": platform.python_version(),
              "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
              "K": {}}
    for K in (0.9, 1.5):
        t0 = time.perf_counter()
        L_old, L_new = c.truncations(K)
        U = c.floquet_bessel(m, K, L_new)
        eye = np.eye(N)
        rep = {"truncation_corrected": L_new, "unitarity": float(np.abs(U.conj().T @ U - eye).max()),
               "distance_to_DFT_operator": float(np.abs(U - c.floquet_exact(m, K)).max())}

        lam, V = np.linalg.eig(U)
        groups = c.groups_of(lam)
        multi = [g for g in groups if g.size > 1]
        rep["groups_at_1e-6"] = len(multi)
        rep["largest_group"] = int(max([g.size for g in groups]))
        rep["eig_orthonormality"] = float(np.abs(V.conj().T @ V - eye).max())
        resA = c.einsum_average(Phi, lam, V)
        rep["A_total_mass"] = [float(resA.real.sum(1).min()), float(resA.real.sum(1).max())]
        rep["A_negative_entries"] = int((resA.real < -1e-12).sum())
        rep["A_max_imaginary_part"] = float(np.abs(resA.imag).max())
        P = {"A": c.chao_indic_input(resA)}
        Q = c.orthonormalise_groups(V, groups)
        P["B"] = c.projector_average(m, Phi, Q, groups)
        P["C"] = c.projector_average(m, Phi, Q, groups, cells=True)

        lam_p, V_p, sector, diag = c.parity_eigensystem(U)
        rep["parity"] = diag
        singletons = [np.array([k]) for k in range(N)]
        P["D"] = c.projector_average(m, Phi, V_p, singletons)
        P["D_cells"] = c.projector_average(m, Phi, V_p, singletons, cells=True)
        for name in ("B", "C", "D", "D_cells"):
            mass = P[name].sum(1)
            rep[f"{name}_total_mass_deviation"] = float(np.abs(mass - 1).max())

        values, rep["variants"], widths = {}, {}, []
        for name, prob in P.items():
            v, solver, width = c.upsilon(prob, m)
            values[name] = v
            rep["variants"][name] = c.summary(v)
            rep["solver"] = solver
            if width is not None:
                widths.append(width)
            print(f"K = {K}  {name:8s} {c.fmt(v)}", flush=True)
        rep["largest_relative_interval_width"] = max(widths) if widths else None
        rank = lambda x: np.argsort(np.argsort(x))
        rep["rank_correlation_A_vs_D_cells"] = float(np.corrcoef(rank(values["A"]), rank(values["D_cells"]))[0, 1])
        rep["seconds"] = round(time.perf_counter() - t0, 1)
        report["K"][str(K)] = rep

        header = "q_over_2pi,p_over_2pi," + ",".join(values)
        table = np.column_stack([pts / (2 * np.pi)] + [values[k] for k in values])
        np.savetxt(os.path.join(OUT, f"fig5_m{m}_K{K}.csv"), table, delimiter=",", header=header, comments="",
                   fmt="%.12g")
    with open(os.path.join(OUT, f"summary_m{m}.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {OUT}/fig5_m{m}_K*.csv and summary_m{m}.json")


if __name__ == "__main__":
    main()
