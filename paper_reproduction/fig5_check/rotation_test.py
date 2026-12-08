"""K = 0.9, m = 30: rotate the eigenvectors inside every degenerate group (|lam_i conj(lam_j) - 1| <= 1e-6) by a
random unitary. The true long-time average does not change; the formula of qkr.longTimeAvg (commit c828da9)
does. The rotation acts on an orthonormal basis: np.linalg.eig vectors with every group orthonormalised by QR.

For each rotated basis the script reports, against the unrotated orthonormal basis:
  * the largest change of one entry of the formula's raw output (before clipping; no transport);
  * the total masses, and the largest l1 change after chaoIndic's clip and renormalisation;
  * the largest change of Upsilon = W1(., uniform), over the 8 packets whose distributions change most (default)
    or over all packets (--all);
  * for comparison, the same for the projector average, which must not change.
The unrotated basis starts from the vectors LAPACK returns inside the groups, which change with the number of BLAS
threads, so the formula's numbers change with it as well; the thread settings are recorded in the output.

Usage:  python rotation_test.py [--all] [--seed S]      (about a minute; --all about 10 minutes)
"""
import argparse
import json
import os

import numpy as np

import common as c

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="compute Upsilon for every packet")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rotations", type=int, default=2)
    args = ap.parse_args()
    m, K, top = 30, 0.9, 8
    _, Phi = c.packets(m)
    U = c.floquet_bessel(m, K, c.truncations(K)[1])
    lam, V = np.linalg.eig(U)
    groups = c.groups_of(lam)
    multi = [g for g in groups if g.size > 1]
    Q = c.orthonormalise_groups(V, groups)
    out = {"groups": len(multi), "orthonormality_after_qr": float(np.abs(Q.conj().T @ Q - np.eye(m * m)).max()),
           "seed": args.seed, "all_packets": args.all,
           "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
           "rotations": []}
    raw0 = c.einsum_average(Phi, lam, Q).real
    P0 = c.chao_indic_input(raw0)
    B0 = c.projector_average(m, Phi, Q, groups)
    out["formula_total_mass_unrotated"] = [float(raw0.sum(1).min()), float(raw0.sum(1).max())]
    rng = np.random.default_rng(args.seed)
    for r in range(args.rotations):
        W = Q.copy()
        for idx in multi:
            R, _ = np.linalg.qr(rng.normal(size=(idx.size, idx.size)) + 1j * rng.normal(size=(idx.size, idx.size)))
            W[:, idx] = Q[:, idx] @ R
        raw = c.einsum_average(Phi, lam, W).real
        P = c.chao_indic_input(raw)
        B = c.projector_average(m, Phi, W, groups)
        l1 = np.abs(P - P0).sum(1)
        sel = np.arange(len(P)) if args.all else np.argsort(l1)[::-1][:top]
        u_new, solver, _ = c.upsilon(P[sel], m)
        u_old, _, _ = c.upsilon(P0[sel], m)
        rec = {"largest_raw_entry_change": float(np.abs(raw - raw0).max()),
               "formula_total_mass": [float(raw.sum(1).min()), float(raw.sum(1).max())],
               "largest_l1_change_after_clip_and_renormalise": float(l1.max()),
               "largest_upsilon_change": float(np.abs(u_new - u_old).max()),
               "upsilon_packets": int(len(sel)), "solver": solver,
               "projector_average_largest_entry_change": float(np.abs(B - B0).max())}
        out["rotations"].append(rec)
        print(json.dumps(rec), flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "rotation_test.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
