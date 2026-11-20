#!/usr/bin/env python3
"""Why levels of different symmetry sectors are never merged (docs/METHODS.md, Section 5): the kicked-rotor chaos
measure Upsilon = W1(P_inf, uniform) at K = 0.9, m = 30, for packets on every cell centre, computed

  (1) as the code does: levels of different parity never merged, levels of one parity block merged only when
      closer than the numerical resolution;
  (2) with every pair of levels closer than a fixed tolerance merged, whatever their parity.

Run from the repository root (about a minute on a workstation):

    python results/degeneracy_check.py            # tolerance 1e-9
    python results/degeneracy_check.py 1e-6
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import quantum_physical_distance as q
from qpd.spectral import degenerate_groups, kr_embed, kr_parity_eig

m, K = 30, 0.9
tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-9
N = m * m
cell = 2.0 * math.pi / m
_, half, free = q._kr_phases(m, K)
parts = kr_parity_eig(N, half, free)
to_pos = lambda O, basis: half.conj()[:, None] * kr_embed(O.astype(np.complex128), basis, N)
pts = [((ix + 0.5) * cell, (ip + 0.5) * cell) for ix in range(m) for ip in range(m)]
packets = q._kr_make_packet(m, np.array([p[0] for p in pts])[:, None], np.array([p[1] for p in pts])[:, None], np)

# (1) the code's definition
P_code = q._kr_long_time_cells(parts, to_pos, packets, m)[0]

# (2) one tolerance for all levels
lam = np.concatenate([p[1] for p in parts])
Z = np.hstack([to_pos(p[2], p[4]) for p in parts])
groups = degenerate_groups(np.angle(lam), tol, periodic=True)
A = q._kr_cell_amplitudes(Z, m)                      # <cell|z_k>
C = Z.conj().T @ packets.T                           # <z_k|psi>
P_tol = np.zeros((N, len(pts)))
for g in groups:
    P_tol += np.abs(A[:, g] @ C[g]) ** 2
P_tol = P_tol.T

uniform = np.full(N, 1.0 / N)
ups = []
for P in (P_code, P_tol):
    P = P / P.sum(axis=1, keepdims=True)
    ups.append(np.array([q._exact_w1_on_grid((P[i], uniform, (m, m), (cell, cell), (0, 1), 0.0))["physical_dist"]
                         for i in range(len(pts))]))
rel = np.abs(ups[1] - ups[0]) / ups[0]
cross = sum(1 for g in groups if g.size > 1)
print(f"K = {K}, m = {m}, {len(pts)} packets; tolerance {tol:g}: {cross} groups of several levels")
print(f"Upsilon (code's definition): {ups[0].min():.4f} - {ups[0].max():.4f}")
print(f"relative change with the tolerance: largest {100 * rel.max():.1f} %, median {100 * np.median(rel):.2f} %, "
      f"above 10 % for {int((rel > 0.1).sum())} packets")
