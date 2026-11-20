#!/usr/bin/env python3
"""Population-weighted versus Cauchy-Schwarz eigenvector bound of the kicked-rotor infinite-time map (K = 0.9,
packets on every second cell centre), for small m: run from the repository root,

    python results/kr_bound_gain.py 16 24 32 48

Prints, per m, the l1 bound of form (b) (one number for all packets), the median and largest bound of form (a),
and their ratio (docs/METHODS.md, Section 6). Seconds per m at these sizes; do not use large m on a workstation."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import quantum_physical_distance as q
from qpd.spectral import kr_embed, kr_parity_eig

for m in (int(x) for x in sys.argv[1:] or ["16", "24", "32", "48"]):
    N = m * m
    _, half, free = q._kr_phases(m, 0.9)
    parts = kr_parity_eig(N, half, free)
    to_pos = lambda O, basis: half.conj()[:, None] * kr_embed(O.astype(np.complex128), basis, N)
    cell = 2.0 * math.pi / m
    pts = [((ix + 0.5) * cell, (ip + 0.5) * cell) for ix in range(0, m, 2) for ip in range(0, m, 2)]
    packets = q._kr_make_packet(m, np.array([p[0] for p in pts])[:, None], np.array([p[1] for p in pts])[:, None], np)
    _, both, weighted, cs, info = q._kr_long_time_cells(parts, to_pos, packets, m)
    print(f"m = {m}: Cauchy-Schwarz (b) {cs:.2e}; population-weighted (a) median {np.median(weighted):.2e}, largest "
          f"{weighted.max():.2e}; (b)/(a) median x{cs / np.median(weighted):.0f}, smallest x{cs / weighted.max():.0f}; "
          f"orthonormality defect {info['orthonormality_defect']:.1e}")
