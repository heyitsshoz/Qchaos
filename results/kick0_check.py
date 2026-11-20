#!/usr/bin/env python3
"""Kicked rotor at kick 0: two packets one cell apart (the kr-trajectory default: (4.7, 3.0) and one cell further
in q and p). Their cell distributions are translates of each other by exactly one cell, yet their W1 is slightly
below the shift sqrt(2) 2 pi / m. This script measures, for small m (run from the repository root, seconds):

  * how exactly the second distribution is the first shifted by one cell in both directions;
  * the deficit 1 - W1 / shift;
  * the mass of the distribution more than 3 cells from its most probable cell (torus distance), i.e. the far
    tails produced by the cells' sharp momentum windows, which lie spread around the torus.

    python results/kick0_check.py 32 64 128
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import quantum_physical_distance as q

for m in (int(x) for x in sys.argv[1:] or ["32", "64", "128"]):
    cell = 2.0 * math.pi / m
    x0, p0 = 4.7, 3.0
    P1 = q._kr_wannier_proj(q._kr_make_packet(m, x0, p0, np), m, np)
    P2 = q._kr_wannier_proj(q._kr_make_packet(m, (x0 + cell) % (2 * math.pi), (p0 + cell) % (2 * math.pi), np), m, np)
    shifted = np.roll(np.roll(P1, 1, axis=0), 1, axis=1)
    res = q._exact_w1_on_grid((P1.ravel(), P2.ravel(), (m, m), (cell, cell), (0, 1), 0.0))
    shift = math.sqrt(2.0) * cell
    i, j = np.unravel_index(np.argmax(P1), P1.shape)
    a = np.arange(m)
    di = np.minimum(np.abs(a - i), m - np.abs(a - i))[:, None]
    dj = np.minimum(np.abs(a - j), m - np.abs(a - j))[None, :]
    far = float(P1[np.sqrt(di ** 2 + dj ** 2) > 3].sum())
    print(f"m = {m}: max |P2 - P1 shifted by one cell| = {np.abs(P2 - shifted).max():.1e}; "
          f"W1 / shift = {res['physical_dist'] / shift:.5f} (deficit {100 * (1 - res['physical_dist'] / shift):.3f} %); "
          f"mass beyond 3 cells {100 * far:.2f} %")
