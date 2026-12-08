# Fig. 5 check: scripts and numbers

An independent re-implementation of the Fig. 5 calculation of Z. Wang, Y. Wang and B. Wu, Phys. Rev. E 103,
042209 (2021), written from `kickedRotor/kickedRotorStatXP.py` and `kickedRotor/qkr.py` at commit `c828da9` of
github.com/wzdlc1996/PhysicalDistance (read, not imported). It checks the published value ranges of Fig. 5(b)
and (d).

Yusuf Tahir, School of Interwoven Arts and Sciences, Krea University. MIT licence (`LICENSE`).

## Requirements

numpy and scipy, plus a transport solver:

* **certified (used for the numbers below):** the Qchaos repository on `PYTHONPATH` (its `qpd.transport.grid_w1`
  returns an interval that contains the exact W1, rounding included; it needs numba). Inside the repository this
  folder is `paper_reproduction/fig5_check/`; run the scripts from the repository root, e.g.
  `PYTHONPATH=. python paper_reproduction/fig5_check/run_variants.py`;
* **otherwise:** POT (`pip install pot`); `ot.emd2` is exact up to rounding but gives no interval.

The scripts pick the certified solver when `qpd` can be imported and record which one they used. They write their
output to `results/` in this folder.

## Scripts

| script | what it shows | time at m = 30 |
|---|---|---|
| `run_variants.py` | Upsilon for all 900 packets at K = 0.9 and 1.5 in the five variants below; per-packet values in `results/fig5_m30_K*.csv`, summary and diagnostics in `results/summary_m30.json` | 12 min |
| `threshold_sweep.py` | K = 0.9: Upsilon when the levels closer than tol are merged, for other thresholds than B and D (default 1e-9 and 1e-5); `results/threshold_sweep_m30_K0.9.json` | 1.5-2.5 min per threshold |
| `k09_diagnostics.py` | K = 0.9: both truncations, the 186 pairs at 1e-6 and their parity, the splittings, and the total mass, negative entries and imaginary part of the committed formula | 1 min |
| `rotation_test.py` | random unitaries inside every group of an orthonormal basis: the change of one raw entry, of the normalised distribution and of Upsilon, for the committed formula and for the projector average | 1 min (`--all`: 10 min) |
| `einsum_fix_check.py` | m = 10, 12, 14: the committed and the corrected einsum string against the projector average | seconds |

`common.py` holds the model: the Floquet operator (their `blc()` sum), the packets (their `gaus()`), the grouping,
the committed formula, the projector average, the parity sectors, the Planck-cell transform (their `phi2Ph`) and
the transport.

## Conventions

N = m^2 momentum states, hbar = 2 pi / N; Floquet operator in the momentum basis, free evolution then kick, Bessel
sum over |l| <= max(1, int(3K/pi)); packets of width 2 pi / m at (q, p) = (x, y) 2 pi / m, not periodised in q
(their `gaus()`; see Notes); distribution index n at (n // m, n % m) 2 pi / m with the per-component torus
distance (their `xpGrid` and `disMat`); target uniform.

## Variants

| | long-time average | distribution over |
|---|---|---|
| A | the committed formula of `qkr.longTimeAvg` on `np.linalg.eig` vectors, groups at 1e-6, clipped and renormalised as `chaoIndic` does | momentum states |
| B | projector average, groups at 1e-6, each group orthonormalised | momentum states |
| C | as B | Planck cells |
| D | exact infinite-time average: parity sectors n -> -n diagonalised separately (complex Schur), no merging | momentum states |
| D_cells | as D | Planck cells |

## Results (m = 30)

Published (caption of Fig. 5): K = 0.9 [1.07, 82.3]; K = 1.5 [0.03, 1.41].

| variant | K = 0.9 min | median | max | K = 1.5 min | median | max |
|---|---|---|---|---|---|---|
| A | 0.3745 | 0.7571 | 1.4734 | 0.0334 | 0.3875 | 1.4102 |
| B | 0.5249 | 1.1544 | 1.4734 | 0.0334 | 0.3875 | 1.4102 |
| C | 0.8370 | 1.3239 | 2.1260 | 0.3762 | 0.5627 | 2.0948 |
| D | 0.3706 | 0.7071 | 1.4734 | 0.0334 | 0.3875 | 1.4102 |
| D_cells | 0.6470 | 0.9200 | 2.1260 | 0.3762 | 0.5627 | 2.0948 |

Every W1 behind this table carries a certified interval of relative width at most 3.4e-13. Run of 7 Dec 2026: numpy 2.5.5,
scipy 1.18.1, 2 BLAS threads. At K = 1.5 no two levels are closer than
1e-6 (the smallest spacing inside a parity sector is 4.0e-05), so A, B and D coincide.

Merging threshold at K = 0.9, momentum states (D and B from the table above, the other two rows from
`threshold_sweep.py`, run of 8 Dec 2026 with the same versions and thread settings; certified intervals of
relative width at most 1.6e-13):

| levels merged | merged pairs | min | median | max |
|---|---|---|---|---|
| none (D) | 0 | 0.3706 | 0.7071 | 1.4734 |
| closer than 1e-9 | 155 | 0.4331 | 1.0581 | 1.4734 |
| closer than 1e-6 (B) | 186 | 0.5249 | 1.1544 | 1.4734 |
| closer than 1e-5 | 195 | 0.5609 | 1.1627 | 1.4734 |

Every merged group is a pair of levels of opposite parity.

K = 0.9 diagnostics (`results/summary_m30.json`, `results/k09_diagnostics_threads-2.json`):

* corrected operator unitary to 3.7e-15, equal to the DFT-built operator to 3.7e-14;
* 186 pairs at 1e-6, all of opposite parity (none inside a sector); splittings from
  1.4e-16 to 8.3e-07, 114 of them below 1e-13;
  smallest spacing inside a sector 4.8e-05;
* `np.linalg.eig` vectors orthonormal only to 0.89; on them the committed formula gives total
  mass 0.226-1.776, 677 negative entries and an imaginary part up to 5.4e-03
  (485 packets above the 1e-6 threshold of the warning in `qkr.longTimeAvg`);
* on the same vectors orthonormalised inside each group (to 4e-09) the committed formula gives total
  mass 0.65-1.35.

Rotation test (`results/rotation_test.json`, seed 1, two rotations, 2 BLAS threads):

| | rotation 1 | rotation 2 |
|---|---|---|
| largest change of one raw entry (committed formula) | 0.030 | 0.025 |
| largest l1 change after clip and renormalisation | 0.73 | 0.43 |
| largest change of Upsilon (8 packets that change most) | 0.513 | 0.330 |
| largest change of one entry, projector average | 1e-16 | 8e-17 |

With one BLAS thread the starting vectors differ, and the first three rows read 0.027 and 0.027, 0.63 and 0.67,
0.423 and 0.430; the last row stays at about 1e-16.

Small grids (`results/einsum_fix_check.json`, 1 BLAS thread): the corrected string equals the projector average to
2e-16; the committed one differs by 0.05-0.16, on LAPACK's vectors and on an orthonormal basis alike. Over 1-4 BLAS
threads the committed one differs by 0.04-0.17 and the corrected one stays below 3e-16.

## Notes

* **A is one realisation.** At K = 0.9, 114 of the 186 pairs are split by less than 1e-13, so the vectors LAPACK
  returns inside them are fixed only by rounding and change with the number of BLAS threads; A changes with them,
  and so do the committed formula's numbers in `k09_diagnostics.py`, `rotation_test.py` and `einsum_fix_check.py`.
  Every script records its thread settings in its output.
* **B, C, D and D_cells are reproducible.** The projector average does not depend on the basis chosen inside a
  group. For D the two members of each doublet come from different parity sectors, and inside a sector no two
  levels are closer than about 5e-5 at K = 0.9, so the eigenvectors are fixed by symmetry, not by rounding.
  Recomputed with one BLAS thread instead of two (34 packets at each K), B, C, D and D_cells agree with the CSVs to
  5e-12; A at K = 0.9 differs by up to 0.06.
* **The merging threshold is a timescale.** Treating levels closer than tol as degenerate is roughly an average
  over 1/tol kicks. D (no merging) is the strict infinite-time limit; for the 114 pairs split below 1e-13 it
  applies only after more than 1e13 kicks. B (tol = 1e-6) averages over times long compared with the dephasing
  inside each sector (about 2 x 10^4 kicks) but shorter than the tunnelling of the pairs it merges (roughly
  1/splitting: at least 1.2e6 kicks). Between 1e-6 and 1e-5 the median changes little (1.1544 to 1.1627);
  tol = 1e-9 (about 1e9 kicks) lies between D and B, with a median of 1.0581.
* **What the rotation test measures.** The committed formula's raw entries move by a few 1e-2; after the clip and
  renormalisation the distributions move by up to about 0.7 in l1 and Upsilon by up to about 0.5. The projector
  average does not move (about 1e-16).
* **Packets at the edge.** Like theirs, the packets are not periodised in q: those centred within about two cells
  of q = 0 (scan columns x = 28, 29, 0, 1, 2) are cut at the edge of [0, 2 pi), and the one at x = 0 is half a
  Gaussian. All values above use these packets. The K = 1.5 minimum of A, B and D, 0.0334, is the half packet at
  (0, 0), and the K = 0.9 minimum at 1e-5 is the packet at (0, 3). Recomputed with every packet periodised in q
  (the Gaussian summed over its periodic images), the K = 1.5 minimum of D is 0.0388 (median 0.3869); at K = 0.9
  the minima and medians become 0.3706 and 0.7115 (D), 0.4331 and 1.0684 (1e-9), 0.5277 and 1.1537 (B), 0.5828
  and 1.1609 (1e-5), with the maximum 1.4743 in all four; D_cells keeps its ranges (K = 1.5 median 0.5590). In
  these maps a single packet's value changes by at most 0.29 at x = 0, 0.09 at x = 1 and 29, 0.02 at x = 2 and
  28, and less than 3e-3 elsewhere.
