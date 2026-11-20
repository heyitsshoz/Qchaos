# Comparison with the paper

Z. Wang, Y. Wang and B. Wu, "Quantum chaos and physical distance between quantum states", Phys. Rev. E 103,
042209 (2021), doi:10.1103/PhysRevE.103.042209. The authors' code is public at
https://github.com/wzdlc1996/PhysicalDistance (Python for the kicked rotor and the spin chain; MATLAB, in
`pDistance_BH_codes.rar`, for Bose-Hubbard). Every statement below about that code names the file it was read in.

## 1. System sizes in the paper

Checked against the published PDF.

| Figure | Quantity | Size stated in the paper | Hilbert-space dimension |
|---|---|---|---|
| 4 | kicked rotor, distance in time | m = 30 (caption) | 900 |
| 5 | kicked rotor, chaos measure map | not stated. The authors' `kickedRotorStat.py` scans 3m packets per axis; our reading of the plotted grid (about 32 points per 2 pi) would then mean m of about 11 | not stated (900, the Fig. 4 size, is used for the factors in this repository) |
| 6 | Bose-Hubbard, distance in time | L = 6 to 9 (text: "increased from 6 to 9") | up to 3,321 (N = 80 bosons) |
| 7 | Bose-Hubbard, chaos measure map | L = 10, N = 99 (text) | 5,050 |
| 8, 9 | XXZ chain | 15 spins, 5 up, defect on site 2, open chain, J1 = 1, J2 = 0.5 (caption of Fig. 8) | 3,003 |

The paper computed W1 with the PyEMD package (its Refs. 41-42) and notes that its code could not handle larger
systems.

## 2. The paper's text versus the authors' code

Several published figures were made with choices that differ from the text. By default this repository
follows the text; `--paper-conventions` switches to the choices of the authors' code, which is what reproduces
the published curves.

| Figure | Paper text (default here) | Authors' code (`--paper-conventions`) |
|---|---|---|
| 4 | packet width sqrt(hbar_eff / 2) (Eq. 18); quantum step kick then free evolution, the same order as the classical map; "expectation" distance from the operators <q>, <p> | packet width 2 pi / m (`gaus()` in `kickedRotorDyna.py`); quantum step free evolution then kick (the Floquet matrix `blc()`), while the classical map kicks first; "expectation" distance between the centroids of the two cell distributions (`Edis`) |
| 5 | Upsilon = W1(P_inf, uniform) in the Planck-cell basis (Eq. 13) | W1 between the packet's occupation of the Floquet eigenstates and the uniform occupation, with cost sum over cells of (P_i - P_j)^2 between eigenstates (`chaoIndic` in `kickedRotorStat.py`, `geoDist` in `qkr.py`), on a 3m x 3m grid of packets |
| 6 | classical distance from the relative phases arg a_i - arg a_3 (as the text defines theta_i); n2 = 0.2475 | absolute phases arg a_1, arg a_2 (`plotLEcurves.m`); n2 = 0.24747 |
| 7 | a grid of `--bh-grid` points; energy shell mu +/- 3 sigma of the envelope of the section states; normalized cell energies; levels of different symmetry sectors never merged | grid steps 1/(3L) in n1 and 2 pi/(3L) in theta1 (`CI.m`); shell bounds (64.3, 93.3) at L = 10 (`QPSenvelope.m`); unnormalized cell energies (`E_Shell.m`); all levels closer than 1e-6 merged (`Eig_PQ.m`) |
| 9 | L1 distance between sorted up-spin positions (Eq. 23) | Hamming distance (`spinChainStatDir.py`) |

Three details of the authors' code that `--paper-conventions` does not copy: in `DisMatrix.m` the theta2
difference is wrapped without `abs()` (the theta1 one has it); in `EshellMetric.m` the wrap-around of dQ2 uses the
Q1 coordinates; in `kickedRotorStat.py` the sum over momentum images of the kick runs over |l| <= int(3K/pi), so
for K < pi/3 (about 1.047) only l = 0 is kept.

## 3. How well the published figures are reproduced

From the round-3 cluster run (job `main`; table 8 of results/TABLES.md, regenerated from the archive). The
published values were extracted from the vector paths of the PDF (Figs. 4 and 9, precision about 1e-3) and
digitized from the embedded image (Fig. 6, about 0.03e-3); they are in `paper_reproduction/paper_figure_data.json`.

| Figure | With the authors' conventions | With the text's conventions |
|---|---|---|
| 4 (all four panels; classical, physical and expectation distances) | RMS 0.0003-0.0006: reproduced to plotting precision | classical curves agree (0.0003); physical and expectation differ (RMS 0.2-1.2), because the packets and the step order differ |
| 6, L = 9 (quantum curves, both regimes) | RMS 0.035e-3 (regular), 0.047e-3 (chaotic): within the digitization accuracy | the same (the conventions change only the classical curve and n2) |
| 7 | captured fraction 72.0 % +/- 3.6 % (paper: 70 % +/- 7 %); Upsilon 0.038-0.321 (paper's colour bar 0-0.3) | captured fraction 82.8 % +/- 1.5 %; Upsilon 0.042-0.247 |
| 8 | <r> = 0.393 (eps = 0.01) and 0.513 (eps = 0.5): near Poisson (0.386) and GOE (about 0.53), as the paper's histograms show | the same (the metric does not enter Fig. 8) |
| 9 | RMS 0.0010 (eps = 0.01) and 0.0001 (eps = 0.5): reproduced | RMS 1.15 and 0.70: Eq. (23) gives larger distances than the Hamming metric used for the figure |
| 5 | not reproduced: values 0.031-0.212 (K = 0.9) and 0.013-0.187 (K = 1.5) at m = 30, against the published ranges [1.07, 82.3] and [0.03, 1.41] | values 0.68-2.22 and 0.40-2.21 at m = 30 |

Fig. 5 is the open point. The published K = 0.9 range [1.07, 82.3] cannot be the authors' indicator, which is
at most 2 (its cost between two probability distributions is at most 2). The run also records the effective
dimension 1 / sum p_n^2 of each packet in the Floquet basis (3.2-167 at K = 0.9, m = 30), which is closer in
scale but is not what the text describes, and the paper does not state m for this figure. This repository does
not claim to reproduce Fig. 5; it computes Eq. (13) as written (the default) and the authors' indicator.

The released code was run again on every paper figure except the two authors'-indicator Fig. 5 runs (21 Nov 2026,
on a workstation): all values agree with the archived round-3 cluster run to 3.5e-12 relative
(`results/regression_2026-11-21.txt`).

## 4. Two remarks on the text

* The Fig. 9 caption speaks of "the 10 initially localized states"; with 15 spins and 5 up spins there are
  N - k + 1 = 11 block states, and the published plot shows 11 points.
* After Fig. 6 the text expects the distance to match the classical one "even when the size of the Planck cell is
  significantly smaller than the classical distance", while the case it describes has cells of order 1e-1 and a
  separation of order 1e-3, that is cells much larger than the separation. In that case this project finds that
  the exact distance depends on where the two states sit inside the cells. For the regular pair of Fig. 6 the
  ratio of the quantum to the classical distance at t = 0 is 1.33, 1.21, 1.35 and 1.10 at L = 6, 7, 8 and 9 (the
  published curves, which this code reproduces; round-3 job main), and 0.96 to 1.77 for L = 16 to 50, with no
  trend towards 1 (results/TABLES.md, table 6). A pure n1 shift of the same size (both states at theta2 = 0)
  gives 1.00-1.02 from L = 20 (round-3 job main, `bh_initial_regular_theta2zero`). The excess comes from the
  pair's small theta2 difference, 1.5-4.8 % of a phase cell at L = 16-50, which reshapes the phase distribution
  inside the cells instead of translating it (a whole-cell phase shift translates it exactly;
  tests/test_transport.py). So the curves agree with the classical one in shape (the peaks the paper points out),
  while their size at sub-cell separations is set by the cell placement and does not converge steadily with L.

## 5. What this project adds, and what it does not claim

Adds:

* every distance with a certified interval that includes rounding, from an exact solver whose memory grows only
  linearly with the number of cells (the paper's sizes allowed dense exact solvers; the larger systems here do
  not);
* infinite-time averages computed exactly from symmetry-resolved eigenpairs, with a definition of degenerate
  levels that does not depend on a tolerance (Section 5 of docs/METHODS.md), and rigorous bounds for the
  eigenvector errors;
* systems far larger than the paper's (docs/RESULTS.md): up to 655 times its dimension for distances in time
  and 45 times for the Bose-Hubbard chaos map;
* an ensemble estimate of the growth rate with error bars, compared with the classical rate of the same pairs.

Does not claim:

* the quantum Lyapunov exponent itself: the windows before saturation are 1-5 kicks at the sizes reached, so the
  measured rates are finite-time rates (docs/RESULTS.md);
* a reproduction of Fig. 5 (above).

Related recent work applying Wasserstein distances to quantum chaos: K. Hashimoto, N. Tanahashi and K. Yoshida,
"Wasserstein Space of Quantum Chaos", arXiv:2605.20995 (entropy-regularized transport between Husimi
distributions of a coupled-oscillator system); K. Sah, F. Anza, A. M. Jurgens and J. P. Crutchfield, "State
Diagnostics of Complexity in Open Quantum Systems", arXiv:2608.09705 (Wasserstein distances for the quantum
kicked top).
