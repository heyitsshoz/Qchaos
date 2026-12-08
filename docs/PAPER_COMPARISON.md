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
| 5 | kicked rotor, chaos measure map | not stated. The figure was made with the authors' `kickedRotorStatXP.py` (Section 3), which takes m on the command line and scans an m x m grid of packets; their README quotes its corrected values at m = 30, our reading of the plotted grid gives about 32 points per 2 pi, and panel (d) is reproduced at m = 30 | not stated; 900 at m = 30 (used for the factors in this repository) |
| 6 | Bose-Hubbard, distance in time | L = 6 to 9 (text: "increased from 6 to 9") | up to 3,321 (N = 80 bosons) |
| 7 | Bose-Hubbard, chaos measure map | L = 10, N = 99 (text) | 5,050 |
| 8, 9 | XXZ chain | 15 spins, 5 up, defect on site 2, open chain, J1 = 1, J2 = 0.5 (caption of Fig. 8) | 3,003 |

The paper computed W1 with the PyEMD package (its Refs. 41-42) and notes that its code could not handle larger
systems.

## 2. The paper's text versus the authors' code

Several published figures were made with choices that differ from the text. By default this repository
follows the text; `--paper-conventions` switches to the choices of the authors' code, which is what reproduces
the published curves. Fig. 5 is the exception: the script behind it is reproduced separately, in
`paper_reproduction/fig5_check/` (Section 3).

| Figure | Paper text (default here) | Authors' code (`--paper-conventions`) |
|---|---|---|
| 4 | packet width sqrt(hbar_eff / 2) (Eq. 18); quantum step kick then free evolution, the same order as the classical map; "expectation" distance from the operators <q>, <p> | packet width 2 pi / m (`gaus()` in `kickedRotorDyna.py`); quantum step free evolution then kick (the Floquet matrix `blc()`), while the classical map kicks first; "expectation" distance between the centroids of the two cell distributions (`Edis`) |
| 5 | Upsilon = W1(P_inf, uniform) in the Planck-cell basis (Eq. 13) | the figure (`kickedRotorStatXP.py`, reproduced by `paper_reproduction/fig5_check/`): W1 between the long-time momentum populations of the packet (`qkr.longTimeAvg`), placed on the m x m grid by n -> (n // m, n % m) 2 pi / m, and the uniform distribution, with the per-component torus distance (`xpGrid`, `disMat`), on an m x m grid of packets. `--paper-conventions` computes instead the eigenbasis indicator of their `kickedRotorStat.py`: W1 between the packet's occupation of the Floquet eigenstates and the uniform occupation, with cost sum over cells of (P_i - P_j)^2 between eigenstates (`chaoIndic` there, `geoDist` in `qkr.py`), on a 3m x 3m grid of packets |
| 6 | classical distance from the relative phases arg a_i - arg a_3 (as the text defines theta_i); n2 = 0.2475 | absolute phases arg a_1, arg a_2 (`plotLEcurves.m`); n2 = 0.24747 |
| 7 | a grid of `--bh-grid` points; energy shell mu +/- 3 sigma of the envelope of the section states; normalized cell energies; levels of different symmetry sectors never merged | grid steps 1/(3L) in n1 and 2 pi/(3L) in theta1 (`CI.m`); shell bounds (64.3, 93.3) at L = 10 (`QPSenvelope.m`); unnormalized cell energies (`E_Shell.m`); all levels closer than 1e-6 merged (`Eig_PQ.m`) |
| 9 | L1 distance between sorted up-spin positions (Eq. 23) | Hamming distance (`spinChainStatDir.py`) |

Three details of the authors' code that `--paper-conventions` does not copy: in `DisMatrix.m` the theta2
difference is wrapped without `abs()` (the theta1 one has it); in `EshellMetric.m` the wrap-around of dQ2 uses the
Q1 coordinates; in the kicked-rotor scripts as used for the paper the sum over momentum images of the kick runs
over |l| <= int(3K/pi), so for K < pi/3 (about 1.047) only l = 0 is kept (the authors have since changed the bound
to max(1, int(3K/pi))).

## 3. How well the published figures are reproduced

From the round-3 cluster run (job `main`; table 8 of results/TABLES.md, regenerated from the archive). The
published values were extracted from the vector paths of the PDF (Figs. 4 and 9, precision about 1e-3) and
digitized from the embedded image (Fig. 6, about 0.03e-3); they are in `paper_reproduction/paper_figure_data.json`.
Fig. 5 with the conventions of the script behind it comes from `paper_reproduction/fig5_check/` (workstation runs of
7-8 Dec 2026).

| Figure | With the authors' conventions | With the text's conventions |
|---|---|---|
| 4 (all four panels; classical, physical and expectation distances) | RMS 0.0003-0.0006: reproduced to plotting precision | classical curves agree (0.0003); physical and expectation differ (RMS 0.2-1.2), because the packets and the step order differ |
| 6, L = 9 (quantum curves, both regimes) | RMS 0.035e-3 (regular), 0.047e-3 (chaotic): within the digitization accuracy | the same (the conventions change only the classical curve and n2) |
| 7 | captured fraction 72.0 % +/- 3.6 % (paper: 70 % +/- 7 %); Upsilon 0.038-0.321 (paper's colour bar 0-0.3) | captured fraction 82.8 % +/- 1.5 %; Upsilon 0.042-0.247 |
| 8 | <r> = 0.393 (eps = 0.01) and 0.513 (eps = 0.5): near Poisson (0.386) and GOE (about 0.53), as the paper's histograms show | the same (the metric does not enter Fig. 8) |
| 9 | RMS 0.0010 (eps = 0.01) and 0.0001 (eps = 0.5): reproduced | RMS 1.15 and 0.70: Eq. (23) gives larger distances than the Hamming metric used for the figure |
| 5 | (d), K = 1.5: [0.0334, 1.4102], median 0.3875, against the published [0.03, 1.41]: reproduced (`paper_reproduction/fig5_check/`). (b), K = 0.9: the published [1.07, 82.3] is an artefact of the published scripts; the corrected value depends on the averaging convention (below) | values 0.68-2.22 (K = 0.9) and 0.40-2.21 (K = 1.5) at m = 30 (Eq. 13 in the Planck-cell basis) |

The released code was run again on every paper figure except the two `kr-poincare` runs with `--paper-conventions`
(21 Nov 2026, on a workstation): all values agree with the archived round-3 cluster run to 3.5e-12 relative
(`results/regression_2026-11-21.txt`).

### Fig. 5

The figure was made with the authors' `kickedRotorStatXP.py`: the long-time average of each packet in the momentum
basis (`qkr.longTimeAvg`), its N = m^2 populations placed on the m x m grid (n -> (n // m, n % m) 2 pi / m), and W1
to the uniform distribution with the per-component torus distance. `paper_reproduction/fig5_check/` re-implements
this from their code (read, not run) at m = 30, with every W1 certified (relative interval width at most 3.4e-13):

* **(d), K = 1.5:** [0.0334, 1.4102], median 0.3875, against the published [0.03, 1.41]. No two Floquet levels are
  closer than 1e-6 (inside each parity sector, 4.0e-5), so the formula of their `qkr.longTimeAvg`, the projector
  average and the strict infinite-time average below give the same values.
* **(b), K = 0.9:** the published range [1.07, 82.3] is an artefact of the published scripts: W1 between two
  probability distributions on this grid is at most the largest distance, pi sqrt(2) = 4.44. The scripts kept only
  l = 0 in the kick's sum over momentum images for K < pi/3, so the Floquet operator was not unitary (largest entry
  of |U^H U - 1|: 0.50) and the long-time distributions were not normalised (`k09_diagnostics.py`). The authors
  trace the published range to this and to the extra-mass penalty of pyemd, the transport package they used, and
  have corrected their code (README of their repository, "Known issue in the colour range of Fig. 5(b)").

With the corrected operator, 186 pairs of Floquet levels at K = 0.9 lie closer than 1e-6 in |lam_i conj(lam_j) - 1|.
Every one is a pair of opposite parity under n -> -n, 114 are split by less than 1e-13, and inside each parity
sector no two levels are closer than 4.8e-5. Upsilon then depends on which levels the long-time average treats as
degenerate (`results/summary_m30.json` and `results/threshold_sweep_m30_K0.9.json` of `fig5_check/`):

| long-time average at K = 0.9 | range | median |
|---|---|---|
| strict infinite-time average: parity sectors solved separately, no levels merged | [0.3706, 1.4734] | 0.7071 |
| pairs closer than 1e-9 merged (the authors' corrected range, [0.43, 1.47]) | [0.4331, 1.4734] | 1.0581 |
| pairs closer than 1e-6 merged (the default of their `qkr.py`) | [0.5249, 1.4734] | 1.1544 |
| pairs closer than 1e-5 merged | [0.5609, 1.4734] | 1.1627 |

Merging the levels closer than tol amounts roughly to averaging over 1/tol kicks. The strict average is the
T -> infinity limit that Eq. (13) takes; for the 114 pairs split below 1e-13 it applies only after more than 1e13
kicks. Thresholds of 1e-6 to 1e-5 correspond to 1e5-1e6 kicks: long compared with the dephasing inside each sector
(about 2 x 10^4 kicks) and shorter than the tunnelling of the pairs merged at 1e-6 (roughly 1/splitting: at least
1.2e6 kicks, and more than 1e10 for 149 of the 186). 1e-9, about 1e9 kicks, lies in between and merges 155 of the
186 pairs. The upper end, 1.4734, is the same in every case; the lower end and the median are not, so a value for
Fig. 5(b) has to be quoted with its convention. For even N, as here, this repository's long-time averages solve
the two parity sectors separately and never merge their levels (docs/METHODS.md, Section 5).

Over the Planck cells, the basis the text chooses for the kicked rotor (Sec. V A; the authors' transform `phi2Ph`),
instead of the momentum states, with the same packets and the strict average, the values are [0.6470, 2.1260],
median 0.9200, at K = 0.9 and [0.3762, 2.0948], median 0.5627, at K = 1.5. The `kr-poincare` runs with
`--paper-conventions` compute a different quantity, the eigenbasis indicator of their `kickedRotorStat.py`
(0.0311-0.2118 at K = 0.9 and 0.0128-0.1875 at K = 1.5, m = 30; results/TABLES.md).

All values in this section use the authors' packets, `gaus()`, which are not periodised in q: the packets centred
within about two cells of q = 0 are cut at the edge of [0, 2 pi), and the one at q = 0 is half a Gaussian. The
lower end of (d), 0.0334, is this half packet at (q, p) = (0, 0). With every packet periodised in q (the Gaussian
summed over its periodic images) it is 0.0388, median 0.3869, so the published 0.03 matches the cut packet. At
K = 0.9 the four rows of the table become [0.3706, 1.4743], median 0.7115; [0.4331, 1.4743], 1.0684;
[0.5277, 1.4743], 1.1537; and [0.5828, 1.4743], 1.1609. The Planck-cell ranges do not change (the K = 1.5 median
becomes 0.5590). In these maps a single packet's value changes by at most 0.29 at q = 0, 0.09 one cell away, 0.02
two cells away, 3e-3 three cells away and less than 3e-4 further away.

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
* a unique corrected value for Fig. 5(b): it depends on the averaging convention (Section 3).

Related recent work applying Wasserstein distances to quantum chaos: K. Hashimoto, N. Tanahashi and K. Yoshida,
"Wasserstein Space of Quantum Chaos", arXiv:2605.20995 (entropy-regularized transport between Husimi
distributions of a coupled-oscillator system); K. Sah, F. Anza, A. M. Jurgens and J. P. Crutchfield, "State
Diagnostics of Complexity in Open Quantum Systems", arXiv:2608.09705 (Wasserstein distances for the quantum
kicked top).
