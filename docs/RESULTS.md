# Results

Every number on this page comes from the files the cluster jobs returned, kept unchanged in
`results/archive/`, or from the small workstation checks recorded next to them in `results/`. The complete
tables are generated from the archives by `python results/make_tables.py` (`results/TABLES.md`; `--check`
confirms that the file matches the archives). This page summarizes and interprets them. "Round 3" to "round 6"
are the four cluster runs archived here (PBS cluster, nodes with 2x Xeon 8352Y, 64 cores, 251 GB); each ran a
fixed version of the code, identified by its hashes (results/README.md).

## 1. Largest systems computed, against the paper

| Quantity (figure of the paper) | Paper | This work (largest certified run) | Factor | Certificates |
|---|---|---|---|---|
| Kicked rotor, distance in time (Fig. 4) | 900 | 589,824 (m = 768, kicks 0-10; round 6) | 655x | every W1 within an interval of relative width <= 7.4e-9; time evolution moves W1 by about 2.3e-14 or less |
| Kicked rotor, ensemble growth rate (Eq. 11) | no ensemble computed (single pairs at 900) | 262,144 (m = 512, 8 pairs x 11 kicks; round 6) | 291x | W1 intervals as above; bootstrap errors |
| Kicked rotor, infinite-time chaos map (Fig. 5) | not stated (900 at m = 30, where Fig. 5(d) is reproduced) | 147,456 (m = 384, 1,024 scan points; round 6) | 164x | W1 intervals <= 7.1e-11; eigenvector bound <= 0.31 % of a value (median 0.24 %) |
| Bose-Hubbard, distance in time (Fig. 6) | 3,321 | 1,875,016 (L = 44, 21 times; round 6) | 565x | W1 intervals <= 7.6e-9; time evolution (round trip and Chebyshev truncation) <= 1.1e-12 |
| Bose-Hubbard, infinite-time chaos map (Fig. 7) | 5,050 | 228,826 (L = 26, 264 points; round 6) | 45x | W1 intervals <= 2.1e-12; eigenvector bound <= 0.0099 % of a value (median 0.0026 %) |
| XXZ chain, chaos measure and level statistics (Figs. 8-9) | 3,003 | 77,520 (N = 20, k = 7; round 5) | 26x | W1 intervals <= 1.6e-12; eigenvector bound <= 0.039 % of the smallest value |

Also computed: the exact t = 0 distance of the Fig. 6 pair for L up to 50 (6.25 million cells, state dimension
3,126,250; round 3). It involves no dynamics and is not a figure of the paper, so it is not counted above.

All runs used one node at a time (at most 32 cores, 220 GB requested). The factors are Hilbert-space dimensions;
the work of an exact W1 grows faster than linearly with the number of cells.

## 2. What the numbers show

### 2.1 Kicked rotor: distance in time (Fig. 4 quantity)

At m = 768 the exact W1 between two packets one cell apart equals the classical distance of the same pair to
within 1 % for kicks 0 to 8 (ratios 0.991-1.013), then exceeds it (1.10 at kick 9, 1.30 at kick 10) as the
packets spread. Smaller m depart earlier (m = 128: from kick 6), as expected from an Ehrenfest time that grows
like ln(1/hbar) (results/TABLES.md, table 4).

At kick 0 the distance lies 0.013-0.25 % below the classical separation sqrt(2) 2 pi / m in the archived runs
(m = 128 to 768), although the two packets' cell distributions are exact one-cell translates of each other (to
4e-14 at m = 32-128, `results/kick0_check_2026-11-21.txt`). This is a property of the distance on the torus, not
a numerical error: in the plane, W1 between a distribution and its translate equals the length of the shift (the
linear function along the shift is 1-Lipschitz and gives the lower bound by Kantorovich-Rubinstein duality), but on
a torus no such periodic function exists, and mass spread around the torus can be rearranged for less than the
shift. Here 1.6-4.6 % of each distribution lies more than 3 cells from its peak (the far tails of the cells'
sharp momentum windows).

### 2.2 Kicked rotor: growth rates (Eq. 11)

In every ensemble run (m = 64 to 512, K = 1.5) the slope of the ensemble-mean ln[D(t)/D(0)] of the quantum
distance equals that of the classical distance of the same pairs within 0.016 per kick, at most 1.6 standard
errors (table 5). At m = 512 the paired difference is +0.0002 +/- 0.0053 per kick.

What this does not show: the Lyapunov exponent. Before saturation the fit windows are 1 to 5 kicks long. Over such
windows the rates are finite-time rates of the chosen orbits: 0.28-0.36 for one ensemble of 64 pairs and
0.53-0.67 for another of 8 pairs, while the long-time Lyapunov exponent of the same orbits is 0.29 +/- 0.01 and
0.32 +/- 0.01. The quantum and classical rates agree with each other, not with the exponent. Resolving the
exponent needs windows of many kicks, that is much smaller hbar_eff: the window grows only like ln(1/hbar).

### 2.3 Kicked rotor: infinite-time chaos map (Fig. 5 quantity, Eq. 13)

Upsilon = W1(P_inf, uniform) at K = 0.9 ranges from 0.72 (chaotic sea) to 2.39 (inside regular islands) at
m = 384. The map has converged in m at the scanned resolution: against m = 320 at the same 32 x 32 scan positions
the correlation is 0.99983 and the median change 0.0017 (table 7). This run records the Cauchy-Schwarz form of
the eigenvector bound (at most 0.31 % of a value). The population-weighted form, which the code also computes, is
5-38 times smaller at m = 16-48 (median, growing with m; `results/kr_bound_gain_2026-11-21.txt`); it was not run
at m = 384, so the bound quoted there is the conservative one.

### 2.4 Bose-Hubbard: distance in time (Fig. 6 quantity)

The ladder pair (chaotic regime, separation 0.001 in n1, t = 0 to 1) has quantum/classical ratios 1.0-1.4 for
L = 12 to 44 (table 4), with no trend towards 1. The separation is far below one cell (1 / L = 0.023 at L = 44),
and at such separations the distance depends on where the two states sit inside the cells: Section 2.6.

### 2.5 Bose-Hubbard: infinite-time chaos map (Fig. 7 quantity)

At L = 26, Upsilon ranges from 0.030 to 0.312 over the 264 section points, and the energy shell captures
78.6 % +/- 2.3 % of the states' weight. With L the smallest values decrease slowly (0.041 at L = 12, 0.030 at
L = 26) and the largest increase (0.267 to 0.312) (table 2). The eigenvector bound of round 6 is at most
0.0099 % of a value (population-weighted form; the Cauchy-Schwarz form recorded alongside has a median of 6.7 %).
Rounds 5 and 6 computed this map independently and agree to 6.8e-13.

### 2.6 Distances below one Planck cell (Bose-Hubbard t = 0)

For the regular pair of Fig. 6 (separation 0.001), the exact t = 0 distance divided by the classical one is
0.96 to 1.77 for L = 16 to 50, without a trend (table 6), and 1.10-1.35 at the paper's L = 6-9. The same shift in
n1 alone gives 1.00-1.02 from L = 20 (round 3, job main). The pair's theta2 difference is 1.5-4.8 % of a phase
cell at L = 16-50, and a shift by a fraction of a cell reshapes the phase distribution inside the cells instead of
translating it (a whole-cell phase shift translates it exactly; tests/test_transport.py). This is a
coarse-graining property of the definition: the distance of two states closer than a cell reflects the cell
placement. For this pair the theta2 difference spans one whole phase cell only at L of about 1,040.

### 2.7 XXZ chain (Figs. 8-9 quantities)

The mean spacing ratio <r> is 0.394-0.398 at eps = 0.01 and 0.530-0.534 at eps = 0.5 for N = 16 to 22 (Poisson
0.386, GOE about 0.53), as in the paper. The chaos measure of the localized states is lower at eps = 0.5
(1.05-2.08 at N = 20, k = 7) than at eps = 0.01 (2.68-4.04), as in Fig. 9. Values at different N are not directly
comparable: the Eq. (23) metric's largest distance k (N - k) grows with N, and no normalization is applied.

## 3. How the results are checked

* **Every W1 value** carries a certified interval (docs/METHODS.md, Section 3). The widest relative width of any
  run is 7.6e-9 (Bose-Hubbard, L = 44); most are 1e-12 to 1e-10. `hpc/check_ceiling.py` checks every interval
  of every run.
* **Two eigensolvers.** The Bose-Hubbard map computed with dense eigendecompositions and with spectrum slicing
  (two independent algorithms) agrees to 2.2e-11 at L = 16, 6.2e-12 at L = 20 and 1.2e-11 at L = 24, with the same
  tau and the same merged groups (table 7).
* **Repeated runs.** Rounds 3 and 4 give bit-identical values at bh-poincare L = 20 and kr-poincare m = 192;
  rounds 5 and 6 agree to 6.8e-13 at bh-poincare L = 26.
* **The released code against the round-3 cluster run** (21 Nov 2026, on a workstation with different NumPy and
  SciPy versions): every paper-figure run except the two `kr-poincare` runs with `--paper-conventions`, 18 output
  files, agree to 3.5e-12 relative or better (`results/regression_2026-11-21.txt`).
* **Tests.** 382 automated tests (plus 3 that run only on request: the GPU tests, and two dense checks at
  n > 32,766 that need a cluster node) check every engine against independent references
  (dense LP solvers, full-matrix formulas, complex Schur, expm), the certificates against deliberate
  perturbations (those of the optional Sinkhorn and dense W1 solvers also against random and invalid inputs),
  and the whole pipeline end to end.

## 4. What did not finish, and why

| Run | Outcome | Reason |
|---|---|---|
| bh-poincare dense L = 28 (307,720) | stopped at the 14 h cap, rounds 4 and 5 | the E sector (102,573) only fits with MRRR, which takes longer; needs a longer cap |
| bh-poincare sliced L = 26 | stopped at the 36 h cap after 63 of 153 intervals, round 6 | about 87 h on one node with 14 workers, which used 243 GiB (more than the 220 GB requested); the intervals can be split over several nodes (`--shard`, hpc/README.md) |
| spin-chain N = 23, k = 6 (100,947) | stopped at the 20 h (round 5) and 40 h (round 6) caps | the memory forces MRRR, and two eigendecompositions (eps = 0.01 and 0.5) are needed |
| kr-trajectory m = 768, kr-lyapunov m = 512, bh-trajectory L = 44, bh-initial L = 60 | stopped at the 6 h cap, round 3 | time; the first three finished in round 6 with longer caps |

Table 1 of results/TABLES.md lists every step that was run, with its status; it also shows steps of rounds 3-5
that stopped on limits of the code used in those rounds, which the released code does not have. No failure
produced a wrong number: each stopped its ladder.

## 5. Limitations

* **Single node.** Dense eigendecompositions need one node's memory: divide and conquer reaches n of about 88,000
  in 220 GB, MRRR somewhat more. Larger chaos maps need spectrum slicing, which can be split over several nodes,
  or a distributed eigensolver (ScaLAPACK, ELPA), which this code does not use.
* **Bounds are worst-case.** They hold rigorously but are loose; independent computations agree far more closely.
  The archived m = 384 kicked-rotor run records only the Cauchy-Schwarz form of the bound.
* **Not bounded:** rounding in the time evolution (measured by round trips, about 1e-14 to 1e-12 in W1), rounding
  in forming the cell distributions (expected about 1e-14 relative), and the mean-field trajectories (estimated
  from two tolerances). docs/METHODS.md, Section 10, lists what is and is not covered.
* **The Lyapunov exponent itself is not resolved** (Section 2.2).
* **Fig. 5(b) of the paper has no unique corrected value.** Its published range is an artefact of the published
  scripts, and the corrected value depends on which near-degenerate levels the long-time average merges; Fig. 5(d)
  is reproduced (`paper_reproduction/fig5_check/`; docs/PAPER_COMPARISON.md, Section 3).
* **Archived files** record absolute paths of the cluster (in the provenance of every JSON output) and node clocks
  that were wrong on some nodes (dates in 2021 and 2023 in some file names and timestamps); elapsed times are
  measured correctly.
