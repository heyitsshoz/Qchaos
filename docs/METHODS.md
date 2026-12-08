# Methods: what is computed, how, and why

This document describes every quantity the code computes, the algorithm used for it, the guarantee that comes
with the number, and the reason for choosing that algorithm. References in square brackets are listed at the end.
Where a step is this project's own construction, not a published method, it says so, and names the file and the
tests that support it.

Contents

1. [The physical distance](#1-the-physical-distance)
2. [The three models](#2-the-three-models)
3. [Exact W1 with a certificate](#3-exact-w1-with-a-certificate)
4. [Time evolution](#4-time-evolution)
5. [Infinite-time averages](#5-infinite-time-averages)
6. [Error bounds from the eigenvectors](#6-error-bounds-from-the-eigenvectors)
7. [The chaos measures](#7-the-chaos-measures)
8. [Growth rates (kr-lyapunov)](#8-growth-rates-kr-lyapunov)
9. [Level statistics](#9-level-statistics)
10. [What carries a rigorous bound and what does not](#10-what-carries-a-rigorous-bound-and-what-does-not)
11. [Software](#11-software)
12. [References](#12-references)

---

## 1. The physical distance

Wang, Wang and Wu [1] define the distance between two quantum states as the Wasserstein-1 (earth mover's)
distance between their probability distributions over a basis that carries a metric:

    D(psi_1, psi_2) = W1(P_1, P_2),   P_k(c) = |<c|psi_k>|^2,
    W1(P, Q) = min over couplings gamma >= 0 with marginals P and Q of  sum_{c,c'} d(c, c') gamma(c, c').

The basis states |c> are "Planck cells" of phase space for the kicked rotor and the Bose-Hubbard model (each
cell is one orthonormal state localized in a phase-space region of area 2 pi hbar), and S^z configurations for
the spin chain. d is the distance between cell centres (Section 2). As hbar -> 0 the cells shrink and D tends to
the classical phase-space distance of the corresponding points, which is what lets [1] define quantum versions of
the Lyapunov exponent (Eq. 11 of [1]) and of a chaos measure on a Poincaré section (Eq. 13 of [1]).

W1 is a linear program. This code solves it exactly (Section 3) instead of approximating it, because the
quantities of interest are small differences between distances (growth rates, ratios to classical distances,
convergence in hbar), which an approximate solver would decide by its bias. For example, entropic (Sinkhorn)
transport [4], which this code keeps as an option (`--solver sinkhorn`), gives values up to 5.9 % away from the
exact W1 for a kicked-rotor pair at m = 96 at its default regularization (archived round-3 run, job main,
`sinkhorn_check_m96`).

## 2. The three models

### 2.1 Kicked rotor on the torus (Figs. 4-5 of [1]; modes kr-trajectory, kr-lyapunov, kr-poincare)

Classical map (Chirikov's standard map [24] on the torus [0, 2 pi)^2, kick first):

    p' = p + K sin q (mod 2 pi),   q' = q + p' (mod 2 pi).

Quantum map [25]. The position grid has N = m^2 points, q_j = 2 pi j / N, and hbar_eff = 2 pi / N. One period is
the kick exp(-i (K / hbar_eff) cos q) followed by free evolution exp(-i p^2 / (2 hbar_eff)), which is
exp(-i pi j^2 / N) on the momentum grid p_j = hbar_eff j. The kick is applied on the position grid, the free
evolution on the momentum grid, with an FFT in between: one period costs O(N log N) and has no time-step error
(the Floquet map is exact). The phases are reduced exactly (j^2 mod 2N in integers; the kick argument, up to
K N / 2 pi radians, in extended precision), because in plain float64 the phase error grows like u K N (measured:
3.8e-11 rad at N = 160,000, K = 1.5).

Planck cells. The momentum basis is cut into m blocks of m consecutive momenta; inside each block an inverse
FFT of length m gives m states localized in position. Cell (X, P) is state X of block P: an orthonormal basis of
m x m cells, each of area 2 pi hbar_eff = (2 pi / m)^2 (the construction of [1]). The cell distribution of a
state costs two FFTs (`_kr_wannier_proj`).

Metric. Euclidean distance between cell centres on the torus with spacing 2 pi / m in both directions (minimum
image on both periodic axes).

Initial states. Gaussian packets, Eq. (18) of [1]: |psi|^2 width sqrt(hbar_eff / 2) in q and p (default), or
the width 2 pi / m of the authors' code (`--paper-conventions`, Section 2.4).

### 2.2 Three-site Bose-Hubbard ring (Figs. 6-7 of [1]; modes bh-trajectory, bh-initial, bh-poincare)

Eq. (19) of [1]:

    H = (c / 2N) sum_i n_i (n_i - 1) - (c0 / 2) sum_{i != j} a_i^dagger a_j,   c0 = 1, c / c0 = 2 (default),

with N = L^2 - 1 bosons, so that the Fock space, of dimension (N + 1)(N + 2) / 2, tiles into L^4 Planck cells.
The mean-field (classical) limit is i da_i/dt = -(1/2) sum_{j != i} a_j + c |a_i|^2 a_i with sum |a_i|^2 = 1,
in coordinates n_i = |a_i|^2 and relative phases theta_i = arg a_i - arg a_3.

Planck cells (Appendix A of [1]): for each mode the occupation numbers are cut into L blocks of L consecutive
values; a DFT of length L inside a block gives L phase states. A cell is (l1, v1; l2, v2): number blocks l1, l2
and phase indices v1, v2 of modes 1 and 2 (mode 3 is fixed by n3 = N - n1 - n2). The distribution of a state
costs one 2D FFT per block pair (`project_4d_phase_space`).

Metric (Eq. 21 of [1]): Euclidean distance between cell centres in (n1, theta1 / 2 pi, n2, theta2 / 2 pi), with
spacing 1 / L on all four axes and the two phase axes periodic.

Initial states: SU(3) coherent states, with amplitude sqrt(N! / (n1! n2! n3!) x1^n1 x2^n2 x3^n3)
exp(i (n1 theta1 + n2 theta2)) on the Fock state of occupations n_i, for the mean-field fractions x_i and phases
theta_i (`make_coherent_state`, computed in logs through gammaln, so no overflow at large N).

### 2.3 XXZ chain with one defect (Figs. 8-9 of [1]; mode spin-chain)

    H = J1 sum_i (S^x_i S^x_{i+1} + S^y_i S^y_{i+1}) + J2 sum_i S^z_i S^z_{i+1} + eps S^z_d,

open chain of N spins, J1 = 1, J2 = 0.5, defect on the second site (d = 1 counted from 0), in the sector of k up
spins (dimension C(N, k)). [1] takes this model from Gubin and Santos [28]; with the defect eps = 0.01 the level
statistics are close to Poisson and with eps = 0.5 close to Wigner-Dyson (Fig. 8 of [1]). The basis is the S^z
configurations. Metric, Eq. (23) of [1]: the L1 distance between the sorted positions of the up spins
(`--paper-conventions`: the Hamming distance, which the authors' code used).

### 2.4 Paper text versus the authors' code

The authors' code is public [30]. Comparing it with the text and the published figures shows that several
figures were made with choices that differ from the text. The default follows the text; `--paper-conventions`
follows the authors' code, which is what reproduces the published curves (docs/PAPER_COMPARISON.md has the full
list and the agreement scores). The script behind Fig. 5 is re-implemented separately, in
`paper_reproduction/fig5_check/`.

## 3. Exact W1 with a certificate

Code: `qpd/transport.py` (grids), `qpd/netsimplex.py` (min-cost flow). Every W1 value is stored with an interval
`lower <= W1 <= upper` that is guaranteed for the float64 input distributions, including rounding.

1. **Common mass.** For a metric cost, W1(P, Q) = sup over 1-Lipschitz f of sum f (P - Q) (Kantorovich-
   Rubinstein duality [2]). It depends only on P - Q, so W1(P, Q) = W1((P - Q)+, (P - Q)-): only cells with a
   positive difference are sources or sinks. No cell is dropped.
2. **Exact LP solver.** The transport problem is solved by the primal network simplex method [5] with strongly
   feasible spanning trees, which cannot cycle [6]; no artificial arcs or big-M costs are needed, which keeps the
   potentials well scaled in float64. Why the network simplex: it returns an exact vertex optimum and its dual
   potentials, which give the certificate below; interior-point and entropic methods give neither exactly.
3. **Column generation.** Solving on all source-sink pairs would need (sources x sinks) arcs: about 6.7e7 for a
   kicked-rotor pair at m = 128 (archived round-3 run), far more at m = 768. The LP is instead solved on a sparse
   candidate set (a feasible north-west-corner staircase, each cell's nearest partners, and the optimal plan of
   the problem coarsened by 2 in every direction, lifted back), then checked against all pairs. Solving a dense
   problem through a sequence of sparse ones with a global optimality check is the idea of [8]; the certificate is
   what makes the result independent of the candidates.
4. **Certificate.** The restricted optimum is a feasible plan of the full problem, so its cost is an upper bound.
   Its dual potentials (phi, psi) are feasible on the candidate arcs only; the c-transform
   psi^c_j = min over all sources i of (c_ij - phi_i) makes them feasible for the full dual, so
   sum P phi + sum Q psi^c is a lower bound (weak LP duality). If no pair violates c_ij >= phi_i + psi_j, lower =
   upper (strong duality) and the plan is optimal. Otherwise the most violated arcs are added and the LP is
   re-solved from the current basis; arcs are only added, so this terminates. The all-pairs check is pruned by
   bounds over pairs of coordinate boxes, which skip only box pairs that provably contain no violation.
5. **Rounding.** The lower bound subtracts a bound on the rounding error of every c-transform value; the upper
   bound adds the cost of repairing the plan's marginal residuals (the rounding procedure of Lemma 7 of [7] moves
   at most 2 (|r_a|_1 + |r_b|_1) of mass, so the cost changes by at most 2 max(c) (|r_a|_1 + |r_b|_1)); sums are
   correctly rounded (`math.fsum`). The input distributions are rounded as well: normalizing P and Q and forming
   P - Q move the difference by at most 3u (|P|_1 + |Q|_1) in l1, with u = 2^-53. The upper bound covers this at
   max(c) per unit of mass (that rounding procedure first only removes mass, then adds a coupling of the remaining
   deficits, whose total mass is at most the marginal error). The lower bound covers it through
   Kantorovich-Rubinstein duality: shifted to (phi - k, psi^c + k), the dual pair defines the 1-Lipschitz function
   x -> min_j (c(x, y_j) - psi^c_j - k), a feasible potential whose values lie in an interval of width
   max(c) + (max psi^c - min psi^c); k centres that interval, so each unit of input error costs at most its
   half-width, which is at most about max(c) for any potentials, converged or not (psi^c is 1-Lipschitz).
   The certified interval is typically 1e-12 to 1e-9 of the value wide
   (results/TABLES.md). The reported value itself is the cost of the final plan; it can lie outside the interval
   by up to the interval's width, because the plan's marginals hold only to rounding (observed: 1.7e-12 below the
   lower bound at m = 384). The interval is the result to quote.
6. **Spin chains** (`graph_w1`). For the shortest-path metric of a graph, W1 equals a min-cost flow on the graph
   edges (the Beckmann form [3]), which needs only (edges) variables instead of (states)^2. The graphs used have
   exactly the required shortest paths: an up spin hopping to an empty neighbour (Eq. 23), and a two-layer graph
   for the Hamming distance (`spin_hop_edges`, `spin_hamming_edges`, with proofs in their docstrings and tests
   against dense solvers). The certificate is a pair of node potentials that is 1-Lipschitz on every edge.

Checks (tests/): exact agreement with networkx on integer data, with POT's network simplex [9, 10] and with
HiGHS on float data; certificate validity before convergence; pruned scan equal to brute force; mutation tests
(a removed arc, a broken bound, an invalid certificate) are caught.

**The optional solvers.** `--solver sinkhorn` (entropic transport [4], matrix-free with FFTs) and
`--solver exact-dense` (POT's dense network simplex [10] on the cells whose difference exceeds `--support-tol`)
are certified by the same arguments (`plan_bounds` in `qpd/transport.py`), from the potentials and the plan the
solver returns, whatever their accuracy:

* lower bound: the c-transform g of the solver's source potentials over the sources, then the c-transform of g
  over the sinks, less a rounding margin, is dual feasible for the full problem; the pair is centred and the input
  rounding priced as in item 5;
* upper bound: the solver's plan is scaled down to the marginals and completed by the outer product of the
  remaining deficits (the rounding procedure of [7], Algorithm 2), a coupling of the full problem whose cost is
  computed explicitly. Rounding in these sums is bounded a priori ((n - 1) u of a sum of n non-negative terms),
  and the marginal error left after it is repaired at 2 max(c) per unit (Lemma 7 of [7]).

Every distance and plan entry is recomputed from the cell coordinates. So the FFTs of the Sinkhorn solver, an
early stop, or the dense solver's truncated support can widen the interval but cannot invalidate it, and for the
dense solver the interval includes the effect of the dropped tails. The value reported is the interval's
midpoint for Sinkhorn and the optimum of the truncated problem for the dense solver (whose `truncation_bound`
bounds the truncation's effect on that value). The certificate costs O(sources x sinks) per distance;
`--no-certify` (Sinkhorn only) skips it, and the value then has no guarantee. Checks (tests/test_transport.py):
the bounds hold for random potentials and plans, including invalid entries; with optimal inputs they close to
rounding level; the Sinkhorn interval contains the exact W1 and narrows as epsilon decreases; the dense interval
contains it with and without truncation; deliberately broken versions of the certificate fail these tests. As an
end-to-end reference that shares no code with this package, the intervals of all three solvers must also contain
the W1 that POT computes from a table of cell distances built separately in the test (a distance function wrong
by one part in a million fails it).

## 4. Time evolution

| System | Method | Guarantee |
|---|---|---|
| Kicked rotor | exact Floquet map by FFT | no truncation error. Rounding is measured by a round trip: the final states are run back to t = 0 with the inverse map (conjugate phases, reverse order) and compared with the initial states |
| Bose-Hubbard, XXZ | Chebyshev expansion of exp(-i H dt) [11] | rigorous truncation bound 1e-14 per step: Gershgorin's theorem [31] encloses the spectrum, and the Bessel tail is bounded with abs(J_k(x)) <= (x/2)^k / k! for real x [12]. Unitary evolution does not amplify earlier errors, so n steps cost at most n x 1e-14. Rounding measured by the round trip |
| Mean field | DOP853 [23] at rtol 1e-13 | error estimated by a second run at rtol 1e-11 (an estimate, not a bound) |

Effect on a distance: for unit vectors with abs(psi~ - psi) <= e, the cell distributions differ by at most 2e in
l1, so a W1 value moves by at most diameter x (e_1 + e_2). Trajectory outputs record this effect from the
round trip and, for Bose-Hubbard, from the truncation bound (`propagation` in the metadata). At the largest sizes
it is 2e-14 (kicked rotor, m = 768) and 1.1e-12 (Bose-Hubbard, L = 44), against distances of order 1e-2 and
1e-3.

## 5. Infinite-time averages

The chaos measures of Figs. 5, 7 and 9 of [1] use the infinite-time average of the state,

    rho_inf = lim_{T -> inf} (1/T) int_0^T rho(t) dt = sum_E P_E rho_0 P_E,

with P_E the projector on the eigenspace of energy (or quasienergy) E: every off-diagonal term carries
exp(-i (E - E') t), whose time average vanishes. The code computes this exactly from eigenpairs instead of
averaging a long trajectory (`--finite-time-average` keeps the finite-time version as an explicit opt-in).

**Which levels share an eigenspace.** This decides the result and is not a numerical detail. The kicked rotor at
K = 0.9 has even/odd pairs of Floquet levels split by tunnelling between mirror-image islands, at every scale: at
m = 30, 108 pairs closer than 1e-14 and pairs in every decade up to 1e-4 (archived round-3 run). Merging levels
closer than a tolerance turns rho_inf into an average over times shorter than 1/tolerance, before the tunnelling:
a different quantity. Merging every pair closer than 1e-9 changes Upsilon at m = 30 by up to 94 %, and by more
than 10 % for 322 of the 900 packets (`results/degeneracy_check.py`). The rule used everywhere:

- levels of different symmetry sectors are never merged (sectors do not repel, and an exact crossing happens
  only at isolated parameter values);
- the two partners of an exactly degenerate multiplet (the Bose-Hubbard E irrep) always form one eigenspace;
- inside one sector, levels closer than tau = max(1e-10 abs(H), numerical resolution) are merged, because they
  cannot be told apart (counted and reported as `merged_groups`).

**Symmetry sectors.** Kicked rotor (N even): parity j -> -j; the two parity blocks are formed directly from the
kick and the free propagator, without the N x N matrix. Bose-Hubbard: the S3 permutation symmetry of the ring,
irreps A1, A2 and E; the E block is made real by an antiunitary symmetry (reflection times complex conjugation),
so all three blocks are real symmetric. XXZ: only the conservation of the number of up spins is used (the
defect breaks the reflection symmetry), so the whole sector is one block.

**Dense eigensolvers.** LAPACK divide and conquer (`syevd`, [15, 16, 18]) while it fits: through SciPy while
LAPACK's 32-bit workspace size 1 + 6n + 2n^2 fits in an int32 (n <= 32,766), beyond that the same routine of
the 64-bit-integer LAPACK that NumPy's wheels bundle, called in place (peak 3n^2 doubles). MRRR (`syevr`, [17])
only where memory leaves no other choice: its eigenvectors are about 100 times less orthogonal, which coarsens
tau (the archived round-4 run at L = 26, made with MRRR, has tau 3.9e-5; the divide-and-conquer runs of rounds 5
and 6 have 9.9e-8). Every output records the route used.

**Kicked-rotor parity blocks (this project's construction, `qpd/spectral.kr_parity_eig`).** A parity block M of
the symmetrized Floquet operator is complex symmetric and unitary, so Re M and Im M are real symmetric and
commute, and one real orthogonal matrix diagonalizes M. A single real symmetric function of M (e.g. Re M + g Im M)
cannot be used reliably: it maps the unit circle 2-to-1 and mixes mirror-image eigenvalues. Instead: (1) an
eigendecomposition of Im(e^{-i phi} M), whose positive and negative eigenspaces are the invariant subspaces of
the two half circles; (2) in each half, an eigendecomposition of Re(e^{-i phi} M) restricted to it, which is
one-to-one on a half circle. Residuals ||M o - lambda o|| are evaluated with M applied by FFTs (independently of
the formed block). The worst residual of a split angle phi is about C u / d for the quasienergy nearest the cuts
(distance d), so it grows like n: 1.2 to 17.5 n u in the archived runs at m = 48 to 384 (n = 1,153 to 73,729).
An angle is accepted when its worst residual is at most 64 n u, else the next of three angles is tried, else the
best is recomputed and kept below 1e-8. The residuals enter the certificates (Section 6), so the angle decides
how tight they are, never whether they hold. Tested against complex Schur decompositions and for the parity of
every eigenvector.

**Spectrum slicing (beyond dense memory; `qpd/slicing.py`, `qpd/longtime.long_time_cells_sliced`).** The spectrum
of each sector is cut into intervals of about 1,500 levels. Each interval is solved by shift-invert Lanczos
(ARPACK [19, 20]) with a sparse LU of H - sigma (SuperLU [21]) and one step of iterative refinement per solve,
followed by a Rayleigh-Ritz step with H itself. Memory per interval is O(nnz(LU) + n k) instead of O(n^2), and
intervals are independent (parallel processes, or separate jobs on separate nodes: hpc/README.md, Section 3.2).
Completeness is certified, not assumed:

1. each interval's levels pair one-to-one with true eigenvalues within its Kahan radius (2-norm of the residual
   matrix plus the orthonormality defect term; Kahan's theorem [32]), which must stay below tau / 4;
2. intervals own disjoint ranges between cuts placed in the widest gaps, and the owned counts of every sector
   must add up to the sector's dimension;
3. neighbouring intervals must agree on the levels in their overlap within the sum of their radii.

Inertia counts (Sylvester's law of inertia, from an LDL^T factorization [22]) are used only to plan the
intervals. Dense and sliced give the same values: 2.2e-11 at L = 16, 6.2e-12 at L = 20, 1.2e-11 at L = 24
(results/TABLES.md, table 7).

**Streaming.** No D x D matrix is formed: eigenvectors are used a batch at a time, in sector coordinates, and only
the cell distributions are accumulated (`qpd/longtime.py`). Checked against the full-matrix formulas to 1e-14.

## 6. Error bounds from the eigenvectors

Computed eigenvectors are not exact. Every infinite-time value carries a rigorous bound on how much the
eigenvector errors can have changed it (`eigvec_w1_error_bound`). The ingredients are standard theorems; their
combination into the bounds below is this project's derivation, written out in the docstring of
`qpd/longtime.py` and tested by perturbation tests (tests/test_longtime.py, tests/test_eigvec_bounds.py).

1. **Pairing of eigenvalues.** For a normal matrix and a complete orthonormal set of approximate eigenvectors,
   Hoffman-Wielandt [13] pairs true and computed eigenvalues one-to-one with sum |lambda - lambda~|^2 <=
   ||A X - X Lambda~||_F^2 (complex distances, so it covers the unitary Floquet operator too). Computed vectors
   are orthonormal only up to a measured defect eta = ||X^H X - I||; orthonormalizing them adds at most
   eta (||A|| + max |lambda~|) to the residual (`pairing_radius`). Computed values more than twice that radius
   apart belong to distinct eigenvalues, which is where tau's "numerical resolution" comes from.
2. **Eigenspaces.** Davis-Kahan [14]: an orthonormal basis of a computed group with residual R spans a space
   within sin Theta <= ||R|| / delta of the true eigenspace, if every other true eigenvalue of the sector lies at
   least delta from the group's values; delta >= (gap to the other computed values) - (pairing radius). For
   quasienergies the distances are chords |e^{ia} - e^{ib}|. The residuals are first inflated to those of an
   orthonormal basis of the computed span: (1 - eta)^(-1/2) times the computed residuals plus 0.51 eta times the
   spread of the group's values (`orthonormal_basis_residuals`).
3. **From eigenspaces to a distribution.** For a state psi with computed populations a_g = ||X_g^H psi|| in the
   level groups g, and b_g the sin Theta bound of group g, the l1 error of its infinite-time cell distribution is
   at most
   - (a) 2 (1 + eta) gamma sum_g b_g a_g + S + eta (2 + eta) gamma^2 sum_g a_g^2 (population-weighted), or
   - (b) 2 (1 + 1.5 eta) sqrt(S) + 2.1 eta (Cauchy-Schwarz over the groups),

   with gamma = (1 - eta)^(-1/2) and S the largest over the sectors of sum_g b_g^2. Form (b) needs each sector's
   vectors to be one orthonormal basis up to eta (one dense eigendecomposition); dense runs keep the smaller of
   the two for each state, sliced runs use (a). Form (a) weights each eigenspace by the state's own population
   in it; a localized state populates few eigenspaces, so (a) is much smaller than (b): at Bose-Hubbard L = 26
   (round 6) by 558 to 3,404 times, median 2,471. The Bose-Hubbard ergodic reference has an analogous
   bound that also follows the smoothing (docstring of `qpd/longtime.py`).
4. **From a distribution to W1.** |W1(P, R) - W1(P~, R)| <= W1(P, P~) <= (diameter / 2) ||P - P~||_1, and
   normalizing a distribution at most doubles its l1 error.

Provenance of the archived bounds: the archived kicked-rotor and XXZ runs record form (b) computed without the
eta terms, which would add at most a few times 1e-13 to their l1 bounds (eta is about 1e-13 there); for the
kicked rotor at m = 384 this bound is at most 0.31 % of a value. Form (a) is 5 to 38 times smaller at
m = 16 to 48 (median, growing with m; `results/kr_bound_gain_2026-11-21.txt`).

The bounds are worst-case and therefore loose. Where two independent computations of the same quantity exist,
they agree far more closely than the bounds allow (dense and sliced at L = 24: 1.2e-11, against 1.9e-3 allowed
by the bounds recorded with the two runs).

## 7. The chaos measures

| System | Quantity (default) | Reference distribution |
|---|---|---|
| Kicked rotor (Fig. 5) | Upsilon = W1(P_inf, uniform), Eq. (13) of [1], for packets started at the centre of every scanned cell | uniform over the m^2 cells (the classical microcanonical measure on the torus) |
| Bose-Hubbard (Fig. 7) | Upsilon = W1(P_inf, P_erg) on the cells of the energy shell, for coherent states on the Poincaré section n2 = 0.2475, E = 0.8 c0, dn2/dt > 0 | P_erg: the energy envelope of the section states smoothed over the eigen-index (140 levels), the construction of [1]; shell = cells with energy within mu +/- 3 sigma of that envelope |
| XXZ (Fig. 9) | W1(P_inf, uniform) for the N - k + 1 localized block states (k adjacent up spins) | uniform over the C(N, k) configurations |

Bose-Hubbard ergodic reference: smoothing the eigen-envelope over the eigen-index, as the authors' code does,
splits weight between the vectors of a degenerate eigenspace according to the eigensolver's arbitrary choice of
basis, and depends on the order in which rounding sorts near-degenerate levels of different sectors. The code
averages the envelope over each eigenspace and over each run of levels closer than tau, before and after
smoothing: for non-degenerate levels this is the authors' smoothing unchanged, and the result depends only on the
eigenspace projectors. `--paper-conventions` uses the authors' grids, their shell bounds (64.3, 93.3) at L = 10
(`QPSenvelope.m`), their merging of all levels closer than 1e-6 regardless of symmetry (`Eig_PQ.m`) and their
unnormalized cell energies (`E_Shell.m`).

The kicked-rotor indicator of the authors' code (`kickedRotorStat.py`), which differs from Eq. (13) (a W1 over
Floquet eigenstates with cost sum_cells (P_i - P_j)^2), is available with `--paper-conventions`; it does not
reproduce the published value range either (docs/PAPER_COMPARISON.md).

## 8. Growth rates (kr-lyapunov)

Eq. (11) of [1] defines the quantum Lyapunov exponent as a t -> infinity limit. At finite hbar the distance
saturates after the Ehrenfest time, which for chaotic dynamics grows only like ln(1/hbar) [1], so the limit
cannot be taken. The mode reports what can be measured:

1. starting points drawn uniformly on the torus and kept if their long-time classical Lyapunov exponent (tangent
   map, `--lam-kicks` kicks) exceeds `--lam-min`: pairs in the chaotic sea;
2. for each pair (separation one cell, 2 pi / m in q and p), exact Floquet dynamics and exact W1 at every kick;
3. the slope of the ensemble mean of ln[D(t)/D(0)] over a pre-saturation window (it ends before the mean quantum
   distance exceeds 0.2 times the mean torus distance), with a bootstrap standard error over pairs [29];
4. the same slope for the classical distance of the same pairs (same finite separation), the paired difference
   quantum minus classical, the tangent-map rate on the same orbits and window, and each orbit's long-time
   Lyapunov exponent.

A single pair's growth rate is not a Lyapunov exponent (finite-time rates scatter widely), so only ensemble
slopes are reported. The windows reached (1-5 kicks) give finite-time rates, not the exponent; see
docs/RESULTS.md.

## 9. Level statistics

Fig. 8: the authors' spacing histogram (their `eSpacingGet`: middle 90 % of the spectrum, each spacing divided by
the mean of a local group of 4, bins of 0.1), ported exactly, and the mean ratio of consecutive spacings <r>,
which needs no unfolding [26]: 2 ln 2 - 1 = 0.386 for Poisson statistics, about 0.53 for the GOE [27].

## 10. What carries a rigorous bound and what does not

| Quantity | Status |
|---|---|
| Every W1 value (exact, exact-dense and Sinkhorn grid solvers, graph solver) | certified interval, rigorous for the float64 input distributions, rounding included (`--no-certify` removes it from Sinkhorn values) |
| Authors' eigenbasis indicator (`kr-poincare --paper-conventions`, from their `kickedRotorStat.py`; their cost matrix, not a metric) | optimum of the LP by POT's network simplex, with its optimality flag; no interval |
| Infinite-time distributions | rigorous bound on the effect of eigenvector errors (Section 6), from measured residuals and orthonormality defects |
| Chebyshev truncation (Bose-Hubbard, XXZ) | rigorous |
| Kicked-rotor Floquet dynamics | exact map; rounding measured (round trip), not bounded |
| Rounding in the Chebyshev recurrence | measured (round trip), not bounded |
| Rounding in forming the cell distributions (FFTs, sums) | not bounded; expected about 1e-14 relative |
| Mean-field trajectories | estimated from two tolerances, not bounded |
| Growth rates | statistical: bootstrap standard errors over pairs |
| Planning of slicing intervals (inertia counts) | not certified, and not needed: completeness is certified by counting |

How the entries combine. A W1 interval certifies the transport step only: it holds for the float64
distributions the solver was given. The errors of those distributions are separate entries of the table and are
recorded separately, never folded into the W1 interval. For an infinite-time value the rigorous statement is
lower - `eigvec_w1_error_bound` <= (exact value) <= upper + `eigvec_w1_error_bound` (Section 6). For a
Bose-Hubbard distance in time, the bound on the Chebyshev truncation's effect (`dynamics_error_bound_L*` in every
row) widens the interval in the same way; the rounding of the time evolution is measured by the round trip, not
bounded, and is reported next to the interval (`propagation` in the metadata) rather than added to it. Bootstrap errors of growth rates are statistical: they
describe the sample of pairs, not a numerical error. None of these entries is a physical approximation. The
finite hbar, the coarse graining into Planck cells and the finite times are part of the definition of the
computed quantity; how the results depend on them is studied by varying m and L (docs/RESULTS.md), and is not
part of any error bar.

## 11. Software

Python 3 with NumPy [33], SciPy [34] (LAPACK, ARPACK, SuperLU, DOP853), Numba [35] (network simplex and
transport kernels), POT [10] (dense reference solver, the authors'-indicator mode and tests) and Matplotlib.
Versions of the cluster runs: Python 3.13.12, NumPy 2.5.4, SciPy 1.18.1, Numba 0.68.1, POT 0.9.7.post1,
threadpoolctl 3.7.0, Matplotlib 3.11.2, pytest 9.2.0. Every JSON output records its command-line arguments and
the SHA-256 of the code and of every `qpd` engine that produced it.

## 12. References

1. Z. Wang, Y. Wang and B. Wu, "Quantum chaos and physical distance between quantum states", Phys. Rev. E 103,
   042209 (2021), doi:10.1103/PhysRevE.103.042209.
2. C. Villani, *Optimal Transport: Old and New*, Grundlehren der mathematischen Wissenschaften 338 (Springer,
   2009).
3. G. Peyré and M. Cuturi, "Computational optimal transport", Found. Trends Mach. Learn. 11(5-6), 355-607
   (2019), doi:10.1561/2200000073.
4. M. Cuturi, "Sinkhorn distances: lightspeed computation of optimal transport", Adv. Neural Inf. Process. Syst.
   26, 2292-2300 (2013).
5. R. K. Ahuja, T. L. Magnanti and J. B. Orlin, *Network Flows: Theory, Algorithms, and Applications*
   (Prentice Hall, 1993), ch. 11, "Minimum Cost Flows: Network Simplex Algorithms".
6. W. H. Cunningham, "A network simplex method", Math. Program. 11, 105-116 (1976).
7. J. Altschuler, J. Weed and P. Rigollet, "Near-linear time approximation algorithms for optimal transport via
   Sinkhorn iteration", Adv. Neural Inf. Process. Syst. 30, 1961-1971 (2017), Lemma 7.
8. B. Schmitzer, "A sparse multiscale algorithm for dense optimal transport", J. Math. Imaging Vis. (2016),
   doi:10.1007/s10851-016-0653-9.
9. N. Bonneel, M. van de Panne, S. Paris and W. Heidrich, "Displacement interpolation using Lagrangian mass
   transport", ACM Trans. Graph. 30(6) (2011), doi:10.1145/2070781.2024192.
10. R. Flamary et al., "POT: Python Optimal Transport", J. Mach. Learn. Res. 22(78), 1-8 (2021).
11. H. Tal-Ezer and R. Kosloff, "An accurate and efficient scheme for propagating the time dependent
    Schrödinger equation", J. Chem. Phys. 81, 3967-3971 (1984), doi:10.1063/1.448136.
12. NIST Digital Library of Mathematical Functions, Eq. 10.14.4, https://dlmf.nist.gov/10.14.E4 (for real
    argument the factor exp|Im z| equals 1).
13. A. J. Hoffman and H. W. Wielandt, "The variation of the spectrum of a normal matrix", Duke Math. J. 20, 37-39
    (1953).
14. C. Davis and W. M. Kahan, "The rotation of eigenvectors by a perturbation. III", SIAM J. Numer. Anal. 7, 1-46
    (1970).
15. J. J. M. Cuppen, "A divide and conquer method for the symmetric tridiagonal eigenproblem", Numer. Math. 36,
    177-195 (1981).
16. M. Gu and S. C. Eisenstat, "A divide-and-conquer algorithm for the symmetric tridiagonal eigenproblem",
    SIAM J. Matrix Anal. Appl. 16, 172-191 (1995).
17. I. S. Dhillon and B. N. Parlett, "Multiple representations to compute orthogonal eigenvectors of symmetric
    tridiagonal matrices", Linear Algebra Appl. 387, 1-28 (2004).
18. E. Anderson et al., *LAPACK Users' Guide*, 3rd ed. (SIAM, 1999).
19. R. B. Lehoucq, D. C. Sorensen and C. Yang, *ARPACK Users' Guide: Solution of Large-Scale Eigenvalue Problems
    with Implicitly Restarted Arnoldi Methods* (SIAM, 1998).
20. T. Ericsson and A. Ruhe, "The spectral transformation Lanczos method for the numerical solution of large
    sparse generalized symmetric eigenvalue problems", Math. Comp. 35, 1251-1268 (1980).
21. X. S. Li, "An overview of SuperLU: algorithms, implementation, and user interface", ACM Trans. Math. Softw.
    31, 302-325 (2005).
22. G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed. (Johns Hopkins University Press, 2013).
23. E. Hairer, S. P. Nørsett and G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*,
    2nd rev. ed., Springer Series in Computational Mathematics 8 (Springer, 1993).
24. B. V. Chirikov, "A universal instability of many-dimensional oscillator systems", Phys. Rep. 52, 263-379
    (1979).
25. G. Casati, B. V. Chirikov, F. M. Izraelev and J. Ford, "Stochastic behavior of a quantum pendulum under a
    periodic perturbation", in *Stochastic Behavior in Classical and Quantum Hamiltonian Systems*, edited by
    G. Casati and J. Ford, Lecture Notes in Physics 93 (Springer, 1979), pp. 334-352, doi:10.1007/BFb0021757.
26. V. Oganesyan and D. A. Huse, "Localization of interacting fermions at high temperature", Phys. Rev. B 75,
    155111 (2007).
27. Y. Y. Atas, E. Bogomolny, O. Giraud and G. Roux, "Distribution of the ratio of consecutive level spacings in
    random matrix ensembles", Phys. Rev. Lett. 110, 084101 (2013).
28. A. Gubin and L. F. Santos, "Quantum chaos: an introduction via chains of interacting spins 1/2", Am. J. Phys.
    80, 246 (2012), doi:10.1119/1.3671068.
29. B. Efron, "Bootstrap methods: another look at the jackknife", Ann. Statist. 7, 1-26 (1979).
30. Code of [1] by its authors: https://github.com/wzdlc1996/PhysicalDistance
31. R. S. Varga, *Geršgorin and His Circles*, Springer Series in Computational Mathematics 36 (Springer, 2004),
    doi:10.1007/978-3-642-17798-9 (it reprints Gershgorin's 1931 paper).
32. W. Kahan, "Inclusion theorems for clusters of eigenvalues of Hermitian matrices", technical report, Computer
    Science Department, University of Toronto (1967).
33. C. R. Harris et al., "Array programming with NumPy", Nature 585, 357-362 (2020).
34. P. Virtanen et al., "SciPy 1.0: fundamental algorithms for scientific computing in Python", Nat. Methods 17,
    261-272 (2020).
35. S. K. Lam, A. Pitrou and S. Seibert, "Numba: a LLVM-based Python JIT compiler", in Proceedings of the
    Second Workshop on the LLVM Compiler Infrastructure in HPC (LLVM-HPC 2015), doi:10.1145/2833157.2833162.
