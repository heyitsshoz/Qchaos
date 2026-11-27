"""Checks of qpd.transport.grid_w1 against dense POT on the same cells and metric.

dense_pairs=0 forces column generation (restricted solve + all-pairs dual check) even on tiny grids, so the
sparse path is what is being tested. Every case must give the dense value to ~1e-12 and a certificate
lower <= W1 <= upper that brackets it.
"""

import itertools
import math

import numpy as np
import ot
import pytest

from qpd.transport import GridMetric, GridOptions, grid_w1


def _dense_w1(p, q, shape, spacings, periodic):
    p = p.ravel() / p.sum()
    q = q.ravel() / q.sum()
    diff = p - q
    ia, ib = np.flatnonzero(diff > 0), np.flatnonzero(diff < 0)
    if ia.size == 0:
        return 0.0
    a, b = diff[ia], -diff[ib]
    ca = np.column_stack(np.unravel_index(ia, shape))
    cb = np.column_stack(np.unravel_index(ib, shape))
    metric = GridMetric(tuple(shape), tuple(spacings), tuple(periodic))
    I, J = (x.ravel() for x in np.meshgrid(np.arange(ia.size), np.arange(ib.size), indexing="ij"))
    C = metric.cost(ca[I], cb[J]).reshape(ia.size, ib.size)
    mass = a.sum()
    return ot.emd2(a / mass, b / b.sum(), C, numItermax=100_000_000) * mass


def _check(res, ref, rtol=1e-11):
    assert res["converged"]
    assert res["lower"] <= ref * (1 + 1e-14) + 1e-300
    assert res["upper"] >= ref * (1 - 1e-14)
    assert math.isclose(res["value"], ref, rel_tol=rtol, abs_tol=1e-300)
    assert res["upper"] - res["lower"] <= 1e-10 * max(ref, 1e-300)


FORCE_CG = GridOptions(dense_pairs=0)


def _gaussian(shape, centre, width, periodic, rng):
    grids = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    r2 = np.zeros(shape)
    for g, c, n, per in zip(grids, centre, shape, periodic):
        d = np.abs(g - c)
        if per:
            d = np.minimum(d, n - d)
        r2 += d ** 2
    return np.exp(-r2 / (2 * width ** 2)) + 1e-6 * rng.random(shape)


@pytest.mark.parametrize("m", [5, 8, 13, 20])
@pytest.mark.parametrize("kind", ["random", "smooth", "sparse"])
def test_2d_torus_matches_dense(m, kind):
    rng = np.random.default_rng(m * 7 + len(kind))
    shape, spacings, periodic = (m, m), (2 * math.pi / m,) * 2, (True, True)
    if kind == "random":
        p, q = rng.random(shape), rng.random(shape)
    elif kind == "smooth":
        p = _gaussian(shape, (1.0, m - 2.0), m / 6, periodic, rng)      # near the corner: wraps around
        q = _gaussian(shape, (m / 2, 1.5), m / 5, periodic, rng)
    else:
        p, q = rng.random(shape) * (rng.random(shape) < 0.2), rng.random(shape) * (rng.random(shape) < 0.2)
        p[0, 0] += 1e-3
        q[-1, -1] += 1e-3
    ref = _dense_w1(p, q, shape, spacings, periodic)
    _check(grid_w1(p, q, shape, spacings, periodic, FORCE_CG), ref)


@pytest.mark.parametrize("L", [3, 4, 5])
def test_4d_bose_hubbard_like_grid_matches_dense(L):
    """Shape (L, L, L, L), periodic phase axes 1 and 3, as the Bose-Hubbard Planck cells."""
    rng = np.random.default_rng(L)
    shape, spacings, periodic = (L,) * 4, (1.0 / L,) * 4, (False, True, False, True)
    p = _gaussian(shape, (0.5, L - 1.0, 1.0, 0.0), L / 3, periodic, rng)
    q = _gaussian(shape, (1.0, 0.0, 0.5, L - 0.5), L / 3, periodic, rng)
    ref = _dense_w1(p, q, shape, spacings, periodic)
    _check(grid_w1(p, q, shape, spacings, periodic, FORCE_CG), ref)


def test_anisotropic_spacing_and_open_axes():
    rng = np.random.default_rng(3)
    shape, spacings, periodic = (9, 14), (0.3, 1.7), (False, True)
    p, q = rng.random(shape), rng.random(shape)
    ref = _dense_w1(p, q, shape, spacings, periodic)
    _check(grid_w1(p, q, shape, spacings, periodic, FORCE_CG), ref)


@pytest.mark.parametrize("opts", [
    GridOptions(dense_pairs=0, k_nearest=1, multiscale=False),        # weak start: many rounds
    GridOptions(dense_pairs=0, k_nearest=1, multiscale=True),
    GridOptions(dense_pairs=0, leaf_level=0),                         # single-cell leaves: finest pruning
    GridOptions(dense_pairs=0, leaf_level=40),                        # one leaf holds everything: no pruning
    GridOptions(),                                                    # default (dense for this size)
])
def test_options_change_work_not_result(opts):
    rng = np.random.default_rng(11)
    m = 16
    shape, spacings, periodic = (m, m), (2 * math.pi / m,) * 2, (True, True)
    p = _gaussian(shape, (3.0, 12.0), 2.5, periodic, rng)
    q = _gaussian(shape, (11.0, 2.0), 3.5, periodic, rng)
    ref = _dense_w1(p, q, shape, spacings, periodic)
    _check(grid_w1(p, q, shape, spacings, periodic, opts), ref)


def test_identical_distributions_give_zero():
    rng = np.random.default_rng(0)
    p = rng.random((6, 6))
    res = grid_w1(p, p.copy(), (6, 6), (1.0, 1.0), (True, True), FORCE_CG)
    assert res["value"] == 0.0 and res["lower"] == 0.0 and res["moving_mass"] == 0.0


def test_single_source_has_closed_form():
    """All difference mass at one cell: the only feasible plan sends it to every sink, W1 = sum_j b_j d(x0, y_j)."""
    rng = np.random.default_rng(1)
    shape = (7, 7)
    q = rng.random(shape)
    p = q.copy()
    p[3, 3] += 0.5
    res = grid_w1(p, q, shape, (1.0, 1.0), (True, True), FORCE_CG)
    pn, qn = p.ravel() / p.sum(), q.ravel() / q.sum()
    diff = pn - qn
    ib = np.flatnonzero(diff < 0)
    cb = np.column_stack(np.unravel_index(ib, shape))
    d = GridMetric(shape, (1.0, 1.0), (True, True)).cost(np.tile([[3, 3]], (ib.size, 1)), cb)
    exact = math.fsum((-diff[ib] * d).tolist())
    assert math.isclose(res["value"], exact, rel_tol=1e-12)


def _brute_metric(x, y, shape, spacings, periodic):
    best = np.inf
    for shift in itertools.product(*[(-1, 0, 1) if per else (0,) for per in periodic]):
        d = (x - y + np.array(shift) * np.array(shape)) * np.array(spacings)
        best = min(best, np.sqrt((d ** 2).sum()))
    return best


def test_box_bound_is_the_exact_minimum_over_the_boxes():
    """_box_dist must never exceed the true minimum over all cell pairs (validity); it is in fact equal to it."""
    from qpd.transport import _box_dist
    rng = np.random.default_rng(4)
    for _ in range(300):
        d = int(rng.integers(1, 4))
        shape = rng.integers(2, 9, d)
        periodic = rng.random(d) < 0.6
        spacings = rng.uniform(0.2, 2.0, d)
        lo_a, lo_b = (np.array([rng.integers(0, n) for n in shape]) for _ in range(2))
        hi_a = np.array([rng.integers(l, n) for l, n in zip(lo_a, shape)])
        hi_b = np.array([rng.integers(l, n) for l, n in zip(lo_b, shape)])
        cells_a = np.array(list(itertools.product(*[range(l, h + 1) for l, h in zip(lo_a, hi_a)])))
        cells_b = np.array(list(itertools.product(*[range(l, h + 1) for l, h in zip(lo_b, hi_b)])))
        brute = min(_brute_metric(x, y, shape, spacings, periodic) for x in cells_a for y in cells_b)
        bound = _box_dist(lo_a, hi_a, lo_b, hi_b, shape.astype(np.int64), spacings, periodic)
        assert bound <= brute * (1 + 1e-15)
        assert math.isclose(bound, brute, rel_tol=1e-14, abs_tol=1e-15)


def test_spatial_tree_structure():
    """Children partition their parent's member range, every member lies in its node's box, the root holds all."""
    from qpd.transport import SpatialTree
    rng = np.random.default_rng(6)
    for d in (1, 2, 4):
        coords = np.unique(rng.integers(0, 13, (300, d)), axis=0)
        for leaf in (0, 1, 2):
            t = SpatialTree.build(coords, leaf)
            assert np.array_equal(np.sort(t.perm), np.arange(len(coords)))
            assert np.array_equal(t.coords, coords[t.perm])
            root = t.start.size - 1
            assert t.start[root] == 0 and t.end[root] == len(coords)
            for v in range(t.start.size):
                members = t.coords[t.start[v]:t.end[v]]
                assert np.all(members >= t.lo[v]) and np.all(members <= t.hi[v])
                assert np.array_equal(members.min(0), t.lo[v]) and np.array_equal(members.max(0), t.hi[v])
                if t.child_count[v]:
                    kids = range(t.child_start[v], t.child_start[v] + t.child_count[v])
                    assert t.start[kids[0]] == t.start[v] and t.end[kids[-1]] == t.end[v]
                    assert all(t.end[c] == t.start[c + 1] for c in kids[:-1])


def test_pruned_scan_equals_brute_force():
    """With best[y] initialised to wy[y] + margin, the pruned scan must return exactly the brute-force minimum."""
    from qpd.transport import SpatialTree, pruned_min_scan
    rng = np.random.default_rng(5)
    for trial in range(60):
        d = 2 if trial % 2 else 4
        shape = tuple(int(n) for n in rng.integers(3, 12, d))
        periodic = tuple(bool(x) for x in rng.random(d) < 0.5)
        metric = GridMetric(shape, tuple(rng.uniform(0.3, 1.5, d)), periodic)
        cx = np.unique(np.column_stack([rng.integers(0, n, 90) for n in shape]), axis=0).astype(np.int64)
        cy = np.unique(np.column_stack([rng.integers(0, n, 60) for n in shape]), axis=0).astype(np.int64)
        nx_, ny_ = len(cx), len(cy)
        wx, wy = rng.normal(0, 2, nx_), rng.normal(0, 2, ny_)
        margin = float(rng.choice([0.0, 0.3, -0.2]))
        best = wy + margin
        arg = np.full(ny_, -1, np.int64)
        tx, ty = SpatialTree.build(cx, int(rng.integers(0, 3))), SpatialTree.build(cy, int(rng.integers(0, 3)))
        pruned_min_scan(tx, wx, ty, wy, best, arg, metric, margin, n_tasks=int(rng.integers(1, 20)))
        I, J = np.meshgrid(np.arange(nx_), np.arange(ny_), indexing="ij")
        V = metric.cost(cx[I.ravel()], cy[J.ravel()]).reshape(nx_, ny_) - wx[:, None]
        ref = np.minimum(wy + margin, V.min(axis=0))
        assert np.array_equal(best, ref)
        hit = arg >= 0
        assert np.array_equal(V[arg[hit], np.flatnonzero(hit)], best[hit])


@pytest.mark.parametrize("seed", range(6))
def test_certificate_is_valid_before_convergence(seed):
    """Stopped after one round from a weak start, the bounds must still bracket the exact value."""
    rng = np.random.default_rng(20 + seed)
    m = 18
    shape, spacings, periodic = (m, m), (2 * math.pi / m,) * 2, (True, True)
    p = _gaussian(shape, rng.uniform(0, m, 2), 2.0, periodic, rng)
    q = _gaussian(shape, rng.uniform(0, m, 2), 3.0, periodic, rng)
    ref = _dense_w1(p, q, shape, spacings, periodic)
    res = grid_w1(p, q, shape, spacings, periodic,
                  GridOptions(dense_pairs=0, k_nearest=1, multiscale=False, max_rounds=1, leaf_level=0))
    assert res["lower"] <= ref * (1 + 1e-14)
    assert res["upper"] >= ref * (1 - 1e-14)
    assert not res["converged"] or math.isclose(res["value"], ref, rel_tol=1e-11)


@pytest.mark.parametrize("seed", range(4))
def test_many_rounds_with_pruning_from_weak_start(seed):
    rng = np.random.default_rng(40 + seed)
    m = 24
    shape, spacings, periodic = (m, m), (2 * math.pi / m,) * 2, (True, True)
    p = _gaussian(shape, rng.uniform(0, m, 2), 2.5, periodic, rng)
    q = _gaussian(shape, rng.uniform(0, m, 2), 4.0, periodic, rng)
    ref = _dense_w1(p, q, shape, spacings, periodic)
    res = grid_w1(p, q, shape, spacings, periodic,
                  GridOptions(dense_pairs=0, k_nearest=1, multiscale=False, leaf_level=0))
    assert res["rounds"] > 3                       # the weak start needs column generation
    _check(res, ref)


def test_metric_matches_brute_force_minimum_image():
    rng = np.random.default_rng(2)
    shape, spacings, periodic = (6, 9, 4), (0.5, 1.0, 2.0), (True, False, True)
    metric = GridMetric(shape, spacings, periodic)
    pts = np.array(list(itertools.product(*[range(n) for n in shape])))
    i, j = rng.integers(0, len(pts), 500), rng.integers(0, len(pts), 500)
    brute = []
    for x, y in zip(pts[i], pts[j]):
        best = np.inf
        for shift in itertools.product(*[(-1, 0, 1) if per else (0,) for per in periodic]):
            d = (x - y + np.array(shift) * np.array(shape)) * np.array(spacings)
            best = min(best, np.sqrt((d ** 2).sum()))
        brute.append(best)
    assert np.allclose(metric.cost(pts[i], pts[j]), brute, rtol=1e-15, atol=0)


# ----------------------------------------------------------------------------------------------------------------
# Bose-Hubbard Planck cells under phase shifts (bh-initial at t = 0)
# ----------------------------------------------------------------------------------------------------------------

def _bh_cells(L, theta2):
    import quantum_physical_distance as q
    model = q.MatrixFreeBoseHubbard(L, 2.0, q.ArrayBackend("numpy"))
    return np.asarray(model.project_4d_phase_space(model.make_coherent_state(0.22, 0.8 * math.pi, 0.2475, theta2)))


def _ring_w1(p, r, L):
    """W1 on a ring of L points (spacing 1 / L) along the last axis: min over c of sum |F - c|, F = cumsum(p - r)."""
    F = np.cumsum(p - r, axis=-1)
    return np.abs(F - np.median(F, axis=-1, keepdims=True)).sum(axis=-1) / L


@pytest.mark.parametrize("L", [4, 5, 6])
def test_planck_cells_translate_exactly_under_whole_cell_phase_shifts(L):
    """theta2 enters a coherent state as exp(i n2 theta2). With n2 = c L + d, the phase-cell DFT over d moves by
    exactly j bins for theta2 + 2 pi j / L. A shift by a fraction of a bin is mostly not a translation: it reshapes
    the cell distribution, which is why bh-initial's ratio to the classical distance depends on where theta2 sits
    in its cell while the shift is below one cell."""
    P = _bh_cells(L, 2.0)
    for j in (1, 2):
        assert np.abs(_bh_cells(L, 2.0 + 2 * math.pi * j / L) - np.roll(P, j, axis=3)).max() <= 1e-14
    Q = _bh_cells(L, 2.0 + 2 * math.pi * 0.05 / L)
    fq = np.fft.fftfreq(L) * L
    best = min(np.abs(Q - np.real(np.fft.ifft(np.fft.fft(P, axis=3) * np.exp(-2j * math.pi * fq * s / L), axis=3))).sum()
               for s in np.linspace(0.0, 0.2, 41))                    # the best Fourier translate of P
    assert best >= 0.5 * np.abs(Q - P).sum()


@pytest.mark.parametrize("L,cells", [(4, 0.05), (5, 0.5), (6, 2.0)])
def test_exact_w1_of_a_phase_shift_lies_between_its_ring_bounds(L, cells):
    """A pure theta2 shift keeps the mass of every (n1, theta1, n2) fibre, so the 4D W1 lies between the ring W1 of
    the theta2 marginals (projection is 1-Lipschitz) and the sum of the fibres' ring W1 (a feasible plan): an
    independent check of grid_w1 on Planck-cell distributions."""
    P, Q = _bh_cells(L, 2.0), _bh_cells(L, 2.0 + 2 * math.pi * cells / L)
    assert np.abs(P.sum(axis=3) - Q.sum(axis=3)).max() <= 1e-14
    lo = _ring_w1(P.sum(axis=(0, 1, 2)), Q.sum(axis=(0, 1, 2)), L)
    hi = float(_ring_w1(P, Q, L).sum())
    res = grid_w1(P, Q, (L,) * 4, (1.0 / L,) * 4, (False, True, False, True), FORCE_CG)
    assert res["converged"] and lo * (1 - 1e-12) <= res["value"] <= hi * (1 + 1e-12)


# ----------------------------------------------------------------------------------------------------------------
# Certificates for the other solvers (plan_bounds): Sinkhorn and the dense reference
# ----------------------------------------------------------------------------------------------------------------

def _grid_case(seed):
    """A small grid (2D torus, 4D Bose-Hubbard-like, or 2D open and anisotropic) and two distributions on it."""
    rng = np.random.default_rng(300 + seed)
    kind = seed % 3
    if kind == 0:
        m = int(rng.integers(5, 12))
        shape, spacings, periodic = (m, m), (2 * math.pi / m,) * 2, (True, True)
    elif kind == 1:
        shape, spacings, periodic = (4, 4, 4, 4), (0.25,) * 4, (False, True, False, True)
    else:
        shape, spacings, periodic = (7, 5), (0.3, 0.7), (False, False)
    p = _gaussian(shape, rng.uniform(0, 4, len(shape)), rng.uniform(0.7, 2.5), periodic, rng)
    q = _gaussian(shape, rng.uniform(0, 4, len(shape)), rng.uniform(0.7, 2.5), periodic, rng) if seed % 2 \
        else rng.random(shape)
    return rng, shape, spacings, periodic, p, q


def _kernel(shape, spacings, periodic):
    import quantum_physical_distance as q
    geometry = q.GridGeometry(shape, spacings, tuple(i for i, per in enumerate(periodic) if per))
    return q, q.MultiScaleFFTKernel(geometry, q.ArrayBackend("numpy"))


def _consistent(lo, hi, exact):
    """Two certified intervals for the same W1 must overlap."""
    return lo <= hi and lo <= exact["upper"] and exact["lower"] <= hi


@pytest.mark.parametrize("seed", range(9))
def test_plan_bounds_hold_for_arbitrary_candidates(seed):
    """The certificate must hold whatever the solver handed it: random potentials with nan and inf entries,
    random plans with negative, huge or nan entries, the zero plan, no potentials."""
    from qpd.transport import plan_bounds
    rng, shape, spacings, periodic, p, q = _grid_case(seed)
    exact = grid_w1(p, q, shape, spacings, periodic)
    n = p.size
    noisy = rng.normal(0, 3, n)
    noisy[rng.random(n) < 0.1] = np.inf
    huge = rng.normal(0, 1e3, n)
    huge[rng.random(n) < 0.2] = np.nan
    shifted = rng.normal(-50, 1, n)                 # large offset with gaps: the gaps need potentials of their own
    shifted[rng.random(n) < 0.3] = np.nan
    plans = [None,
             lambda src, snk, c: rng.random(c.shape),
             lambda src, snk, c: np.where(rng.random(c.shape) < 0.3, -1.0, 1e5 * rng.random(c.shape)),
             lambda src, snk, c: np.full(c.shape, np.nan)]
    for potentials in (None, noisy, huge, shifted):
        for plan in plans:
            res = plan_bounds(p, q, shape, spacings, periodic, potentials, plan)
            assert _consistent(res["lower"], res["upper"], exact)


@pytest.mark.parametrize("seed", range(9))
def test_plan_bounds_are_tight_for_optimal_candidates(seed):
    """With POT's optimal plan and dual potentials the interval closes to rounding level."""
    from qpd.transport import plan_bounds
    _, shape, spacings, periodic, p, q = _grid_case(seed)
    exact = grid_w1(p, q, shape, spacings, periodic)
    d = p.ravel() / p.sum() - q.ravel() / q.sum()
    ia, ib = np.flatnonzero(d > 0), np.flatnonzero(d < 0)
    metric = GridMetric(shape, spacings, periodic)
    I, J = (x.ravel() for x in np.meshgrid(np.arange(ia.size), np.arange(ib.size), indexing="ij"))
    C = metric.cost(np.column_stack(np.unravel_index(ia, shape))[I],
                    np.column_stack(np.unravel_index(ib, shape))[J]).reshape(ia.size, ib.size)
    G, log = ot.emd(d[ia] / d[ia].sum(), -d[ib] / -d[ib].sum(), C, numItermax=100_000_000, log=True)
    potentials = np.full(p.size, np.nan)
    potentials[ia] = log["u"]
    row, col = np.full(p.size, -1), np.full(p.size, -1)
    row[ia], col[ib] = np.arange(ia.size), np.arange(ib.size)
    res = plan_bounds(p, q, shape, spacings, periodic, potentials, lambda src, snk, c: G[np.ix_(row[src], col[snk])])
    assert _consistent(res["lower"], res["upper"], exact)
    assert res["upper"] - res["lower"] <= 1e-10 * exact["value"]


@pytest.mark.parametrize("seed", range(6))
def test_sinkhorn_interval_contains_the_exact_value_and_narrows_with_epsilon(seed):
    """--solver sinkhorn: the certified interval must contain the exact W1 at every epsilon, and close in as
    epsilon decreases (2, 1, 0.5 grid spacings, all reached by the annealing on these grids)."""
    _, shape, spacings, periodic, p, q = _grid_case(seed)
    qpd_main, kernel = _kernel(shape, spacings, periodic)
    exact = grid_w1(p, q, shape, spacings, periodic)
    widths = []
    for scale in (2.0, 1.0, 0.5):
        res = qpd_main.compute_physical_distance_w1(p, q, kernel, target_eps=scale * min(spacings))
        assert math.isclose(res["effective_eps"], scale * min(spacings))
        assert _consistent(res["physical_dist_lower"], res["physical_dist_upper"], exact)
        assert res["physical_dist_lower"] <= res["physical_dist"] <= res["physical_dist_upper"]
        widths.append(res["physical_dist_upper"] - res["physical_dist_lower"])
    assert widths[0] > widths[1] > widths[2]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("support_tol", [1e-14, 1e-4])
def test_dense_reference_interval_includes_its_truncation(seed, support_tol):
    """--solver exact-dense: the interval contains the exact W1 with the dropped tails included; truncation_bound
    (in the units of physical_dist) bounds the truncation's effect on the value; nothing dropped: rounding only."""
    _, shape, spacings, periodic, p, q = _grid_case(seed)
    q = 0.97 * p / p.sum() + 0.03 * q / q.sum()          # small moving mass: the tails matter
    qpd_main, kernel = _kernel(shape, spacings, periodic)
    exact = grid_w1(p, q, shape, spacings, periodic)
    p_before = p.copy()
    res = qpd_main.compute_physical_distance_w1_dense(p, q, kernel, support_tol=support_tol)
    assert np.array_equal(p, p_before)                    # the inputs are not normalised in place
    assert res["converged"]
    assert _consistent(res["physical_dist_lower"], res["physical_dist_upper"], exact)
    assert abs(res["physical_dist"] - exact["value"]) <= res["truncation_bound"] + 1e-11 * exact["value"]
    if res["truncation_bound"] == 0.0:
        assert res["physical_dist_upper"] - res["physical_dist_lower"] <= 1e-10 * exact["value"]


def test_identical_distributions_give_a_rounding_level_interval_in_every_solver():
    _, shape, spacings, periodic, p, _ = _grid_case(0)
    qpd_main, kernel = _kernel(shape, spacings, periodic)
    for res in (qpd_main.compute_physical_distance_w1(p, p.copy(), kernel),
                qpd_main.compute_physical_distance_w1_dense(p, p.copy(), kernel)):
        assert res["physical_dist"] == 0.0
        assert res["physical_dist_lower"] == 0.0 <= res["physical_dist_upper"] <= 1e-14


@pytest.mark.parametrize("seed", range(6))
def test_centred_dual_bound_stays_within_the_diameter_before_convergence(seed):
    """Stopped after one round, the network-simplex potentials can be several diameters large; centring the dual
    pair keeps the KR potential that prices the input rounding within the diameter (module docstring, item 6)."""
    from qpd.transport import _solve_masses
    rng = np.random.default_rng(20 + seed)
    m = 18
    shape, spacings, periodic = (m, m), (2 * math.pi / m,) * 2, (True, True)
    p = _gaussian(shape, rng.uniform(0, m, 2), 2.0, periodic, rng)
    q = _gaussian(shape, rng.uniform(0, m, 2), 3.0, periodic, rng)
    d = p.ravel() / p.sum() - q.ravel() / q.sum()
    ia, ib = np.flatnonzero(d > 0), np.flatnonzero(d < 0)
    metric = GridMetric(shape, spacings, periodic)
    res = _solve_masses(d[ia], -d[ib], np.column_stack(np.unravel_index(ia, shape)).astype(np.int64),
                        np.column_stack(np.unravel_index(ib, shape)).astype(np.int64), metric,
                        GridOptions(dense_pairs=0, k_nearest=1, multiscale=False, max_rounds=1, leaf_level=0))
    assert 0.0 < res.dual_sup <= metric.diameter * (1 + 1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_every_interval_contains_a_w1_computed_from_scratch(seed):
    """An end-to-end reference that shares no code with the package: the cell distances of a 14 x 14 torus are
    built here with plain numpy and the transport problem on all cells is solved by POT. The intervals of the
    exact, dense and Sinkhorn solvers, and of plan_bounds given a random plan and random potentials, must contain
    that value, to within the reference's own rounding (1e-13 of the value)."""
    from qpd.transport import plan_bounds
    rng = np.random.default_rng(100 + seed)
    m = 14
    s = 2 * math.pi / m
    shape, spacings, periodic = (m, m), (s, s), (True, True)
    p = _gaussian(shape, rng.uniform(0, m, 2), rng.uniform(1.0, 2.0), periodic, rng)
    q = _gaussian(shape, rng.uniform(0, m, 2), rng.uniform(1.0, 2.0), periodic, rng)
    ix, iy = np.divmod(np.arange(m * m), m)
    dx = np.abs(ix[:, None] - ix[None, :])
    dy = np.abs(iy[:, None] - iy[None, :])
    C = s * np.sqrt(np.minimum(dx, m - dx) ** 2 + np.minimum(dy, m - dy) ** 2)
    ref = float(ot.emd2(p.ravel() / p.sum(), q.ravel() / q.sum(), C, numItermax=100_000_000))

    qpd_main, kernel = _kernel(shape, spacings, periodic)
    exact = grid_w1(p, q, shape, spacings, periodic)
    dense = qpd_main.compute_physical_distance_w1_dense(p, q, kernel)
    sinkhorn = qpd_main.compute_physical_distance_w1(p, q, kernel)
    junk = plan_bounds(p, q, shape, spacings, periodic, rng.normal(0, 2, m * m),
                       lambda src, snk, c: rng.random(c.shape))
    for lo, hi in ((exact["lower"], exact["upper"]),
                   (dense["physical_dist_lower"], dense["physical_dist_upper"]),
                   (sinkhorn["physical_dist_lower"], sinkhorn["physical_dist_upper"]),
                   (junk["lower"], junk["upper"])):
        assert lo <= ref * (1 + 1e-13) and ref * (1 - 1e-13) <= hi
    assert math.isclose(exact["value"], ref, rel_tol=1e-12)
