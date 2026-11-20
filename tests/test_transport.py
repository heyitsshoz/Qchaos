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
