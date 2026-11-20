"""Checks of qpd.netsimplex against independent solvers.

References: POT's dense network simplex (float data), networkx's network simplex (exact on integer data, so the
optimal costs must agree exactly), and HiGHS (sparse LPs). Every solve is also checked for primal feasibility,
dual feasibility, complementary slackness and strong feasibility of the final tree.
"""

import itertools
import math

import networkx as nx
import numpy as np
import ot
import pytest
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from qpd.netsimplex import NetworkSimplex, northwest_corner_tree


def _random_masses(rng, n, integer=False):
    if integer:
        return rng.integers(1, 20, n).astype(float)
    return rng.random(n) + 1e-3


def _balanced_integer(rng, na, nb):
    """Positive integer masses with equal totals; one case in four has all masses equal (maximal degeneracy)."""
    if rng.random() < 0.25:
        return np.full(na, float(nb)), np.full(nb, float(na))
    a = rng.integers(1, 20, na).astype(float)
    total = int(a.sum())
    if total < nb:
        a[0] += nb - total
        total = nb
    cuts = np.sort(rng.choice(np.arange(1, total), nb - 1, replace=False))   # random composition of the total
    return a, np.diff(np.concatenate([[0], cuts, [total]])).astype(float)


def _check_certificate(ns, rtol=1e-12):
    """Primal feasibility, dual feasibility, complementary slackness, zero duality gap, strong feasibility."""
    t, h, c, x = ns.arcs
    assert np.all(x >= 0.0)
    net = np.bincount(t, weights=x, minlength=ns.n) - np.bincount(h, weights=x, minlength=ns.n)
    scale = np.abs(ns.supply).sum()
    assert np.max(np.abs(net - ns.supply)) <= 1e-13 * scale
    rc = ns.reduced_costs()
    cscale = max(np.abs(c).max(), np.abs(ns.pi).max(), 1.0)
    assert rc.min() >= -1e-12 * cscale
    assert np.all(np.abs(rc[x > 0]) <= 1e-12 * cscale)
    gap = abs(ns.objective - ns.dual_objective)
    assert gap <= rtol * max(abs(ns.objective), 1e-300) + 1e-14 * scale * cscale
    assert ns.strong_feasibility_violations() == 0


def test_northwest_corner_tree_is_feasible_and_strongly_feasible():
    rng = np.random.default_rng(0)
    for trial in range(200):
        na, nb = rng.integers(1, 12, 2)
        if trial % 3 == 0:                            # many ties
            a, b = _balanced_integer(rng, na, nb)
        else:
            a, b = _random_masses(rng, na), _random_masses(rng, nb)
            b *= a.sum() / b.sum()
        tails, heads, flows, parent, parc, up = northwest_corner_tree(a, b)
        assert tails.size == na + nb - 1
        assert np.all(flows >= 0.0)
        out = np.bincount(tails, weights=flows, minlength=na)
        inn = np.bincount(heads - na, weights=flows, minlength=nb)
        assert np.allclose(out, a, rtol=0, atol=1e-12 * a.sum())
        assert np.allclose(inn, b, rtol=0, atol=1e-12 * a.sum())
        for v in range(1, na + nb):                   # down arcs carry positive flow
            if not up[v]:
                assert flows[parc[v]] > 0.0


@pytest.mark.parametrize("seed", range(20))
def test_dense_transport_matches_pot(seed):
    rng = np.random.default_rng(seed)
    na, nb = rng.integers(2, 40, 2)
    a, b = _random_masses(rng, na), _random_masses(rng, nb)
    a /= a.sum()
    b /= b.sum()
    C = rng.random((na, nb)) * rng.choice([1.0, 10.0, 1e-3])
    I, J = np.meshgrid(np.arange(na), np.arange(nb), indexing="ij")
    ns = NetworkSimplex.transportation(a, b, lambda i, j: C[i, j], I.ravel(), J.ravel())
    assert ns.solve() == "optimal"
    ref = ot.emd2(a, b, C, numItermax=10_000_000)
    assert abs(ns.objective - ref) <= 1e-12 * ref
    _check_certificate(ns)


def _nx_transport_cost(a, b, src, snk, cost):
    G = nx.DiGraph()
    for i, ai in enumerate(a):
        G.add_node(("s", i), demand=-int(ai))
    for j, bj in enumerate(b):
        G.add_node(("t", j), demand=int(bj))
    for i, j, c in zip(src, snk, cost):
        key = (("s", int(i)), ("t", int(j)))
        if not G.has_edge(*key) or G.edges[key]["weight"] > c:
            G.add_edge(*key, weight=int(c))
    return nx.min_cost_flow_cost(G)


@pytest.mark.parametrize("seed", range(30))
def test_integer_sparse_transport_matches_networkx_exactly(seed):
    rng = np.random.default_rng(100 + seed)
    na, nb = rng.integers(2, 25, 2)
    a, b = _balanced_integer(rng, na, nb)
    C = rng.integers(0, 6 if seed % 2 else 60, (na, nb)).astype(float)   # small ranges: heavy degeneracy
    mask = rng.random((na, nb)) < rng.uniform(0.1, 0.6)
    src, snk = np.nonzero(mask)
    ns = NetworkSimplex.transportation(a, b, lambda i, j: C[i, j], src, snk)
    assert ns.solve() == "optimal"
    t, h, c, _ = ns.arcs
    ref = _nx_transport_cost(a, b, t, h - na, c)      # same arc set, including the corner arcs
    assert ns.objective == ref                        # integer data: exact agreement
    assert ns.dual_objective == ref
    _check_certificate(ns, rtol=0.0)


def _random_connected_graph(rng, n, extra):
    edges = {(int(rng.integers(0, k)), k) for k in range(1, n)}           # random spanning tree
    target = min(n - 1 + extra, n * (n - 1) // 2)                         # a simple graph has at most n(n-1)/2 edges
    while len(edges) < target:
        u, v = sorted(rng.integers(0, n, 2).tolist())
        if u != v:
            edges.add((u, v))
    eu, ev = map(np.array, zip(*sorted(edges)))
    return eu, ev


@pytest.mark.parametrize("seed", range(30))
def test_integer_transshipment_matches_networkx_exactly(seed):
    rng = np.random.default_rng(200 + seed)
    n = int(rng.integers(2, 60))
    eu, ev = _random_connected_graph(rng, n, int(rng.integers(0, 2 * n)))
    w = rng.integers(0, 5 if seed % 2 else 40, eu.size).astype(float)
    supply = rng.integers(-15, 16, n).astype(float)
    supply[-1] -= supply.sum()
    ns = NetworkSimplex.transshipment(supply, eu, ev, w)
    assert ns.solve() == "optimal"
    G = nx.DiGraph()
    for v in range(n):
        G.add_node(v, demand=-int(supply[v]))
    for u, v, c in zip(eu, ev, w):
        G.add_edge(int(u), int(v), weight=int(c))
        G.add_edge(int(v), int(u), weight=int(c))
    assert ns.objective == nx.min_cost_flow_cost(G)
    _check_certificate(ns, rtol=0.0)


@pytest.mark.parametrize("seed", range(10))
def test_float_transshipment_matches_highs(seed):
    rng = np.random.default_rng(300 + seed)
    n = int(rng.integers(5, 80))
    eu, ev = _random_connected_graph(rng, n, 2 * n)
    w = rng.random(eu.size)
    supply = rng.standard_normal(n)
    supply -= supply.mean()
    ns = NetworkSimplex.transshipment(supply, eu, ev, w)
    assert ns.solve() == "optimal"
    E = eu.size
    A = csc_matrix((np.concatenate([np.ones(E), -np.ones(E), -np.ones(E), np.ones(E)]),
                    (np.concatenate([eu, ev, eu, ev]), np.concatenate([np.arange(E)] * 2 + [np.arange(E, 2 * E)] * 2))),
                   shape=(n, 2 * E))
    res = linprog(np.concatenate([w, w]), A_eq=A, b_eq=supply, bounds=(0, None), method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    assert res.status == 0
    assert abs(ns.objective - res.fun) <= 1e-8 * abs(res.fun)
    _check_certificate(ns)


def test_strong_feasibility_holds_after_every_pivot():
    rng = np.random.default_rng(7)
    for trial in range(40):
        na, nb = rng.integers(2, 15, 2)
        a, b = _balanced_integer(rng, na, nb)
        C = rng.integers(0, 4, (na, nb)).astype(float)                  # very degenerate
        I, J = np.meshgrid(np.arange(na), np.arange(nb), indexing="ij")
        ns = NetworkSimplex.transportation(a, b, lambda i, j: C[i, j], I.ravel(), J.ravel())
        for _ in range(10_000):
            status = ns.solve(max_iter=1)
            assert ns.strong_feasibility_violations() == 0
            if status == "optimal":
                break
        assert status == "optimal"
        assert ns.objective == _nx_transport_cost(a, b, I.ravel(), J.ravel(), C.ravel())


def test_warm_start_equals_cold_start():
    rng = np.random.default_rng(11)
    for trial in range(20):
        na, nb = rng.integers(3, 40, 2)
        a, b = _random_masses(rng, na), _random_masses(rng, nb)
        a /= a.sum()
        b /= b.sum()
        C = rng.random((na, nb))
        I, J = (x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
        first = rng.random(I.size) < 0.2
        ns = NetworkSimplex.transportation(a, b, lambda i, j: C[i, j], I[first], J[first])
        assert ns.solve() == "optimal"
        restricted = ns.objective
        rest = ~first
        ns.add_arcs(I[rest], na + J[rest], C[I[rest], J[rest]])
        assert ns.solve() == "optimal"
        ref = ot.emd2(a, b, C, numItermax=10_000_000)
        assert ns.objective <= restricted * (1 + 1e-14)
        assert abs(ns.objective - ref) <= 1e-12 * ref
        _check_certificate(ns)


def test_metric_costs_on_grid_match_pot():
    """Euclidean costs between grid points (the use case): many exact ties in the cost matrix."""
    rng = np.random.default_rng(5)
    for m in (4, 6, 9):
        pts = np.array(list(itertools.product(range(m), range(m))), dtype=float)
        p, q = rng.random(m * m), rng.random(m * m)
        p /= p.sum()
        q /= q.sum()
        common = np.minimum(p, q)
        ia, ib = np.flatnonzero(p - common > 0), np.flatnonzero(q - common > 0)
        a, b = (p - common)[ia], (q - common)[ib]
        b *= a.sum() / b.sum()
        C = np.sqrt(((pts[ia, None, :] - pts[None, ib, :]) ** 2).sum(-1))
        I, J = (x.ravel() for x in np.meshgrid(np.arange(ia.size), np.arange(ib.size), indexing="ij"))
        ns = NetworkSimplex.transportation(a, b, lambda i, j: C[i, j], I, J)
        assert ns.solve() == "optimal"
        ref = ot.emd2(a / a.sum(), b / b.sum(), C, numItermax=10_000_000) * a.sum()
        assert math.isclose(ns.objective, ref, rel_tol=1e-12)
        _check_certificate(ns)
