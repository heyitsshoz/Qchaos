"""Checks of qpd.transport.graph_w1 and the spin-chain metric graphs.

References: dense POT with the all-pairs shortest-path cost matrix (the definition of W1 for a graph metric),
and the closed-form spin metrics (Eq. 23 and Hamming) evaluated pair by pair.
"""

import itertools
import math

import numpy as np
import ot
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

from qpd.transport import graph_w1
from quantum_physical_distance import build_spin_subspace, spin_hamming_edges, spin_hop_edges


def _apsp(n, eu, ev, w):
    A = coo_matrix((np.concatenate([w, w]), (np.concatenate([eu, ev]), np.concatenate([ev, eu]))), shape=(n, n))
    return shortest_path(A.tocsr(), directed=False)


def _check(res, ref):
    assert res["converged"]
    assert res["lower"] <= ref * (1 + 1e-14) + 1e-300
    assert res["upper"] >= ref * (1 - 1e-14)
    assert math.isclose(res["value"], ref, rel_tol=1e-12, abs_tol=1e-15)


@pytest.mark.parametrize("seed", range(25))
def test_graph_w1_equals_dense_w1_with_shortest_path_costs(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 50))
    edges = {(int(rng.integers(0, k)), k) for k in range(1, n)}
    target = min(n - 1 + int(rng.integers(0, 2 * n)), n * (n - 1) // 2)
    while len(edges) < target:
        u, v = sorted(rng.integers(0, n, 2).tolist())
        if u != v:
            edges.add((u, v))
    eu, ev = map(np.array, zip(*sorted(edges)))
    w = rng.uniform(0.1, 3.0, eu.size) if seed % 2 else np.ones(eu.size)
    p, q = rng.random(n), rng.random(n)
    res = graph_w1(p, q, eu, ev, w)
    D = _apsp(n, eu, ev, w)
    ref = ot.emd2(p / p.sum(), q / q.sum(), D, numItermax=10_000_000)
    _check(res, ref)


@pytest.mark.parametrize("N,k", [(5, 2), (7, 3), (8, 4), (9, 2)])
def test_hop_graph_shortest_paths_are_eq23(N, k):
    states = build_spin_subspace(N, k)
    eu, ev, n = spin_hop_edges(states, N)
    D = _apsp(n, eu, ev, np.ones(eu.size))
    S = np.array(states)
    eq23 = np.abs(S[:, None, :] - S[None, :, :]).sum(-1)       # sum_r |x_r - y_r| of the sorted positions
    assert np.array_equal(D, eq23)


@pytest.mark.parametrize("N,k", [(5, 2), (7, 3), (8, 4), (6, 1), (6, 5)])
def test_two_layer_graph_shortest_paths_are_hamming(N, k):
    states = build_spin_subspace(N, k)
    eu, ev, n = spin_hamming_edges(states, N)
    D = _apsp(n, eu, ev, np.ones(eu.size))[:len(states), :len(states)]
    occ = np.zeros((len(states), N))
    for i, s in enumerate(states):
        occ[i, list(s)] = 1
    hamming = np.abs(occ[:, None, :] - occ[None, :, :]).sum(-1)
    assert np.array_equal(D, hamming)


@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("N,k", [(8, 3), (10, 4), (11, 2)])
def test_spin_w1_matches_dense_pot(N, k, paper):
    rng = np.random.default_rng(N * 10 + k + paper)
    states = build_spin_subspace(N, k)
    S = np.array(states)
    if paper:
        occ = np.zeros((len(states), N))
        for i, s in enumerate(states):
            occ[i, list(s)] = 1
        C = np.abs(occ[:, None, :] - occ[None, :, :]).sum(-1)
        eu, ev, n = spin_hamming_edges(states, N)
    else:
        C = np.abs(S[:, None, :] - S[None, :, :]).sum(-1).astype(float)
        eu, ev, n = spin_hop_edges(states, N)
    for _ in range(4):
        p, q = rng.random(len(states)) ** 3, rng.random(len(states)) ** 3
        res = graph_w1(p, q, eu, ev, n_nodes=n)
        _check(res, ot.emd2(p / p.sum(), q / q.sum(), C, numItermax=10_000_000))


def test_trivial_subspace():
    states = build_spin_subspace(5, 0)
    for builder in (spin_hop_edges, spin_hamming_edges):
        eu, ev, n = builder(states, 5)
        res = graph_w1(np.ones(1), np.ones(1), eu, ev, n_nodes=n)
        assert res["value"] == 0.0
