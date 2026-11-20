"""qpd.slicing: inertia counts and interval eigenpairs against dense eigendecompositions."""

import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.sparse import diags, random as sparse_random

import quantum_physical_distance as q
from qpd.slicing import CountingFunction, gershgorin, inertia_count, interval_eigh, refined_solver
from qpd.spectral import bh_sector_blocks


def _matrices():
    rng = np.random.default_rng(5)
    A = sparse_random(300, 300, density=0.02, random_state=rng)
    yield "random", ((A + A.T) * 0.5 + diags(rng.standard_normal(300))).tocsr()
    model = q.MatrixFreeBoseHubbard(8, 2.0, q.ArrayBackend("numpy"))
    phys = np.flatnonzero(model.mask.ravel())
    N = model.N
    n1, n2 = np.unravel_index(phys, (N + 1, N + 1))
    H = model.sparse_hamiltonian()[phys][:, phys].tocsr()
    for lab, _, Hb in bh_sector_blocks(H, np.stack([n1, n2, N - n1 - n2])):
        yield f"bh-{lab}", Hb
    states = q.build_spin_subspace(12, 4)
    yield "xxz", q.build_xxz_hamiltonian(states, 12, eps_defect=0.5).tocsr()


@pytest.mark.parametrize("name,H", list(_matrices()))
def test_inertia_counts_and_gershgorin(name, H):
    e = eigh(H.toarray(), eigvals_only=True)
    lo, hi = gershgorin(H)
    assert lo <= e[0] and e[-1] <= hi
    for x in np.quantile(e, [0.1, 0.37, 0.5, 0.81]) + 1e-7:
        assert inertia_count(H, float(x)) == int(np.sum(e < x))
    cf = CountingFunction(H, points=17)
    assert cf(cf.lo - 1) == 0 and cf(cf.hi + 1) == H.shape[0]


@pytest.mark.parametrize("name,H", list(_matrices()))
def test_interval_eigh_matches_dense(name, H):
    e, V = eigh(H.toarray())
    scale = max(1.0, np.abs(e).max())
    rng = np.random.default_rng(1)
    for _ in range(3):
        a, b = np.sort(rng.uniform(e[0], e[-1], 2))
        a, b = (a + b) / 2 - 0.15 * (e[-1] - e[0]), (a + b) / 2 + 0.15 * (e[-1] - e[0])
        want = e[(e >= a) & (e < b)]
        got, U, res, radius = interval_eigh(H, a, b, k_guess=max(4, want.size // 2), radius_limit=1e-11 * scale,
                                            dense_below=10)
        assert got.size == want.size and np.max(np.abs(got - want)) <= 1e-11 * scale
        assert res.max() <= 1e-12 * scale
        assert np.max(np.abs(U.T @ U - np.eye(got.size))) <= 1e-12
        # Kahan: the computed values pair in order with the true ones within the radius (+ the reference's rounding)
        assert res.max() <= radius <= 1e-11 * scale
        assert np.max(np.abs(got - want)) <= radius + 1e-13 * scale


@pytest.mark.parametrize("name,H", list(_matrices()))
def test_refined_solves_reach_rounding_level_backward_error(name, H):
    """The shift-invert solves of interval_eigh: after one refinement step the backward error ||b - M x|| /
    (||M|| ||x||) is at rounding level, and never worse than SuperLU's plain solve (which can be ~1e3 worse)."""
    from scipy.sparse import identity
    from scipy.sparse.linalg import splu
    e = eigh(H.toarray(), eigvals_only=True)
    rng = np.random.default_rng(2)
    for sigma in np.quantile(e, [0.2, 0.5, 0.8]) + 1e-3 * (e[-1] - e[0]) / e.size:
        M = (H - sigma * identity(H.shape[0], format="csc")).tocsc()
        b = rng.standard_normal(H.shape[0])
        norm_m = float(abs(M).sum(axis=1).max())
        back = lambda x: np.linalg.norm(b - M @ x) / (norm_m * np.linalg.norm(x))
        refined, plain = back(refined_solver(M)(b)), back(splu(M, permc_spec="MMD_AT_PLUS_A").solve(b))
        assert refined <= 1e-15 and refined <= max(plain, 1e-16)
