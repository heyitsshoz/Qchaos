"""Eigenvector error bounds of the kicked rotor (parity blocks of a unitary) and the XXZ chain (one dense
Hermitian eigendecomposition): the population-weighted and Cauchy-Schwarz forms of the qpd.longtime docstring.

Each test rotates every computed eigenvector into its neighbours by a known small angle, recomputes the residuals
of the rotated vectors, and checks that the change of every infinite-time distribution stays below the bounds of
the two runs added (each bounds its own distance to the exact result)."""

import math

import numpy as np
import pytest

import quantum_physical_distance as q
import qpd.spectral as spectral
from qpd.longtime import orthonormal_basis_residuals, scan_state_bounds
from qpd.spectral import KRParityBlock, dense_hermitian_eig, kr_embed, kr_parity_eig


def _givens(V, rng, eps):
    """V times two layers of disjoint Givens rotations of neighbouring columns, angles uniform in [-eps, eps]."""
    R = np.array(V, copy=True)
    for start in (0, 1):
        for j in range(start, R.shape[1] - 1, 2):
            a = eps * rng.uniform(-1.0, 1.0)
            c, s = math.cos(a), math.sin(a)
            R[:, [j, j + 1]] = R[:, [j, j + 1]] @ np.array([[c, -s], [s, c]])
    return R


def _kr_setup(m, K):
    N = m * m
    _, half, free = q._kr_phases(m, K)
    parts = kr_parity_eig(N, half, free)
    to_pos = lambda O, basis: half.conj()[:, None] * kr_embed(O.astype(np.complex128), basis, N)
    cell = 2.0 * math.pi / m
    pts = [((ix + 0.5) * cell, (ip + 0.5) * cell) for ix in range(0, m, 2) for ip in range(0, m, 2)]
    packets = q._kr_make_packet(m, np.array([p[0] for p in pts])[:, None], np.array([p[1] for p in pts])[:, None], np)
    return N, half, free, parts, to_pos, packets


@pytest.mark.parametrize("eps", [1e-9, 1e-7])
@pytest.mark.parametrize("K", [0.9, 1.5])
def test_kr_bounds_dominate_a_perturbation_of_every_eigenvector(eps, K):
    m = 12
    N, half, free, parts, to_pos, packets = _kr_setup(m, K)
    base = q._kr_long_time_cells(parts, to_pos, packets, m)
    rng = np.random.default_rng(3)
    pert = []
    for label, lam, O, res, basis in parts:
        Op = _givens(O, rng, eps)
        lam_p, res_p = spectral._rayleigh(KRParityBlock(N, half, free, basis, label), Op)
        pert.append((label, lam_p, Op, res_p, basis))
    r = q._kr_long_time_cells(pert, to_pos, packets, m)
    change = np.abs(r[0] - base[0]).sum(axis=1)
    assert change.min() > 0
    for k in (1, 2, 3):                     # combined, population-weighted (per packet), Cauchy-Schwarz
        assert np.all(change <= r[k] + base[k])
    assert np.all(r[1] <= r[3]) and np.median(r[2]) < r[3]


def test_kr_poincare_records_carry_their_own_bounds(tmp_path):
    """Every value of the exact infinite-time map carries its own bound; the run's bound is their maximum."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    out = tmp_path / "kr.json"
    root = Path(__file__).resolve().parent.parent
    subprocess.run([sys.executable, str(root / "quantum_physical_distance.py"), "--mode", "kr-poincare", "--m", "10",
                    "--k", "0.9", "--workers", "1", "--output-json", str(out)], check=True, cwd=tmp_path,
                   capture_output=True, text=True)
    data = json.loads(out.read_text())
    meta, recs = data["metadata"], data["records"]
    bounds = [r["eigvec_w1_error_bound"] for r in recs]
    assert len(recs) == 100 and all(0 < b <= r["eigvec_w1_error_bound_cauchy_schwarz"] for b, r in zip(bounds, recs))
    assert meta["eigvec_w1_error_bound"] == max(bounds)
    assert meta["eigvec_bound_terms"]["eta"] < 1e-12


def _spin_setup(n, k, eps_defect):
    states = q.build_spin_subspace(n, k)
    idx = {s: i for i, s in enumerate(states)}
    H = q.build_xxz_hamiltonian(states, n, eps_defect=eps_defect).tocsr()
    rows = np.array([idx[tuple(range(p, p + k))] for p in range(n - k + 1)])
    return H, rows


@pytest.mark.parametrize("eps", [1e-9, 1e-7])
@pytest.mark.parametrize("eps_defect", [0.0, 0.5])
def test_spin_bounds_dominate_a_perturbation_of_every_eigenvector(eps, eps_defect):
    """eps_defect = 0 has exactly degenerate levels (merged groups), 0.5 has none."""
    H, rows = _spin_setup(10, 4, eps_defect)
    e, V, res = dense_hermitian_eig(H)
    H_norm = float(np.max(np.asarray(abs(H).sum(axis=1)).ravel()))
    base = q._basis_state_long_time(e, V, res, H_norm, rows)
    Vp = _givens(V, np.random.default_rng(5), eps)
    res_p = np.linalg.norm(H @ Vp - Vp * e[None, :], axis=0)
    r = q._basis_state_long_time(e, Vp, res_p, H_norm, rows)
    change = np.abs(r[0] - base[0]).sum(axis=0)
    assert change.min() > 0
    if eps_defect == 0.0:
        assert base[4]["merged_groups"] > 0
    for k in (1, 2, 3):
        assert np.all(change <= r[k] + base[k])
    assert np.all(r[1] <= r[3])


@pytest.mark.parametrize("periodic", [False, True])
def test_orthonormal_basis_residuals_cover_a_non_orthonormal_basis(periodic):
    """Groups of 2-3 computed vectors that are not orthonormal (random errors, and exact eigenvectors mixed by a
    non-orthogonal matrix): the residual of the orthonormalized basis X (X^H X)^(-1/2) with respect to the same
    values stays below the inflated residuals (gamma r + 0.51 eta spread), for real values and for phases."""
    rng = np.random.default_rng(7)
    n = 30
    worst = 0.0
    for trial in range(300):
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        vals = np.sort(rng.uniform(-1, 1, n)) if not periodic else np.sort(rng.uniform(-math.pi, math.pi, n))
        k = 2 + trial % 2
        g = np.arange(10, 10 + k)
        vals[g] = vals[10] + rng.uniform(0, 10.0 ** rng.uniform(-8, -1), k)
        lam = np.exp(1j * vals) if periodic else vals
        A = (Q * lam[None, :]) @ Q.conj().T
        size = 10.0 ** rng.uniform(-9, -3)
        if trial % 3 == 0:
            X = Q[:, g] + size * (rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k)))
        else:
            X = Q[:, g] @ (np.eye(k) + size * rng.standard_normal((k, k)))
        R = A @ X - X * lam[None, g]
        G = X.conj().T @ X
        eta = float(np.linalg.norm(G - np.eye(k), 2))
        w, U = np.linalg.eigh(G)
        Y = X @ (U * w ** -0.5) @ U.conj().T                     # X (X^H X)^(-1/2)
        r_y = float(np.linalg.norm(A @ Y - Y * lam[None, g], 2))
        res = np.zeros(n)
        res[g] = np.linalg.norm(R, axis=0)
        bound = math.sqrt(np.sum(orthonormal_basis_residuals(vals, res, [g], eta, periodic)[g] ** 2))
        assert r_y <= bound * (1 + 1e-9) + 1e-15
        worst = max(worst, r_y / bound)
    assert worst > 0.3                                     # the check is not trivially loose


def test_scan_state_bounds_reduce_to_the_exact_forms_without_defect():
    T, A2 = np.array([0.1, 0.2]), np.array([1.0, 1.0])
    a, b = scan_state_bounds(T, A2, 0.04, 0.0)
    assert np.allclose(a, 2 * T + 0.04) and math.isclose(b, 2 * 0.2)
