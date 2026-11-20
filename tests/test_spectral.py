"""Checks of qpd.spectral against plain dense eigendecompositions and known structure."""

import math
import os

import numpy as np
import pytest
from scipy.linalg import eigh, schur

import quantum_physical_distance as q
from _reference import _matlab_smooth
from qpd.spectral import (KRParityBlock, _eigh, _evd_workspace, _sector_bases, bh_sector_blocks, bh_symmetric_eig,
                          cross_sector_splittings, degenerate_groups, eigh_driver, kr_embed, kr_parity_bases,
                          kr_parity_eig, numpy_lapack_ilp64, orthonormality_defect, pairing_radius, sin_theta_bounds,
                          smoothing_l1_norm)


def _bh(L):
    model = q.MatrixFreeBoseHubbard(L, 2.0, q.ArrayBackend("numpy"))
    phys = np.flatnonzero(model.mask.ravel())
    N = model.N
    n1, n2 = np.unravel_index(phys, (N + 1, N + 1))
    return model.sparse_hamiltonian()[phys][:, phys].tocsr(), np.stack([n1, n2, N - n1 - n2]), N


# ----------------------------------------------------------------------------------------------------------------
# Kicked rotor
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("m", [4, 6, 10])
def test_kr_phases_are_exactly_reduced(m):
    N = m * m
    kick, half, free = q._kr_phases(m, 1.3)
    j = np.arange(N)
    assert np.array_equal(free, free[(-j) % N])                                  # f_-j = f_j exactly (N even)
    naive = np.exp(-1j * math.pi * j.astype(float) ** 2 / N)                     # accurate at small N
    assert np.max(np.abs(free - naive)) <= 1e-13
    assert np.max(np.abs(half ** 2 - kick)) <= 1e-14
    assert np.max(np.abs(kick - np.exp(-1j * (1.3 * N / (2 * math.pi)) * np.cos(2 * math.pi * j / N)))) <= 1e-12


@pytest.mark.parametrize("m,paper", [(4, False), (6, True), (8, False)])
def test_kr_parity_block_formula_and_fft_apply(m, paper):
    """The entry formula of a parity block and its FFT application both equal P^T Us P of the dense operator."""
    N = m * m
    U = q._kr_floquet_matrix(m, 1.1, paper_conventions=paper)
    _, h, free = q._kr_phases(m, 1.1)
    Us = (h.conj()[:, None] * U * h[None, :]) if paper else (h[:, None] * U * h.conj()[None, :])
    assert np.max(np.abs(Us - Us.T)) <= 1e-13                                     # time reversal
    for basis in kr_parity_bases(N):
        i, p, w, wq = basis
        P = np.zeros((N, i.size))
        P[i, np.arange(i.size)] += w
        P[p, np.arange(i.size)] += wq
        assert np.allclose(P.T @ P, np.eye(i.size), atol=1e-15)
        M = P.T @ Us @ P
        blk = KRParityBlock(N, h, free, basis, "b")
        ph = np.exp(-0.37j)
        assert np.max(np.abs(blk.dense(ph, "imag") - (ph * M).imag)) <= 1e-13
        assert np.max(np.abs(blk.dense(ph, "real") - (ph * M).real)) <= 1e-13
        V = np.random.default_rng(m).standard_normal((i.size, 4))
        assert np.max(np.abs(blk.apply(V) - M @ V)) <= 1e-13
        assert np.allclose(kr_embed(V, basis, N), P @ V, atol=1e-15)


@pytest.mark.parametrize("m", [4, 6, 8, 10, 5, 7])
@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("K", [0.3, 1.5])
def test_kr_floquet_eigs_match_schur(m, paper, K):
    U = q._kr_floquet_matrix(m, K, paper_conventions=paper)
    lam, Z, res, method, sectors = q._kr_floquet_eigs(m, K, paper_conventions=paper)
    N = m * m
    assert method.startswith("parity blocks" if N % 2 == 0 else "complex Schur")
    assert np.allclose(Z.conj().T @ Z, np.eye(N), atol=1e-12)                 # unitary eigenvector matrix
    assert np.max(np.linalg.norm(U @ Z - Z * lam[None, :], axis=0)) <= 1e-12  # eigenpairs of U itself
    assert np.allclose(np.abs(lam), 1.0, atol=1e-13)
    ref = np.sort(np.angle(np.diag(schur(U, output="complex")[0])))
    assert np.max(np.abs(np.sort(np.angle(lam)) - ref)) <= 1e-12
    if N % 2 == 0:                                                              # parity of every eigenvector
        neg = (-np.arange(N)) % N
        par = np.real(np.einsum("ij,ij->j", Z.conj(), Z[neg]))
        assert np.allclose(par, np.where(sectors == "even", 1.0, -1.0), atol=1e-12)


@pytest.mark.parametrize("m", [24, 32])
def test_kr_split_method_keeps_residuals_at_rounding_level(m):
    """The fold of a single real symmetric function of M mixes mirror-image eigenvalues (residual 1.5e-11 at
    m = 32 with eigh(Re M + g Im M)); splitting the half circles first leaves about u / |sin(t - phi)| for the
    quasienergy nearest a cut, a few n u at most here."""
    N = m * m
    _, h, free = q._kr_phases(m, 1.5)
    trace = []
    parts = kr_parity_eig(N, h, free, trace=trace)
    assert max(p[3].max() for p in parts) <= 1e-12
    for _, lam, O, _, _ in parts:
        assert np.max(np.abs(O.T @ O - np.eye(O.shape[1]))) <= 1e-12
    assert [t["block"] for t in trace] == ["even", "odd"] and all(t["accepted"] for t in trace)
    assert all(t["limit"] == 64 * t["n"] * np.finfo(float).eps / 2 for t in trace)


def test_kr_split_angle_selection(monkeypatch):
    """Control flow of the split angles, with the residuals scaled by hand: a rejected angle is followed by the
    next; if none passes, the best one is recomputed and kept below max_residual, and an error is raised above."""
    import qpd.spectral as spectral
    m = 12
    _, h, free = q._kr_phases(m, 1.5)
    real = spectral._split_unitary_eig
    target = {}                                  # worst residual to report, in units of the block's default limit

    def scaled(block, phi, xp, lean):
        lam, O, res = real(block, phi, xp, lean)
        if phi in target:
            res = res / res.max() * target[phi] * 64 * block.n * np.finfo(float).eps / 2
        return lam, O, res

    monkeypatch.setattr(spectral, "_split_unitary_eig", scaled)
    a = spectral.KR_SPLIT_ANGLES
    target.update({a[0]: 3.0})                                 # first angle rejected, second accepted
    trace = []
    kr_parity_eig(m * m, h, free, trace=trace)
    assert [(t["split_angle"], t["accepted"]) for t in trace if t["block"] == "even"] == [(a[0], False), (a[1], True)]
    target.update({a[0]: 3.0, a[1]: 2.0, a[2]: 4.0})           # all rejected; the second is the best
    trace = []
    parts = kr_parity_eig(m * m, h, free, trace=trace)
    even = [t for t in trace if t["block"] == "even"]
    assert [t["split_angle"] for t in even] == [a[0], a[1], a[2], a[1]] and even[-1]["accepted"]
    assert even[-1]["limit"] == 1e-8 and parts[0][3].max() == even[-1]["max_residual"]
    target.update({x: 1e-7 / (64 * 73 * np.finfo(float).eps / 2) for x in a})   # ~1e-7, above max_residual
    with pytest.raises(RuntimeError, match="exceeds"):
        kr_parity_eig(m * m, h, free)


def test_kr_poincare_output_records_the_split_angles(tmp_path):
    """The whole mode through the command line: the JSON must parse (the split-angle trace is part of it, and
    numpy scalars, which json cannot write, would cut the file short) and record one accepted angle per parity
    block."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    out = tmp_path / "kr.json"
    root = Path(__file__).resolve().parent.parent
    subprocess.run([sys.executable, str(root / "quantum_physical_distance.py"), "--mode", "kr-poincare", "--m", "8",
                    "--k", "0.9", "--workers", "1", "--output-json", str(out)], check=True, cwd=tmp_path,
                   capture_output=True, text=True)
    meta = json.loads(out.read_text())["metadata"]
    angles = meta["split_angles"]
    assert [a["block"] for a in angles] == ["even", "odd"] and all(a["accepted"] is True for a in angles)


def test_slice_progress_prints_about_twenty_lines(capsys):
    for n, most in ((53, 30), (3, 3), (400, 21)):
        for i in range(1, n + 1):
            q._slice_progress(i, n)
        lines = capsys.readouterr().out.splitlines()
        assert lines[-1].strip() == f"slice {n}/{n}" and 1 <= len(lines) <= most


# ----------------------------------------------------------------------------------------------------------------
# Bose-Hubbard
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("L", [2, 3, 4, 5, 6])
def test_bh_theta_basis(L):
    """E basis: orthonormal, Theta = S K invariant, and the sector block of the real H is real."""
    H, occ, N = _bh(L)
    A1, A2, BE = _sector_bases(occ)
    D = H.shape[0]
    assert A1.shape[1] + A2.shape[1] + 2 * BE.shape[1] == D
    B = BE.toarray()
    assert np.allclose(B.conj().T @ B, np.eye(B.shape[1]), atol=1e-14)
    key = occ[0] * (N + 1) + occ[1]
    order = np.argsort(key)
    s_idx = order[np.searchsorted(key[order], occ[1] * (N + 1) + occ[0])]
    theta_B = np.zeros_like(B)
    theta_B[s_idx] = B.conj()
    assert np.max(np.abs(theta_B - B)) <= 1e-15
    Hb = B.conj().T @ H.toarray() @ B
    assert np.max(np.abs(Hb.imag)) <= 1e-13 * max(1.0, np.abs(Hb).max())


@pytest.mark.parametrize("L", [2, 3, 4, 5, 6])
def test_bh_symmetric_eig_matches_dense(L):
    H, occ, N = _bh(L)
    E, V, res, labels = bh_symmetric_eig(H, occ)
    D = H.shape[0]
    E_ref, V_ref = eigh(H.toarray())
    assert np.allclose(E, E_ref, rtol=0, atol=1e-11 * max(1, np.abs(E_ref).max()))
    assert np.allclose(V.T @ V, np.eye(D), atol=1e-12)
    assert res.max() <= 1e-10
    assert set(labels) <= {"A1", "A2", "E"} and (labels == "E").sum() % 2 == 0
    # Eigenspace projectors: two valid decompositions agree within the Davis-Kahan bound
    # ||P - P_ref|| <= (||R|| + ||R_ref||) / gap, gap = distance of the group to the rest of the spectrum.
    res_ref = np.linalg.norm(H @ V_ref - V_ref * E_ref[None, :], axis=0)
    for g in degenerate_groups(E, 1e-9):
        gr = np.flatnonzero(np.abs(E_ref - E[g[0]]) <= 1e-9)
        assert gr.size == g.size
        others = np.setdiff1d(np.arange(D), gr)
        gap = np.min(np.abs(E_ref[others] - E[g[0]])) if others.size else np.inf
        bound = (np.linalg.norm(res[g]) + np.linalg.norm(res_ref[gr])) / gap
        diff = np.linalg.norm(V[:, g] @ V[:, g].T - V_ref[:, gr] @ V_ref[:, gr].T, 2)
        assert diff <= bound + 1e-12
    # the symmetric solver's eigenvectors carry their symmetry exactly
    key = occ[0] * (N + 1) + occ[1]
    order = np.argsort(key)

    def perm_matrix(new):
        tgt = order[np.searchsorted(key[order], new[0] * (N + 1) + new[1])]
        P = np.zeros((D, D))
        P[tgt, np.arange(D)] = 1.0
        return P

    C, S = perm_matrix(occ[[2, 0, 1]]), perm_matrix(occ[[1, 0, 2]])
    a1, a2, e = labels == "A1", labels == "A2", labels == "E"
    assert np.max(np.abs(C @ V[:, a1] - V[:, a1])) <= 1e-13 and np.max(np.abs(S @ V[:, a1] - V[:, a1])) <= 1e-13
    assert np.max(np.abs(C @ V[:, a2] - V[:, a2])) <= 1e-13 and np.max(np.abs(S @ V[:, a2] + V[:, a2])) <= 1e-13
    Ve = V[:, e]
    for k in range(0, Ve.shape[1], 2):                 # E levels: each pair spans a C- and S-invariant plane
        pair = Ve[:, [k, k + 1]]
        if E[e][k] == E[e][k + 1]:
            for G in (C, S):
                assert np.linalg.norm(G @ pair - pair @ (pair.T @ G @ pair)) <= 1e-12


def test_bh_sector_blocks_are_real_symmetric_and_complete():
    H, occ, _ = _bh(6)
    blocks = bh_sector_blocks(H, occ)
    ev = []
    for label, B, Hb in blocks:
        assert not np.iscomplexobj(Hb.data)
        assert abs(Hb - Hb.T).max() == 0.0
        e = eigh(Hb.toarray(), eigvals_only=True)
        ev += [e, e] if label == "E" else [e]
    assert np.allclose(np.sort(np.concatenate(ev)), eigh(H.toarray(), eigvals_only=True), atol=1e-11)


# ----------------------------------------------------------------------------------------------------------------
# Degeneracies and bounds
# ----------------------------------------------------------------------------------------------------------------

def test_degenerate_groups_never_merge_sectors():
    vals = np.array([0.0, 1e-15, 2e-15, 1.0, 1.0 + 1e-13, 3.0])
    sec = np.array(["a", "b", "a", "a", "a", "b"])
    groups = sorted(sorted(g.tolist()) for g in degenerate_groups(vals, 1e-12, sectors=sec))
    assert groups == [[0, 2], [1], [3, 4], [5]]
    assert sorted(sorted(g.tolist()) for g in degenerate_groups(vals, 1e-12)) == [[0, 1, 2], [3, 4], [5]]


def test_degenerate_groups_periodic_wrap():
    vals = np.array([-math.pi + 1e-12, 0.5, math.pi - 1e-12, 0.5 + 1e-13])
    groups = sorted(sorted(g.tolist()) for g in degenerate_groups(vals, 1e-10, periodic=True))
    assert groups == [[0, 2], [1, 3]]


def test_cross_sector_splittings():
    vals = np.array([0.0, 5e-15, 1.0, 1.0 + 3e-9, 2.0, 2.0 + 1e-13])
    sec = np.array([0, 1, 0, 1, 0, 0])
    c = cross_sector_splittings(vals, sec)
    assert c["<1e-14"] == 1 and c["<1e-08"] == 1 and sum(c.values()) == 2


def test_sin_theta_bound_dominates_known_rotations():
    """Eigenvectors of a diagonal matrix are exact, so rotating pairs of them gives known angles."""
    rng = np.random.default_rng(3)
    e = np.sort(rng.uniform(-5, 5, 60))
    e[11] = e[10] + 1e-7                                # a close pair
    A = np.diag(e)
    for ang in (1e-9, 1e-6, 1e-3, 0.3):
        R = np.eye(60)
        c, s = math.cos(ang), math.sin(ang)
        R[np.ix_([10, 11], [10, 11])] = [[c, -s], [s, c]]
        R[np.ix_([30, 31], [30, 31])] = [[c, -s], [s, c]]
        mu = np.einsum("ij,ij->j", R, A @ R)
        res = np.linalg.norm(A @ R - R * mu, axis=0)
        b = sin_theta_bounds(mu, res, [np.array([k]) for k in range(60)])
        for k in (10, 11, 30, 31):
            assert b[k] >= math.sin(ang) * (1 - 1e-12)
        # merged close pair: its 2-d space is exact. While the other residuals are small (they shift the true
        # neighbours by up to ||R||_F, so a large rotation elsewhere rightly weakens every gap) the bound says so.
        if ang <= 1e-3:
            groups = [np.array([k]) for k in range(60) if k not in (10, 11)] + [np.array([10, 11])]
            assert sin_theta_bounds(mu, res, groups)[-1] <= 1e-4 * ang + 1e-14


@pytest.mark.parametrize("span", [1, 2, 7, 14, 141])
def test_smoothing_l1_norm_is_the_operator_norm_bound(span):
    n = 400
    I = np.eye(n)
    S = np.column_stack([_matlab_smooth(I[:, j], span) for j in range(n)])
    assert np.abs(S).sum(axis=0).max() <= smoothing_l1_norm(span) + 1e-12


def test_sin_theta_bound_holds_for_random_perturbations_of_exact_eigenvectors():
    """Random orthogonal perturbations of the exact eigenvectors of clustered diagonal matrices. The Weyl shift of
    the neighbours by ||R||_F is needed: without it this search finds about 1% of cases that violate the bound."""
    from scipy.linalg import expm
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(1500):
        n = 6
        e = np.sort(rng.choice([0.0, 0.01, 0.02, 1.0, 1.01, 2.0], n, replace=False) + rng.uniform(0, 1e-3, n))
        S = rng.standard_normal((n, n))
        Q = expm((S - S.T) * rng.uniform(0.001, 0.3))
        mu = np.einsum("ij,ij->j", Q, e[:, None] * Q)
        res = np.linalg.norm(e[:, None] * Q - Q * mu, axis=0)
        order = np.argsort(mu)
        mu, res, Q = mu[order], res[order], Q[:, order]
        if len(set(np.argmax(Q ** 2, axis=0))) < n:      # pairing with the true eigenvectors ambiguous
            continue
        checked += 1
        true = np.sqrt(np.maximum(0.0, 1.0 - np.max(Q ** 2, axis=0)))
        assert np.all(sin_theta_bounds(mu, res, [np.array([k]) for k in range(n)]) >= true * (1 - 1e-12))
    assert checked > 1000


# ----------------------------------------------------------------------------------------------------------------
# Dense eigensolver routes and pairing radii
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_evd_workspace_formula_is_lapacks_own_and_the_driver_leaves_where_it_overflows(dtype):
    """The workspace formula of eigh_driver equals what LAPACK itself computes (workspace queries: nothing is
    allocated) wherever SciPy's LAPACK integers hold it. One size later LAPACK's own answer is far too small (the
    routine then writes past its workspace), and eigh_driver leaves SciPy's divide and conquer exactly there."""
    from scipy.linalg import get_lapack_funcs
    cplx = dtype is np.complex128
    query = get_lapack_funcs("heevd_lwork" if cplx else "syevd_lwork", dtype=dtype)
    size = lambda n: int(query(n, compute_v=1, lower=1)[2 if cplx else 0].real)    # zheevd: rwork; dsyevd: work
    imax = np.iinfo(query.int_dtype).max
    last = max(n for n in range(1, 2 ** 17) if _evd_workspace(n, cplx) <= imax)      # largest size that fits
    for n in (64, 1000, 4097, last):
        assert size(n) == _evd_workspace(n, cplx)
    if imax == np.iinfo(np.int32).max:                                               # SciPy's wheels
        assert size(last + 1) < _evd_workspace(last + 1, cplx) // 100
    assert eigh_driver(last, dtype) == "evd"
    import qpd.spectral as sp
    big = "evd64" if (not cplx and sp._ilp64_dsyevd() is not None) else ("evd64np" if numpy_lapack_ilp64() else "evr")
    assert eigh_driver(last + 1, dtype) == big
    assert eigh_driver(100, dtype, lean=True) == "evr"


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_every_eigh_route_gives_the_same_eigenpairs(dtype, monkeypatch):
    import qpd.spectral as sp
    rng = np.random.default_rng(3)
    A = rng.standard_normal((150, 150)) + (1j * rng.standard_normal((150, 150)) if dtype is np.complex128 else 0)
    A = 0.5 * (A + A.conj().T)
    ref = eigh(A, eigvals_only=True)
    scale = np.abs(ref).max()
    routes = ("evd", "evd64np", "evr") + (("evd64",) if dtype is np.float64 and sp._ilp64_dsyevd() else ())
    for route in routes:
        monkeypatch.setattr(sp, "eigh_driver", lambda n, dt=np.float64, lean=False, r=route: r)
        for order in ("C", "F"):
            B = np.array(A, order=order)
            e, V = sp._eigh(B, overwrite=True)
            assert np.abs(e - ref).max() <= 1e-12 * scale
            assert np.linalg.norm(A @ V - V * e[None, :]) <= 1e-11 * scale
            assert orthonormality_defect(V) <= 1e-11
            if route == "evd64":
                assert np.shares_memory(V, B)                       # in place: no copy of A


@pytest.mark.parametrize("order", ["C", "F"])
def test_the_in_place_64bit_route_reads_the_same_triangle_as_scipy(order, monkeypatch):
    """A matrix whose two triangles differ: every route must read the lower one, as SciPy and NumPy do (the
    kicked-rotor blocks are symmetric only up to the last bit)."""
    import qpd.spectral as sp
    if sp._ilp64_dsyevd() is None:
        pytest.skip("no 64-bit-integer LAPACK bundled with NumPy here")
    rng = np.random.default_rng(8)
    A = np.tril(rng.standard_normal((90, 90))) + np.triu(5.0 * rng.standard_normal((90, 90)), 1)
    lower = eigh(A, lower=True, eigvals_only=True)
    assert np.abs(lower - eigh(A, lower=False, eigvals_only=True)).max() > 1.0       # the two triangles differ
    monkeypatch.setattr(sp, "eigh_driver", lambda n, dt=np.float64, lean=False: "evd64")
    e, _ = sp._eigh(np.array(A, order=order), overwrite=True)
    assert np.abs(e - lower).max() <= 1e-12 * np.abs(lower).max()


def test_orthonormality_defect_matches_the_direct_computation():
    rng = np.random.default_rng(4)
    for dtype in (np.float64, np.complex128):
        X = np.linalg.qr(rng.standard_normal((300, 200)))[0].astype(dtype)
        X = X @ (np.eye(200) + 1e-6 * rng.standard_normal((200, 200)))
        direct = np.linalg.norm(X.conj().T @ X - np.eye(200))
        for block in (1, 7, 64, 1024):
            assert abs(orthonormality_defect(X, block) - direct) <= 1e-12 * direct


def _pairs_in_order(theta, lam, r):
    """True if the sorted theta pair one to one, in order, with eigenvalues lam (sorted), each within r (greedy:
    every theta takes the lowest free eigenvalue not below theta - r)."""
    j = 0
    for t in np.sort(theta):
        while j < lam.size and lam[j] < t - r:
            j += 1
        if j == lam.size or lam[j] > t + r:
            return False
        j += 1
    return True


def test_pairing_radius_covers_the_eigenvalue_errors_of_vectors_that_are_not_orthonormal():
    """Eigenvectors perturbed by up to 1e-3 (no longer orthonormal) with their Rayleigh values: the Frobenius radius
    of the complete set bounds the Hoffman-Wielandt pairing, and the 2-norm radius of a subset bounds a one-to-one
    pairing in sorted order (Kahan)."""
    rng = np.random.default_rng(6)
    n = 80
    A = rng.standard_normal((n, n))
    A = 0.5 * (A + A.T)
    lam, V = np.linalg.eigh(A)
    a_norm = float(np.abs(lam).max())
    for size in (1e-9, 1e-6, 1e-3):
        X = V @ (np.eye(n) + size * rng.standard_normal((n, n)))
        X /= np.linalg.norm(X, axis=0)
        theta = np.einsum("ij,ij->j", X, A @ X)
        R = A @ X - X * theta[None, :]
        radius = pairing_radius(np.linalg.norm(R), orthonormality_defect(X), a_norm, float(np.abs(theta).max()))
        assert math.sqrt(np.sum((np.sort(theta) - lam) ** 2)) <= radius
        for cols in (np.arange(10), np.arange(30, 37), rng.choice(n, 12, replace=False)):
            Xs, ts = X[:, cols], theta[cols]
            eta = float(np.abs(np.linalg.eigvalsh(Xs.T @ Xs - np.eye(cols.size))).max())
            r2 = pairing_radius(np.linalg.norm(R[:, cols], 2), eta, a_norm, float(np.abs(ts).max()))
            assert _pairs_in_order(ts, lam, r2)


@pytest.mark.skipif("QPD_LARGE_EIGH" not in os.environ, reason="cluster check: QPD_LARGE_EIGH=n needs about 6 n^2 x 8 bytes")
@pytest.mark.parametrize("lean", [False, True])
def test_dense_eigh_above_the_32bit_workspace_limit(lean):
    """A dense symmetric eigendecomposition with n above SciPy's 32-bit divide and conquer
    limit, by _eigh's own route (64-bit divide and conquer, or MRRR for lean=True), checked on a sample of columns."""
    n = int(os.environ["QPD_LARGE_EIGH"])
    rng = np.random.default_rng(11)
    A = rng.standard_normal((n, n))
    A = A + A.T                                          # kept intact: overwrite=False below
    route = eigh_driver(n, A.dtype, lean)
    assert lean or eigh_driver(n) != "evd", f"QPD_LARGE_EIGH = {n} is not above SciPy's 32-bit limit"
    assert route == "evr" if lean else route in ("evd64", "evd64np")
    e, V = _eigh(A, overwrite=False, lean=lean)
    cols = np.sort(rng.choice(n, 64, replace=False))
    scale = float(np.abs(e).max())
    res = float(np.linalg.norm(A @ V[:, cols] - V[:, cols] * e[None, cols], axis=0).max()) / scale
    G = V[:, cols].T @ V
    G[np.arange(cols.size), cols] -= 1.0
    orth = float(np.abs(G).max())
    print(f"\nn = {n}, route {route}: largest residual / ||A|| {res:.1e}, orthogonality {orth:.1e}")
    assert np.all(np.diff(e) >= 0) and res <= 1e-11 and orth <= 1e-9
