"""Shared model code for the Fig. 5 check of Z. Wang, Y. Wang and B. Wu, Phys. Rev. E 103, 042209 (2021).

The conventions are those of kickedRotor/kickedRotorStatXP.py and kickedRotor/qkr.py in
github.com/wzdlc1996/PhysicalDistance (read, not imported):
  * N = m^2 momentum states, hbar = 2 pi / N;
  * Floquet operator in the momentum basis as their blc() sum over momentum images |l| <= L (free evolution,
    then the kick);
  * m^2 packets gaus(q, p) of width 2 pi / m on the grid (q, p) = (x, y) 2 pi / m, not periodised in q;
  * distribution index n placed at (n // m, n % m) 2 pi / m (their xpGrid), per-component torus distance (their
    disMat), target the uniform distribution.
"""
import math

import numpy as np
import scipy.linalg as sla
import scipy.special as sp
from scipy.sparse.csgraph import connected_components

TOL = 1e-6          # qkr.tol: levels with |lam_i conj(lam_j) - 1| <= TOL form a degenerate group


def truncations(K):
    """Image orders of the Bessel sum: as committed in 2020, and as corrected in commit c828da9."""
    return int(3 * K / math.pi), max(1, int(3 * K / math.pi))


def floquet_bessel(m, K, L):
    """Their blc() summed over l = -L..L: U[i, j] = sum_l (-i)^(j-i+lN) J_(j-i+lN)(K/hbar) exp(-i j^2 hbar / 2)."""
    N = m * m
    hbar = 2 * np.pi / N
    n = np.arange(N)
    U = np.zeros((N, N), complex)
    for l in range(-L, L + 1):
        k = n[None, :] + l * N - n[:, None]
        U += ((-1j) ** k) * sp.jv(k, K / hbar)
    return U * np.exp(-1j * n ** 2 * hbar / 2)[None, :]


def floquet_exact(m, K):
    """The torus Floquet operator (kick after free evolution) built with a DFT, for comparison."""
    N = m * m
    hbar = 2 * np.pi / N
    n = np.arange(N)
    x = 2 * np.pi * n / N
    F = np.exp(-1j * np.outer(n, x))
    kick = (F * np.exp(-1j * (K / hbar) * np.cos(x))[None, :]) @ F.conj().T / N
    return kick * np.exp(-1j * n ** 2 * hbar / 2)[None, :]


def packets(m):
    """Their gaus(q, p) on the scan grid siz = m: scan points (q, p) and unit momentum-basis vectors (rows).
    Like theirs, the Gaussian is not periodised in q: the packets within about two cells of q = 0 are cut at the
    edge of [0, 2 pi), and the one at q = 0 is half a Gaussian."""
    N = m * m
    hbar = 2 * np.pi / N
    qax = np.arange(N) * 2 * np.pi / N
    sig = 2 * np.pi / m
    pts = [(x * 2 * np.pi / m, y * 2 * np.pi / m) for x in range(m) for y in range(m)]
    Psi = np.array([np.exp(-(qax - q) ** 2 / (4 * sig ** 2) + 1j * (qax - q) * p / hbar) for q, p in pts])
    Phi = np.fft.fft(Psi, axis=1)
    return np.array(pts), Phi / np.linalg.norm(Phi, axis=1, keepdims=True)


def degenerate(lam, tol=TOL):
    D = np.abs(lam[:, None] * lam.conj()[None, :] - 1) <= tol
    np.fill_diagonal(D, True)
    return D


def groups_of(lam, tol=TOL):
    """Connected groups of levels closer than tol (lists of indices, singletons included)."""
    _, lab = connected_components(degenerate(lam, tol), directed=False)
    return [np.flatnonzero(lab == g) for g in range(lab.max() + 1)]


def einsum_average(Phi, lam, V, tol=TOL):
    """qkr.longTimeAvg as of commit c828da9:
    np.einsum("ij,kj,ji,ka,aj->ai", V, Delta, V^H, psiE, psiE^H) with psiE = V^H psi, i.e.
    res[a, i] = sum_j |V_ij|^2 conj(c_ja) sum_k Delta_kj c_ka. Returned complex, one row per packet."""
    D = degenerate(lam, tol).astype(float)
    C = V.conj().T @ Phi.T
    return (np.abs(V) ** 2 @ (C.conj() * (D.T @ C))).T


def chao_indic_input(res):
    """What chaoIndic hands to the transport: real part, clipped at zero, renormalised."""
    P = np.maximum(np.real(res), 0.0)
    return P / P.sum(axis=1, keepdims=True)


def orthonormalise_groups(V, groups):
    """QR inside every group of more than one level."""
    Q = V.copy()
    for idx in groups:
        if idx.size > 1:
            Q[:, idx], _ = np.linalg.qr(V[:, idx])
    return Q


def to_cells(m, A):
    """Momentum amplitudes (N x k) -> Planck-cell amplitudes, index X*m + P (their phi2Ph before |.|^2)."""
    B = np.fft.fft(A.reshape(m, m, -1), axis=1) / math.sqrt(m)
    return B.transpose(1, 0, 2).reshape(m * m, -1)


def projector_average(m, Phi, V, groups, cells=False):
    """Diagonal of sum_G P_G rho P_G for every packet, with V orthonormal inside each group (momentum basis, or
    Planck cells with cells=True)."""
    C = V.conj().T @ Phi.T
    Vb = to_cells(m, V) if cells else V
    single = [g for g in groups if g.size == 1]
    out = np.zeros((C.shape[1], Vb.shape[0]))
    if single:
        s = np.concatenate(single)
        out += (np.abs(Vb[:, s]) ** 2 @ (np.abs(C[s]) ** 2)).T
    for g in groups:
        if g.size > 1:
            out += (np.abs(Vb[:, g] @ C[g]) ** 2).T
    return out


def parity_bases(N):
    """Orthonormal bases of the even and odd sectors of n -> -n (mod N), as columns."""
    e, o = [], []
    for k in range(N):
        j = (-k) % N
        if j == k:
            v = np.zeros(N); v[k] = 1.0; e.append(v)
        elif k < j:
            v = np.zeros(N); v[k] = v[j] = 1 / math.sqrt(2); e.append(v)
            w = np.zeros(N); w[k] = 1 / math.sqrt(2); w[j] = -1 / math.sqrt(2); o.append(w)
    return np.array(e).T, np.array(o).T


def parity_eigensystem(U):
    """Eigenpairs of U from the two parity sectors, each by a complex Schur decomposition (orthonormal vectors).
    Returns eigenvalues, eigenvectors (columns, momentum basis), sector label (0 even, 1 odd) and diagnostics."""
    N = U.shape[0]
    Be, Bo = parity_bases(N)
    lams, vecs, labels = [], [], []
    diag = {"parity_leak": float(np.abs(Be.T @ U @ Bo).max()), "schur_offdiagonal": 0.0,
            "smallest_spacing_within_a_sector": math.inf}
    for s, B in enumerate((Be, Bo)):
        T, Z = sla.schur(B.T @ U @ B, output="complex")
        diag["schur_offdiagonal"] = max(diag["schur_offdiagonal"], float(np.abs(np.triu(T, 1)).max()))
        lam = np.diag(T)
        ang = np.sort(np.angle(lam))
        gap = np.min(np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]])))
        diag["smallest_spacing_within_a_sector"] = min(diag["smallest_spacing_within_a_sector"], float(gap))
        lams.append(lam); vecs.append(B @ Z); labels.append(np.full(lam.size, s))
    V = np.hstack(vecs)
    diag["orthonormality"] = float(np.abs(V.conj().T @ V - np.eye(N)).max())
    return np.concatenate(lams), V, np.concatenate(labels), diag


def torus_cost(m):
    """disMat: per-component torus distance between grid points (i, j) = index i*m + j, spacing 2 pi / m."""
    g = np.arange(m)
    d = np.abs(g[:, None] - g[None, :])
    d = np.minimum(d, m - d) * (2 * np.pi / m)
    return np.sqrt(d[:, None, :, None] ** 2 + d[None, :, None, :] ** 2).reshape(m * m, m * m)


def upsilon(P, m):
    """W1 of every row of P to the uniform distribution on the m x m torus grid.

    Uses the certified exact solver qpd.transport.grid_w1 of the Qchaos repository when it is importable
    (it needs numba), otherwise POT's network simplex (ot.emd2), which is exact up to rounding but gives no
    interval. Returns the values, the solver used and the largest relative interval width (None for POT)."""
    out = np.empty(len(P))
    try:
        from qpd.transport import grid_w1
    except ImportError:
        grid_w1 = None
    if grid_w1 is not None:
        s = 2 * np.pi / m
        target = np.full((m, m), 1.0 / (m * m))
        width = 0.0
        for a, p in enumerate(P):
            r = grid_w1(np.ascontiguousarray(p).reshape(m, m), target, (m, m), (s, s), (True, True))
            if not r["converged"]:
                raise RuntimeError(f"transport for packet {a} did not converge")
            out[a] = r["value"]
            width = max(width, (r["upper"] - r["lower"]) / max(r["value"], 1e-300))
        return out, "qpd.transport.grid_w1 (certified interval)", width
    import ot
    cost = torus_cost(m)
    target = np.full(m * m, 1.0 / (m * m))
    for a, p in enumerate(P):
        out[a] = ot.emd2(np.ascontiguousarray(p), target, cost, numItermax=10_000_000)
    return out, "POT ot.emd2 (network simplex)", None


def summary(v):
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def fmt(v):
    return f"[{v.min():.4f}, {v.max():.4f}] median {np.median(v):.4f}"
