"""qpd.slicing: eigenpairs of real symmetric sparse matrices inside energy intervals (spectrum slicing).

Each interval is solved by shift-invert Lanczos (ARPACK through scipy.sparse.linalg.eigsh) at its centre, with a
sparse LU of H - sigma (SuperLU, fill-reducing ordering of A + A^T) whose solves get one step of iterative
refinement (refined_solver). Memory per interval is O(nnz(LU) + n k), not O(n^2), and intervals are independent,
so they run in parallel.

Why the eigenpairs used are all the eigenpairs (certificate)
  1. The vectors are checked against H itself. By Kahan's theorem (W. Kahan, "Inclusion theorems for clusters of
     eigenvalues of Hermitian matrices", technical report, University of Toronto, 1967) k orthonormal vectors V
     and any symmetric M with R = H V - V M have k eigenvalues of H, counted with
     multiplicity, within ||R||_2 of the eigenvalues of M, one to one in sorted order. Here M = diag(values); V is
     orthonormal up to rounding, so the radius is ||R||_2 + ||V^T V - I||_2 (||H|| + max |value|)
     (qpd.spectral.pairing_radius), both 2-norms evaluated exactly from k x k matrices. The interval fails if the
     radius exceeds the limit the caller needs (qpd.longtime: a quarter of the degeneracy tolerance tau).
  2. ARPACK returns the k eigenvalues nearest sigma; if the farthest is further from sigma than both ends of the
     interval (with margin), the interval is covered. A miss inside would need ARPACK to skip a nearer eigenvalue.
  3. That is excluded by counting, not assumed: intervals own disjoint ranges between cuts that sit in gaps far
     wider than the radius, so the eigenvalues they own are distinct eigenvalues of H, and the owned counts of every
     sector must add up to its dimension (qpd.longtime). Margin levels outside the owned range are compared with the
     levels the neighbouring interval owns there: same count, same values within the sum of the two radii.
  Inertia counts (Sylvester, from an LDL^T taken in SuperLU's symmetric mode) are used only to plan the intervals.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import identity
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from .spectral import _eigh, pairing_radius


def gershgorin(H) -> tuple[float, float]:
    d = H.diagonal()
    r = np.asarray(abs(H).sum(axis=1)).ravel() - np.abs(d)
    return float(np.min(d - r)), float(np.max(d + r))


def inertia_count(H, x: float, tries: int = 4) -> int:
    """Number of eigenvalues of H below x, from the signs of D in P (H - x) P^T = L D L^T (SuperLU, symmetric mode,
    diagonal pivots only). Planning only: without pivoting the factorization carries no stability guarantee."""
    n = H.shape[0]
    scale = max(1.0, abs(x))
    for t in range(tries):
        xs = x + t * 1e-9 * scale
        lu = splu((H - xs * identity(n, format="csc")).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options=dict(SymmetricMode=True))
        if np.array_equal(lu.perm_r, lu.perm_c):
            return int(np.sum(lu.U.diagonal() < 0))
    raise RuntimeError("no symmetric LDL^T factorization found for the inertia count")


class CountingFunction:
    """Piecewise-linear counting function N(x) of one block from inertia counts on a grid (planning only)."""

    def __init__(self, H, points: int = 33):
        self.lo, self.hi = gershgorin(H)
        pad = 1e-9 * max(1.0, abs(self.lo), abs(self.hi))
        self.x = np.linspace(self.lo - pad, self.hi + pad, points)
        n = H.shape[0]
        self.N = np.array([0] + [inertia_count(H, float(v)) for v in self.x[1:-1]] + [n], dtype=float)
        self.N = np.maximum.accumulate(self.N)

    def __call__(self, x):
        return np.interp(x, self.x, self.N)

    def density(self, x):
        k = np.clip(np.searchsorted(self.x, x) - 1, 0, self.x.size - 2)
        return (self.N[k + 1] - self.N[k]) / (self.x[k + 1] - self.x[k])


def refined_solver(M):
    """x -> M^-1 x by SuperLU with one step of iterative refinement (solve, residual with M, solve the correction).
    Plain SuperLU solves of these indefinite shifted blocks can lose much more than rounding (observed at L = 20:
    every Lanczos vector of one interval had residual ~2e-10 in H, wherever it lay relative to the shift, which did not
    sit near an eigenvalue); one refinement step brought them to ~4e-13 for 50% more time."""
    lu = splu(M, permc_spec="MMD_AT_PLUS_A")

    def solve(b):
        x = lu.solve(b)
        return x + lu.solve(b - M @ x)
    return solve


def kahan_radius(H, values: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(residual norms, pairing radius, ||V^T V - I||_2) of computed eigenpairs of the symmetric H (module
    docstring, step 1). Both 2-norms come from k x k symmetric matrices: ||R||_2^2 = lambda_max(R^T R)."""
    if values.size == 0:
        return np.zeros(0), 0.0, 0.0
    R = H @ V - V * values[None, :]
    r2 = math.sqrt(max(float(np.linalg.eigvalsh(R.T @ R)[-1]), 0.0))
    eta = float(np.abs(np.linalg.eigvalsh(V.T @ V - np.eye(values.size))).max())
    h_norm = max(abs(x) for x in gershgorin(H))
    return np.linalg.norm(R, axis=0), pairing_radius(r2, eta, h_norm, float(np.abs(values).max())), eta


def interval_eigh(H, lo: float, hi: float, k_guess: int, radius_limit: float, dense_below: int = 3000,
                  seed: int = 0, max_tries: int = 6):
    """All eigenpairs of the real symmetric sparse H with lo <= lam < hi (see the module docstring for what is
    certified where). Returns (values ascending, vectors n x k (Fortran order), residual norms, pairing radius)."""
    n = H.shape[0]
    if n <= dense_below or k_guess >= n // 2 or not (np.isfinite(lo) or np.isfinite(hi)):
        # ARPACK cannot return more than n - 2 eigenpairs, and for a large share of the spectrum dense is cheaper
        e, v = _eigh(H.toarray(), overwrite=True)
    else:
        lo_f = lo if np.isfinite(lo) else gershgorin(H)[0] - 1.0
        hi_f = hi if np.isfinite(hi) else gershgorin(H)[1] + 1.0
        sigma = 0.5 * (lo_f + hi_f)
        half = 0.5 * (hi_f - lo_f)
        op = LinearOperator((n, n), matvec=refined_solver((H - sigma * identity(n, format="csc")).tocsc()),
                            dtype=np.float64)
        v0 = np.random.default_rng(seed).standard_normal(n)
        k = max(1, min(int(k_guess), n - 2))
        for _ in range(max_tries):
            e, v = eigsh(H, k=k, sigma=sigma, which="LM", OPinv=op, v0=v0, ncv=min(n - 1, max(2 * k + 1, 20)), tol=0)
            order = np.argsort(e)
            e, v = e[order], v[:, order]
            reach = float(np.max(np.abs(e - sigma)))
            if reach > half * (1.0 + 1e-9) + radius_limit or k >= n - 2:
                break
            k = min(n - 2, int(math.ceil(1.6 * k)) + 8)
        else:
            raise RuntimeError(f"interval [{lo}, {hi}) not covered after {max_tries} enlargements (k = {k})")
        # Rayleigh-Ritz with H itself in the Lanczos space: exact Rayleigh values, best vectors in that space
        Q, _ = np.linalg.qr(v)
        w, R = np.linalg.eigh(Q.T @ (H @ Q))
        e, v = w, Q @ R
    sel = (e >= lo) & (e < hi)
    e, v = e[sel], np.asarray(v[:, sel], order="F")
    res, radius, eta = kahan_radius(H, e, v)
    if radius > radius_limit or eta > 1e-10:
        raise RuntimeError(f"interval [{lo}, {hi}): pairing radius {radius:.1e} (limit {radius_limit:.1e}), largest "
                           f"residual {res.max():.1e}, orthogonality {eta:.1e}")
    return e, v, res, radius
