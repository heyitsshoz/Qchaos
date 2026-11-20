"""qpd.propagation: time evolution psi -> exp(-i H dt) psi with a stated error bound.

ChebyshevPropagator (Tal-Ezer and Kosloff 1984) for a Hermitian sparse H, on numpy or cupy arrays.

Why the error is bounded
  1. Spectral enclosure. By Gershgorin's theorem every eigenvalue of H lies in [lo, hi] with
     lo = min_i (h_ii - R_i), hi = max_i (h_ii + R_i), R_i = sum_{j != i} |h_ij|. With b = (hi + lo)/2 and
     a = (hi - lo)/2 the matrix H' = (H - b)/a has its spectrum in [-1, 1].
  2. Expansion. For y in [-1, 1], exp(-i x y) = J_0(x) + 2 sum_{k>=1} (-i)^k J_k(x) T_k(y) (Jacobi-Anger), so
     exp(-i H dt) = exp(-i b dt) [J_0(x) + 2 sum_k (-i)^k J_k(x) T_k(H')] with x = a dt.
  3. Truncation. |T_k(y)| <= 1 on [-1, 1], so keeping k < K costs at most 2 sum_{k>=K} |J_k(x)| in operator
     norm, and |J_k(x)| <= (x/2)^k / k! (DLMF 10.14.4) bounds that tail by
     2 (x/2)^K / K! / (1 - x / (2 (K + 1))). K is the smallest order whose bound is <= tol.
  4. Accumulation. exp(-i H t) is unitary, so per-step errors do not grow; after n steps the state error is at
     most n * tol (truncation) plus rounding. Rounding of the three-term recurrence is measured a posteriori by
     `reversibility_error` (evolve forward, then backward, compare with the start).
  Consequence for distances: if ||psi~ - psi|| <= e for unit vectors, the cell distributions differ by at most 2e
  in l1 (sum | |a|^2 - |b|^2 | <= ||a - b|| ||a| + |b||), so a W1 value moves by at most diameter * (e1 + e2).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import jv


def gershgorin_interval(H, xp=np) -> tuple[float, float]:
    """[lo, hi] containing every eigenvalue of the Hermitian sparse matrix H (scipy, or cupyx for xp = cupy:
    CuPy refuses implicit device-to-host copies, so the row sums stay in xp)."""
    H = H.tocsr()
    diag = xp.real(H.diagonal())
    radius = xp.asarray(abs(H).sum(axis=1)).ravel() - xp.abs(diag)
    return float(xp.min(diag - radius)), float(xp.max(diag + radius))


def chebyshev_terms(x: float, tol: float) -> tuple[int, float]:
    """Smallest K with 2 (x/2)^K / K! / (1 - x/(2(K+1))) <= tol, and that bound (rigorous tail bound)."""
    if x <= 0.0:
        return 1, 0.0
    K = max(1, int(math.ceil(x / 2.0)))
    while True:
        ratio = (x / 2.0) / (K + 1)
        if ratio < 1.0:
            log_bound = math.log(2.0) + K * math.log(x / 2.0) - math.lgamma(K + 1) - math.log1p(-ratio)
            if log_bound <= math.log(tol):
                return K, math.exp(log_bound)
        K += 1


class ChebyshevPropagator:
    """psi -> exp(-i H dt) psi with truncation error <= `bound` per step (module docstring).

    H: Hermitian sparse matrix (scipy, or cupyx for xp = cupy); dt: the fixed step; tol: per-step bound target.
    """

    def __init__(self, H, dt: float, tol: float = 1e-14, xp=np, interval: tuple[float, float] | None = None):
        lo, hi = interval if interval is not None else gershgorin_interval(H, xp)
        self.H = H
        self.xp = xp
        self.tol = tol
        self.dt = float(dt)
        self.b = 0.5 * (hi + lo)
        self.a = max(0.5 * (hi - lo), 1e-300)
        x = self.a * abs(self.dt)
        self.K, self.bound = chebyshev_terms(x, tol)
        k = np.arange(self.K)
        coef = 2.0 * (-1j * np.sign(self.dt)) ** k * jv(k, x)       # dt < 0 runs backwards: J_k(-x) = (-1)^k J_k(x)
        coef[0] = jv(0, x)
        self.coef = coef * np.exp(-1j * self.b * self.dt)
        self.steps_taken = 0

    def _apply_scaled(self, v):
        return (self.H @ v - self.b * v) / self.a

    def step(self, psi):
        v_prev = psi
        v = self._apply_scaled(psi)
        out = self.coef[0] * v_prev + self.coef[1] * v if self.K > 1 else self.coef[0] * v_prev
        for k in range(2, self.K):
            v_prev, v = v, 2.0 * self._apply_scaled(v) - v_prev
            out = out + self.coef[k] * v
        self.steps_taken += 1
        return out

    @property
    def error_bound(self) -> float:
        """Truncation bound accumulated over all steps taken so far."""
        return self.steps_taken * self.bound

    def reversibility_error(self, psi, steps: int = 1) -> float:
        """||exp(+i H n dt) exp(-i H n dt) psi - psi|| / ||psi||: measured round-off (twice the error, roughly)."""
        interval = (self.b - self.a, self.b + self.a)
        fwd = ChebyshevPropagator(self.H, self.dt, self.tol, self.xp, interval)
        back = ChebyshevPropagator(self.H, -self.dt, self.tol, self.xp, interval)
        v = psi
        for _ in range(steps):
            v = fwd.step(v)
        for _ in range(steps):
            v = back.step(v)
        xp = self.xp
        return float(xp.linalg.norm(v - psi) / xp.linalg.norm(psi))
