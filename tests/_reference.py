"""Reference implementations with full eigenvector matrices (direct forms of what the engines stream); tests only."""

import numpy as np


def _long_time_cell_distribution(amps: np.ndarray, coeffs: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Cell distributions of the infinite-time average rho_inf = sum_g P_g |psi0><psi0| P_g (P_g: eigenspace
    projectors, so coherences inside degenerate eigenspaces are kept).
    amps: <cell|E_n> (cells x D); coeffs: <E_n|psi0> (D x n_states). Returns cells x n_states."""
    singles = np.array([g[0] for g in groups if len(g) == 1], dtype=np.int64)
    out = (np.abs(amps[:, singles]) ** 2) @ (np.abs(coeffs[singles]) ** 2)
    for g in groups:
        if len(g) > 1:
            out += np.abs(amps[:, g] @ coeffs[g]) ** 2
    return out


def _matlab_smooth(y: np.ndarray, span: int) -> np.ndarray:
    """MATLAB smooth(y, span): centred moving average, even span reduced by one, window shrinking at the ends."""
    span = span if span % 2 == 1 else span - 1
    half = (span - 1) // 2
    csum = np.concatenate([[0.0], np.cumsum(y)])
    out = np.empty(len(y))
    for i in range(len(y)):
        k = min(half, i, len(y) - 1 - i)
        out[i] = (csum[i + k + 1] - csum[i - k]) / (2 * k + 1)
    return out


def _ergodic_reference(amps: np.ndarray, envelope: np.ndarray, groups: list[np.ndarray], span: int) -> np.ndarray:
    """Cell distribution of the ergodic reference: the eigenstate envelope smoothed over the eigen-index (the
    authors' MATLAB smooth), weighting |<cell|E_n>|^2.

    Smoothing level by level splits weight between the vectors of a degenerate eigenspace in a way that depends on
    the arbitrary basis inside it (about 1e-3 in l1 at L = 5). Averaging the envelope, and the smoothed weights,
    over each degenerate group gives sum_g s_g <c|P_g|c>, which depends on the eigenspace projectors only; for
    non-degenerate levels it is the authors' definition unchanged.
    """
    env = envelope.copy()
    multi = [g for g in groups if len(g) > 1]
    for g in multi:
        env[g] = env[g].mean()
    smoothed = _matlab_smooth(env, span)
    for g in multi:
        smoothed[g] = smoothed[g].mean()
    return (np.abs(amps) ** 2) @ smoothed
