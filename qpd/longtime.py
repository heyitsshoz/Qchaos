"""qpd.longtime: infinite-time cell distributions streamed from symmetry-sector eigenpairs, interval by interval.

No D x D matrix is formed: eigenvectors are used in sector coordinates, a batch at a time, and only the cell
distributions are accumulated. The same code runs with dense sector eigendecompositions (DenseProvider) and with
spectrum slicing (qpd.slicing.SlicedProvider).

Entries. Every sector eigenpair (value, coordinates v) is a level; the full vector is z = B v. For a paired sector
(the Bose-Hubbard E irrep) z stands for the exactly degenerate pair z, conj z: two entries of one eigenspace (the
same span as the two real vectors sqrt2 Re z, sqrt2 Im z). Sorted by value (stable; sectors in the order given,
conjugate partners after the first members) the entries are the D levels the authors' formulas index.

Groups (qpd.spectral). Default: inside each sector, chains of levels closer than tau; a paired level with its
partner. With merge_tol: chains of entries of any sectors closer than merge_tol (the authors' 1e-6).
tau = max(1e-10 ||H||, numerical resolution) is one definition shared by all engines (dense and sliced give the
same groups); it is at least twice the pairing radius of the solver used (qpd.spectral: Hoffman-Wielandt for a
dense sector, Kahan for a slicing interval, both with the measured orthonormality defect), so levels it separates
are certainly distinct. Order clusters: entries of any sectors closer than tau have a sorted order set by rounding;
the envelope and the ergodic weights are averaged over each such run, so the moving average does not depend on
it (for non-degenerate levels it is the authors' smoothing unchanged).

Intervals. The spectrum is cut into intervals processed independently. An interval owns the entries between two
cuts and receives margin entries beyond them. A cut sits in the middle of the widest gap between merged levels
inside a search window around its nominal position. Neighbouring intervals hold the same levels there (computed
independently, equal up to rounding) and so place the same cut: every entry is owned once and no group is split
(the orchestrator checks both). Margins of at least half a smoothing span make the moving average of the
envelope (MATLAB smooth) exact for owned entries.

Per interval: coefficients c = <entry|state> for scan and envelope states; envelope weights env_e = sum_env |c_e|^2
/ M_env (normalized states and a complete set of entries give a total of exactly M_env); the basis-invariant
ergodic weights s (group average, smooth, group average); cell amplitudes a = <cell|entry>; then
p_inf += sum_g |sum_{e in g} a_e c_e|^2 and p_erg += sum_e s_e |a_e|^2.

Error bounds from the eigenvector errors (_eigvec_bounds; l1 norms over the cells, which are part of an orthonormal
basis). eta >= ||X^H X - I||_2 for the computed vectors X of every block in an interval (measured for dense
sectors; at most 1e-10 for slicing intervals, which qpd.slicing rejects otherwise), gamma = (1 - eta)^(-1/2).
P_g is the true eigenprojector of a level group g (one sector's chain of levels closer than tau), P~_g the
projector on span X_g, Pi_g = X_g X_g^H what the code applies (||Pi_g - P~_g|| <= eta). b_g >= sin Theta between
P~_g and P_g: Davis-Kahan (qpd.spectral.sin_theta_bounds) with the residuals scaled by gamma plus 0.51 eta times
the spread of the group's values, which bounds the residual of an orthonormal basis of span X_g. An E level sits
in two conjugate sectors with the same b_g. A group G of entries (a level group with its E partners; with
merge_tol, a merge of level groups of any sectors) has c_Gk = sum of b_g over its level groups in sector k,
beta_G = max_k c_Gk, S = max_k sum_G c_Gk^2 (owned groups), theta = max b_g. Sectors are exact invariant
subspaces: psi = sum_k psi_k with sum_k |psi_k|^2 = 1, so ||(P_G - P~_G) psi|| <= (sum_k c_Gk^2 |psi_k|^2)^(1/2)
<= beta_G, and sum_G of its square is <= S.

Scan state psi: sum_cells |p - p~| <= sum_G ||(P_G - Pi_G) psi|| (||P_G psi|| + ||Pi_G psi||). With
a_G = ||X_G^H psi|| (the computed coefficients), ||P~_G psi|| <= gamma a_G, ||Pi_G psi|| <= (1 + eta) gamma a_G and
||(P~_G - Pi_G) psi|| <= eta gamma a_G, the sum is at most
  (a) 2 (1 + eta) gamma sum_G beta_G a_G + S + eta (2 + eta) gamma^2 sum_G a_G^2      (each group on its own), or
  (b) 2 (1 + 1.5 eta) sqrt(S) + 2.1 eta                                                (Cauchy-Schwarz over groups).
(a) weights every group by the state's own computed population in it; (b) needs the computed vectors of a
sector to be one orthonormal basis up to eta, which holds for dense sectors only (slicing intervals are computed
independently). Dense runs use the smaller of the two for each state, slicing runs (a).

Ergodic weights. env~ (envelope populations, averaged over order clusters) is smoothed (matrix W, MATLAB
windows) and averaged over clusters again: s~. Per group, |env_G - env~_G| <= delta_G = mean over the envelope
states of beta_G (2 gamma a_G + beta_G) + eta / (1 - eta) a_G^2. The cluster averages and the smoothing give
||s - s~||_1 <= Q = sum_G w_G delta_G, w_G the mean over G's cluster of the column sums of W: 1 except within a
smoothing span of the ends of the spectrum, where they reach smoothing_l1_norm. Every interval adds, for each
group it uses (margins included, with its own vectors and bounds there), the column sums over its own outputs,
so Q also covers slicing, where neighbours compute their margins independently. With F = 2 sum over owned entries
of s~_e b_g(e):
  (a) sum_cells |p_erg - p~_erg| <= F + eta sum s~ + (1 + 2 theta + 2 eta) Q, and, dense only,
  (b) c (2 theta + 2 (1 + 3 eta) sqrt(S) + 3 eta), c = smoothing_l1_norm (every column sum at most c).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.sparse import csr_matrix

from .spectral import (_eigh, _to_numpy, degenerate_groups, eigh_driver, orthonormality_defect, pairing_radius,
                       sin_theta_bounds, smoothing_l1_norm)


@dataclass
class SectorBlock:
    label: str
    basis: Any            # sparse, full space x sector (complex for a paired sector)
    H: Any                # real symmetric sparse sector block
    paired: bool = False


class DenseProvider:
    """All eigenpairs of every sector block by dense LAPACK (kept, in sector coordinates: sum_s n_s^2 reals).
    lean: one flag for all blocks or one per block (qpd.spectral.eigh_driver)."""

    def __init__(self, blocks: list[SectorBlock], xp=np, lean=False):
        self.blocks = blocks
        leans = list(lean) if isinstance(lean, (list, tuple)) else [lean] * len(blocks)
        nb = len(blocks)
        self.values, self.vectors, self.residuals = [None] * nb, [None] * nb, [None] * nb
        self.drivers, self.defects, self.radius = [None] * nb, [None] * nb, [None] * nb
        self.norm_bound = block_norm_bound(blocks)
        for i in sorted(range(nb), key=lambda j: -blocks[j].H.shape[0]):           # largest first: lower peak
            b = blocks[i]
            self.drivers[i] = eigh_driver(b.H.shape[0], np.float64, leans[i]) if xp is np else "cusolver"
            e, v = (_to_numpy(x) for x in _eigh(xp.asarray(b.H.toarray()), xp, overwrite=True, lean=leans[i]))
            v = np.asarray(v, order="F")
            r = np.empty(e.size)
            for s in range(0, e.size, 2048):
                c = slice(s, s + 2048)
                r[c] = np.linalg.norm(b.H @ v[:, c] - v[:, c] * e[None, c], axis=0)
            self.values[i], self.vectors[i], self.residuals[i] = e, v, r
            self.defects[i] = orthonormality_defect(v)
            # Hoffman-Wielandt over the whole sector (qpd.spectral)
            self.radius[i] = pairing_radius(math.sqrt(math.fsum(r ** 2)), self.defects[i], self.norm_bound,
                                            float(np.abs(e).max()) if e.size else 0.0)
        self.resolution = [2.0 * f + 1e-15 for f in self.radius]

    def eigenpairs(self, k: int, lo: float, hi: float):
        e = self.values[k]
        a, b = np.searchsorted(e, lo, "left"), np.searchsorted(e, hi, "left")
        return e[a:b], self.vectors[k][:, a:b], self.residuals[k][a:b]

    def merged_values(self) -> np.ndarray:
        return np.sort(np.concatenate([np.repeat(e, 2) if b.paired else e
                                       for e, b in zip(self.values, self.blocks)]), kind="stable")


def block_norm_bound(blocks: list[SectorBlock]) -> float:
    """Gershgorin bound on ||H|| over all sector blocks (the same for every engine)."""
    out = 1.0
    for b in blocks:
        d = b.H.diagonal()
        r = np.asarray(abs(b.H).sum(axis=1)).ravel() - np.abs(d)
        out = max(out, float(np.max(np.abs(d) + r)))
    return out


def _runs(values_sorted: np.ndarray, tol: float):
    """Start and end (exclusive) of the runs of sorted values whose consecutive gaps are < tol."""
    brk = np.flatnonzero(np.diff(values_sorted) > tol) + 1           # the split rule of degenerate_groups
    starts = np.r_[0, brk]
    ends = np.r_[brk, values_sorted.size]
    return starts, ends


def orthonormal_basis_residuals(values: np.ndarray, residuals: np.ndarray, groups: list, eta: float,
                                periodic: bool = False) -> np.ndarray:
    """Residual bounds that hold for an orthonormal basis of each group's computed span (module docstring): gamma
    times the computed residuals, plus 0.51 eta times the spread of the group's values for groups of several
    levels. The spread is the largest pairwise distance: |lam - lam'| for real values, the chord
    |e^{ia} - e^{ib}| for phases (periodic). For a group on an arc shorter than pi every value lies within half
    the largest chord of the chord's midpoint, which is what the 0.51 eta term needs."""
    gam = 1.0 / math.sqrt(1.0 - eta)
    out = gam * np.asarray(residuals, np.float64)
    values = np.asarray(values, np.float64)
    for g in groups:
        if g.size > 1:
            v = values[g]
            if periodic:
                spread = float(np.max(2.0 * np.abs(np.sin(0.5 * (v[:, None] - v[None, :])))))
            else:
                spread = float(v.max() - v.min())
            out[g] += 0.51 * eta * spread
    return out


def scan_state_bounds(T: np.ndarray, A2: np.ndarray, S: float, eta: float) -> tuple[np.ndarray, float]:
    """The two l1 bounds of the module docstring for scan states, from T = sum_G beta_G a_G and A2 = sum_G a_G^2
    (one entry per state) and S: (a) per state, and (b), the Cauchy-Schwarz form, which needs the computed vectors
    of each sector to be one orthonormal basis up to eta."""
    gam = 1.0 / math.sqrt(1.0 - eta)
    a = 2.0 * (1.0 + eta) * gam * np.asarray(T) + S + eta * (2.0 + eta) * gam ** 2 * np.asarray(A2)
    b = 2.0 * (1.0 + 1.5 * eta) * math.sqrt(S) + 2.1 * eta
    return a, b


def matlab_smooth(y: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Centred moving averages with half-widths k (k_i <= i and <= len - 1 - i)."""
    csum = np.concatenate([[0.0], np.cumsum(y)])
    i = np.arange(y.size)
    return (csum[i + k + 1] - csum[i - k]) / (2 * k + 1)


def smoothing_column_sums(outputs: np.ndarray, half_widths: np.ndarray, n: int) -> np.ndarray:
    """For every input j < n, sum over the given outputs i of the weight 1 / (2 k_i + 1) that the moving average
    of output i (window [i - k_i, i + k_i], inside [0, n)) gives to input j: the l1 norm of column j restricted to
    those outputs. Negative rounding residue of the running sum is set to zero."""
    outputs = np.asarray(outputs, np.int64)
    k = np.asarray(half_widths, np.int64)
    diff = np.zeros(n + 1)
    np.add.at(diff, outputs - k, 1.0 / (2 * k + 1))
    np.add.at(diff, outputs + k + 1, -1.0 / (2 * k + 1))
    return np.maximum(np.cumsum(diff)[:n], 0.0)


def _widest_gap_cut(values_sorted: np.ndarray, window: tuple) -> float:
    lo, hi = window
    sel = np.flatnonzero((values_sorted >= lo) & (values_sorted <= hi))
    if sel.size < 2:
        raise RuntimeError(f"cut window ({lo}, {hi}) holds fewer than two levels")
    v = values_sorted[sel]
    k = int(np.argmax(np.diff(v)))                     # first widest gap (ties: lowest)
    return 0.5 * (v[k] + v[k + 1])


def plan_dense_intervals(values_sorted: np.ndarray, per_interval: int, half_span: int, window: int = 32):
    """Intervals over a fully known merged spectrum: [(lo_ext, hi_ext, lo_window or None, hi_window or None)].
    Nominal cuts at equal entry counts; each cut is searched within +-w entries (w below half the spacing, so the
    windows of neighbouring cuts are disjoint and the cuts are ordered); extended ranges reach half a smoothing
    span plus slack beyond the farthest possible cut. A range reaching an end of the spectrum is open there."""
    D = values_sorted.size
    n_int = max(1, int(round(D / max(per_interval, 1))))
    while n_int > 1 and D // n_int < 2 * (4 + 1):
        n_int -= 1
    if n_int == 1:
        return [(-np.inf, np.inf, None, None)]
    ranks = [int(round(i * D / n_int)) for i in range(1, n_int)]
    w = max(1, min(window, (D // n_int) // 2 - 1))
    win = [(values_sorted[r - w], values_sorted[r + w]) for r in ranks]
    ext = half_span + w + 8
    out = []
    for i in range(n_int):
        lo_r = ranks[i - 1] - ext if i > 0 else -1
        hi_r = ranks[i] + ext if i < n_int - 1 else D
        lo = values_sorted[lo_r] if lo_r > 0 else -np.inf
        hi = np.nextafter(values_sorted[hi_r], np.inf) if hi_r < D - 1 else np.inf
        out.append((lo, hi, win[i - 1] if i > 0 else None, win[i] if i < n_int - 1 else None))
    return out


def process_interval(blocks: list[SectorBlock], pairs: list, ext: tuple, cut_windows: tuple, states: np.ndarray,
                     n_scan: int, n_env_total: float, cell_fn: Callable, smooth_span: int | None,
                     tau: float, radius: list, merge_tol: float | None, batch: int = 256,
                     eta: float = 0.0) -> dict:
    """Contributions of one interval (module docstring). pairs[k] = (values, coordinates, residuals) of sector k for
    all its eigenvalues inside ext = [lo, hi); radius[k] its pairing radius (qpd.spectral). states = [scan |
    envelope] columns in the full space. eta >= ||X^H X - I||_2 of the computed vectors (error bounds)."""
    lo_ext, hi_ext = ext
    bottom, top = not np.isfinite(lo_ext), not np.isfinite(hi_ext)
    # ---- entries, sorted; first[k][l] / second[k][l]: entry of level l of sector k (and of its conjugate)
    parts = []
    for k, (b, (e, _, _)) in enumerate(zip(blocks, pairs)):
        for mem in ((0, 1) if b.paired else (0,)):
            parts.append((e, np.full(e.size, k), np.arange(e.size), np.full(e.size, mem)))
    val, sec, lev, mem = (np.concatenate([p[i] for p in parts]) for i in range(4))
    order = np.argsort(val, kind="stable")
    val, sec, lev, mem = val[order], sec[order], lev[order], mem[order]
    n_ent = val.size
    first = [np.empty(p[0].size, np.int64) for p in pairs]
    second = [np.empty(p[0].size, np.int64) for p in pairs]
    for t in range(2):
        sel = np.flatnonzero(mem == t)
        for k in range(len(blocks)):
            sk = sel[sec[sel] == k]
            (first if t == 0 else second)[k][lev[sk]] = sk
    cut_lo = -np.inf if cut_windows[0] is None else _widest_gap_cut(val, cut_windows[0])
    cut_hi = np.inf if cut_windows[1] is None else _widest_gap_cut(val, cut_windows[1])
    owned = (val >= cut_lo) & (val < cut_hi)
    # ---- groups (entry indices into the sorted list)
    if merge_tol is None:
        groups = []
        for k, (b, (e, _, _)) in enumerate(zip(blocks, pairs)):
            for g in degenerate_groups(e, tau):
                members = [first[k][g]] + ([second[k][g]] if b.paired else [])
                groups.append(np.sort(np.concatenate(members)))
    else:
        groups = degenerate_groups(val, merge_tol)
    # order clusters: runs of sorted entries closer than tau (any sectors). Inside one the sorted order is set by
    # rounding, so the moving average is made independent of it (averages before and after smoothing); they
    # contain every group, whose members are closer than tau (or than merge_tol, then the groups are used).
    clusters = groups if merge_tol is not None and merge_tol >= tau else \
        [np.arange(a, b) for a, b in zip(*_runs(val, tau))]
    natural = [2 if blocks[sec[g[0]]].paired else 1 for g in groups]
    g_owned = np.array([owned[g].all() for g in groups], dtype=bool)
    if any(owned[g].any() and not owned[g].all() for g in groups):
        raise RuntimeError("a degenerate group straddles an interval cut")
    # every group that an owned entry or its smoothing window touches must lie inside the computed range
    span = 0 if smooth_span is None else (smooth_span if smooth_span % 2 == 1 else smooth_span - 1)
    half = max((span - 1) // 2, 0)
    own_idx = np.flatnonzero(owned)
    if own_idx.size:
        reach = np.zeros(n_ent, bool)
        reach[max(own_idx[0] - half, 0):min(own_idx[-1] + half, n_ent - 1) + 1] = True
        edge = np.zeros(n_ent, bool)
        if not bottom:
            edge[0] = True
        if not top:
            edge[-1] = True
        for g in list(groups) + [c for c in clusters if c.size > 1]:
            if reach[g].any() and edge[g].any():
                raise RuntimeError("interval margin too small: a used group reaches the edge of the computed range")
    # ---- coefficients of every entry with every state
    M = states.shape[1]
    C = np.empty((n_ent, M), np.complex128)
    for k, (b, (e, V, _)) in enumerate(zip(blocks, pairs)):
        for s in range(0, e.size, batch):
            U = b.basis @ V[:, s:s + batch]
            C[first[k][s:s + batch]] = U.conj().T @ states
            if b.paired:
                C[second[k][s:s + batch]] = U.T @ states              # <conj z|psi> = z^T psi
    # ---- ergodic weights
    s_w = None
    if smooth_span is not None and M > n_scan:
        env = np.sum(np.abs(C[:, n_scan:]) ** 2, axis=1) / n_env_total
        multi = [g for g in clusters if g.size > 1]
        for g in multi:
            env[g] = env[g].mean()
        t = np.arange(n_ent)
        kk = np.full(n_ent, half)
        if bottom:
            kk = np.minimum(kk, t)
        if top:
            kk = np.minimum(kk, n_ent - 1 - t)
        if np.any(owned & ((t - kk < 0) | (t + kk > n_ent - 1))):
            raise RuntimeError("interval margin shorter than half the smoothing span")
        s_w = matlab_smooth(env, np.minimum(kk, np.minimum(t, n_ent - 1 - t)))
        for g in multi:
            s_w[g] = s_w[g].mean()
    # ---- cell amplitudes and accumulation over the owned groups
    p_inf, p_erg = None, None

    def add(pi, pe):
        nonlocal p_inf, p_erg
        p_inf = pi if p_inf is None else p_inf + pi
        if pe is not None:
            p_erg = pe if p_erg is None else p_erg + pe

    simple = [[] for _ in blocks]
    special = []
    for i, g in enumerate(groups):
        if not g_owned[i]:
            continue
        if g.size == natural[i] and np.all(sec[g] == sec[g[0]]) and np.all(lev[g] == lev[g[0]]):
            simple[sec[g[0]]].append(lev[g[0]])
        else:
            special.append(g)
    for k, (b, (e, V, _)) in enumerate(zip(blocks, pairs)):
        lv = np.sort(np.array(simple[k], dtype=np.int64))
        for s in range(0, lv.size, batch):
            ls = lv[s:s + batch]
            U = b.basis @ V[:, ls]
            A = cell_fn(U)
            Cz = C[first[k][ls], :n_scan]
            if not b.paired:
                pa = np.abs(A) ** 2
                add(pa @ (np.abs(Cz) ** 2), None if s_w is None else pa @ s_w[first[k][ls]])
            else:
                Ab = cell_fn(U.conj())
                Cb = C[second[k][ls], :n_scan]
                pi = (np.abs(A) ** 2) @ (np.abs(Cz) ** 2) + (np.abs(Ab) ** 2) @ (np.abs(Cb) ** 2)
                pi += 2.0 * np.real((A * Ab.conj()) @ (Cz * Cb.conj()))
                add(pi, None if s_w is None else (np.abs(A) ** 2 + np.abs(Ab) ** 2) @ s_w[first[k][ls]])
    for g in special:
        cols = []
        for t in g:
            z = blocks[sec[t]].basis @ pairs[sec[t]][1][:, [lev[t]]]
            cols.append(z.conj() if mem[t] == 1 else z)
        A = cell_fn(np.hstack(cols))
        add(np.abs(A @ C[g, :n_scan]) ** 2, None if s_w is None else (np.abs(A) ** 2) @ s_w[g])
    # ---- eigenvector error bounds (module docstring): b_g of every level group in the computed range
    gam = 1.0 / math.sqrt(1.0 - eta)
    lg_id = np.empty(n_ent, np.int64)                    # level group of every entry (E partners share it)
    lg_b, lg_sec = [], []
    for k, (b, (e, V, r)) in enumerate(zip(blocks, pairs)):
        if e.size == 0:
            continue
        lv_groups = degenerate_groups(e, tau)
        r_on = orthonormal_basis_residuals(e, r, lv_groups, eta)     # of an orthonormal basis of span X_g
        sinb = sin_theta_bounds(e, r_on, lv_groups, r_global={0: radius[k]}, edges=(lo_ext, hi_ext))
        for g, bg in zip(lv_groups, sinb):
            lg_id[first[k][g]] = len(lg_b)
            if b.paired:
                lg_id[second[k][g]] = len(lg_b)
            lg_b.append(float(bg))
            lg_sec.append(k)
    lg_b, lg_sec = np.asarray(lg_b, np.float64), np.asarray(lg_sec, np.int64)
    b_ent = lg_b[lg_id]
    s2 = np.zeros(len(blocks))
    beta = np.empty(len(groups))
    for i, g in enumerate(groups):
        ids = np.unique(lg_id[g])
        c_k = np.bincount(lg_sec[ids], weights=lg_b[ids], minlength=len(blocks))
        beta[i] = c_k.max()
        if g_owned[i]:
            s2 += c_k ** 2
    theta = float(b_ent[owned].max()) if owned.any() else 0.0
    # per scan state: sum over owned groups of beta_G a_G and of a_G^2; per group: envelope populations
    gid = np.empty(n_ent, np.int64)
    for i, g in enumerate(groups):
        gid[g] = i
    ind = csr_matrix((np.ones(n_ent), (gid, np.arange(n_ent))), shape=(len(groups), n_ent))
    own_g = g_owned.astype(np.float64)
    T, A2 = np.zeros(n_scan), np.zeros(n_scan)
    m1, m2 = np.zeros(len(groups)), np.zeros(len(groups))
    for c0 in range(0, M, 64):
        c1 = min(c0 + 64, M)
        pop = np.asarray(ind @ (np.abs(C[:, c0:c1]) ** 2))         # |X_G^H psi|^2, groups x states
        if c0 < n_scan:
            ps = pop[:, :min(c1, n_scan) - c0]
            T[c0:c0 + ps.shape[1]] = (beta * own_g) @ np.sqrt(ps)
            A2[c0:c0 + ps.shape[1]] = own_g @ ps
        if c1 > n_scan:
            pe = pop[:, max(n_scan - c0, 0):]
            m1 += np.sqrt(pe).sum(axis=1)
            m2 += pe.sum(axis=1)
    Q = F = s_sum = 0.0
    if s_w is not None:
        m1 /= n_env_total
        m2 /= n_env_total
        # column sums of the smoothing over this interval's own outputs, averaged over each order cluster as the
        # envelope is
        colsum = smoothing_column_sums(own_idx, kk[own_idx], n_ent)
        for c in clusters:
            if c.size > 1:
                colsum[c] = colsum[c].mean()
        w_g = colsum[[int(g[0]) for g in groups]]
        delta = beta * (2.0 * gam * m1 + beta) + eta / (1.0 - eta) * m2
        Q = float(np.dot(w_g, delta))
        F = 2.0 * float(np.dot(s_w[owned], b_ent[owned]))
        s_sum = float(s_w[owned].sum())
    merged = sum(1 for i, g in enumerate(groups) if g_owned[i] and g.size > natural[i])
    return {"p_inf": p_inf, "p_erg": p_erg, "owned": int(owned.sum()), "cuts": (cut_lo, cut_hi), "merged": merged,
            "s2": s2, "theta": theta, "T": T, "A2": A2, "Q": Q, "F": F, "s_sum": s_sum,
            "owned_values": val[owned], "owned_sectors": sec[owned]}


def _eigvec_bounds(parts: list[dict], n_scan: int, eta: float, smooth_span: int | None, ergodic: bool,
                   one_basis: bool) -> dict:
    """l1 error bounds of the scan distributions (one per state) and of the ergodic weights from the per-interval
    sums of process_interval (module docstring). one_basis: the computed vectors of each sector form one
    orthonormal basis up to eta (dense sectors), which also allows the Cauchy-Schwarz bounds (b)."""
    s2 = np.sum([p["s2"] for p in parts], axis=0)
    S = float(np.max(s2)) if np.size(s2) else 0.0
    theta = max((p["theta"] for p in parts), default=0.0)
    T = np.sum([p["T"] for p in parts], axis=0) if parts else np.zeros(n_scan)
    A2 = np.sum([p["A2"] for p in parts], axis=0) if parts else np.zeros(n_scan)
    scan_a, scan_b = scan_state_bounds(T, A2, S, eta)
    scan = np.minimum(scan_a, scan_b) if one_basis else scan_a
    out = {"eps_scan_states": scan, "eps_scan": float(scan.max()) if scan.size else 0.0, "S": S, "theta": theta,
           "eta": eta, "eps_scan_weighted_states": scan_a,
           "eps_scan_weighted_max": float(scan_a.max()) if scan_a.size else 0.0}
    if one_basis:
        out["eps_scan_cauchy_schwarz"] = scan_b
    if ergodic and smooth_span is not None:
        Q = math.fsum(p["Q"] for p in parts)
        F = math.fsum(p["F"] for p in parts)
        s_sum = math.fsum(p["s_sum"] for p in parts)
        erg_a = F + eta * s_sum + (1.0 + 2.0 * theta + 2.0 * eta) * Q
        out["eps_erg_weighted"] = erg_a
        if one_basis:
            erg_b = smoothing_l1_norm(smooth_span) * (2.0 * theta + 2.0 * (1.0 + 3.0 * eta) * math.sqrt(S) + 3.0 * eta)
            out["eps_erg_cauchy_schwarz"] = erg_b
            out["eps_erg"] = min(erg_a, erg_b)
        else:
            out["eps_erg"] = erg_a
    return out


def long_time_cells(blocks: list[SectorBlock], provider, cell_fn: Callable, scan: np.ndarray,
                    env: np.ndarray | None = None, smooth_span: int | None = None, merge_tol: float | None = None,
                    per_interval: int | None = None, batch: int = 256, tau: float | None = None) -> dict:
    """p_inf (cells x scan states) and p_erg (cells) over all intervals of a provider with every eigenpair known
    (DenseProvider). Returns a dict with p_inf, p_erg, the error bounds and diagnostics (module docstring)."""
    D = sum((2 if b.paired else 1) * b.H.shape[0] for b in blocks)
    states = scan if env is None else np.hstack([scan, env])
    n_scan = scan.shape[1]
    n_env = 0 if env is None else env.shape[1]
    half = 0 if smooth_span is None else (smooth_span - (smooth_span % 2 == 0) - 1) // 2
    if per_interval is None:
        per_interval = max(4096, int(2 ** 31 // max(16 * states.shape[1], 1)))
    if tau is None:
        tau = max(1e-10 * provider.norm_bound, max(provider.resolution))
    if tau < max(provider.resolution):
        raise ValueError(f"tau = {tau:.1e} is below the numerical resolution {max(provider.resolution):.1e}")
    plan = plan_dense_intervals(provider.merged_values(), per_interval, half)
    # ||X^H X - I||_F of each sector's computed vectors bounds the 2-norm for every subset of them
    eta = max([float(d) for d in getattr(provider, "defects", []) if d is not None] + [0.0])
    total = {"p_inf": None, "p_erg": None}
    owned, cuts, merged, vals, secs, parts, counts = 0, [], 0, [], [], [], []
    for lo, hi, wlo, whi in plan:
        pairs = [provider.eigenpairs(k, lo, hi) for k in range(len(blocks))]
        out = process_interval(blocks, pairs, (lo, hi), (wlo, whi), states, n_scan, float(n_env), cell_fn,
                               smooth_span, tau, provider.radius, merge_tol, batch, eta)
        for key in ("p_inf", "p_erg"):
            if out[key] is not None:
                total[key] = out[key] if total[key] is None else total[key] + out[key]
        owned += out["owned"]
        counts.append(out["owned"])
        cuts.append(out["cuts"])
        merged += out["merged"]
        parts.append(out)
        vals.append(out["owned_values"])
        secs.append(out["owned_sectors"])
    if owned != D:
        raise RuntimeError(f"intervals own {owned} entries, expected {D}")
    _check_end_intervals(counts, half)
    for (a, b), (c, d) in zip(cuts[:-1], cuts[1:]):
        if not math.isclose(b, c, rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError(f"neighbouring intervals placed different cuts: {b} vs {c}")
    bounds = _eigvec_bounds(parts, n_scan, eta, smooth_span, n_env > 0, one_basis=True)
    return {"p_inf": total["p_inf"], "p_erg": total["p_erg"] if smooth_span is not None else None,
            "merged_groups": merged, "tau": tau, "intervals": len(plan), "values": np.concatenate(vals),
            "sectors": np.concatenate(secs), **bounds}


def _check_end_intervals(owned_counts: list, half: int):
    """Smoothing windows shrink only within half a span of the ends of the spectrum, and an interval that does not
    reach an end gives all its outputs full windows: the end intervals must own at least half a span."""
    if len(owned_counts) > 1 and min(owned_counts[0], owned_counts[-1]) < half:
        raise RuntimeError(f"an end interval owns {min(owned_counts[0], owned_counts[-1])} entries, fewer than half "
                           f"the smoothing span ({half}): raise per_interval")


# ----------------------------------------------------------------------------------------------------------------
# Spectrum slicing: intervals solved independently (and in parallel) by qpd.slicing
# ----------------------------------------------------------------------------------------------------------------

_W: dict = {}                     # state shared with forked workers (blocks, states, accumulators, ...)


def _slice_task(task):
    """Eigenpairs of every block in the interval's extended range, then process_interval. Margins double until the
    interval's own checks pass; the cut windows never change, so neighbours still place the same cuts."""
    from .slicing import interval_eigh
    i, lo, hi, wlo, whi, grow_lo, grow_hi = task
    W = _W
    for attempt in range(4):
        pairs, radius = [], []
        for k, (blk, cf) in enumerate(zip(W["blocks"], W["counts"])):
            a = lo if np.isfinite(lo) else -np.inf
            b = hi if np.isfinite(hi) else np.inf
            guess = (cf(min(b, cf.hi)) - cf(max(a, cf.lo))) * 1.25 + 24
            e, v, r, rad = interval_eigh(blk.H, a, b, guess, W["radius_limit"], dense_below=W["dense_below"], seed=i)
            pairs.append((e, v, r))
            radius.append(rad)
        try:
            out = process_interval(W["blocks"], pairs, (lo, hi), (wlo, whi), W["states"], W["n_scan"],
                                   W["n_env"], W["cell_fn"], W["smooth_span"], W["tau"], radius,
                                   W["merge_tol"], W["batch"], W["eta"])
            break
        except RuntimeError as err:
            if "margin" not in str(err) or attempt == 3:
                raise
            lo = lo - grow_lo if np.isfinite(lo) else lo
            hi = hi + grow_hi if np.isfinite(hi) else hi
            grow_lo, grow_hi = 2 * grow_lo, 2 * grow_hi
    slot = W["slot"]
    if out["p_inf"] is not None:
        W["acc_inf"][slot] += out["p_inf"]
    if out["p_erg"] is not None:
        W["acc_erg"][slot] += out["p_erg"]
    owned_per_sector = np.bincount(out["owned_sectors"], minlength=len(W["blocks"]))
    return {"i": i, "cuts": out["cuts"], "owned": owned_per_sector, "merged": out["merged"], "s2": out["s2"],
            "theta": out["theta"], "T": out["T"], "A2": out["A2"], "Q": out["Q"], "F": out["F"],
            "s_sum": out["s_sum"], "ext": (lo, hi), "values": [p[0] for p in pairs], "radius": radius,
            "owned_values": out["owned_values"], "owned_sectors": out["owned_sectors"],
            "max_residual": max((float(p[2].max()) for p in pairs if p[2].size), default=0.0)}


def _slice_init(counter, lock, threads):
    with lock:
        _W["slot"] = counter.value
        counter.value += 1
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(threads)
    except ImportError:
        pass


def _states_digest(states: np.ndarray) -> np.ndarray:
    """A few fixed random projections of every state: equal (to rounding) for the same states, so parts of a run
    computed in different jobs can be checked to use the same inputs (sliced_plan_key)."""
    r = np.random.default_rng(12345).standard_normal((states.shape[0], 3))
    return np.abs(states.T @ r)


def long_time_cells_sliced(blocks: list[SectorBlock], cell_fn: Callable, n_cells: int, scan: np.ndarray,
                           env: np.ndarray | None = None, smooth_span: int | None = None,
                           merge_tol: float | None = None, per_interval: int = 1500, workers: int = 1,
                           batch: int = 64, dense_below: int = 3000, tau: float | None = None,
                           progress=None, shard: tuple | None = None, parts: list | None = None) -> dict:
    """long_time_cells with every interval solved by spectrum slicing (qpd.slicing), in `workers` forked processes.
    The certificate of qpd.slicing is checked here: owned counts per sector equal the block dimensions, neighbours
    place the same cuts, and margin levels agree with the levels the neighbour owns there.

    Several jobs (e.g. on different nodes). The intervals are planned from the blocks alone, so every job plans the
    same ones. shard = (i, n): solve only the intervals with index = i mod n and return them as a part (a dict;
    nothing is checked or summed). parts = the n parts of every i: nothing is solved; the parts are checked to come
    from the same plan, states and settings (key), every interval must occur exactly once, and the result is then
    assembled and certified exactly as in a single job."""
    import multiprocessing as mp
    from .slicing import CountingFunction

    counts = [CountingFunction(b.H) for b in blocks]
    weights = [2 if b.paired else 1 for b in blocks]
    D = sum(w * b.H.shape[0] for w, b in zip(weights, blocks))
    lo_all, hi_all = min(c.lo for c in counts), max(c.hi for c in counts)
    grid = np.linspace(lo_all, hi_all, 20001)
    merged = sum(w * c(grid) for w, c in zip(weights, counts))
    dens = lambda x: max(sum(w * c.density(x) for w, c in zip(weights, counts)), 1e-300)
    half = 0 if smooth_span is None else (smooth_span - (smooth_span % 2 == 0) - 1) // 2
    # an interval must hold its two cut windows (~80 levels each) and margins (2 (half + 48) each): fewer, larger
    # intervals when the requested size or the spectrum is too small for that
    n_int = max(1, min(int(round(D / per_interval)), D // (4 * (half + 48) + 4 * 80)))
    cuts = [float(np.interp(i * D / n_int, merged, grid)) for i in range(1, n_int)]
    wins = [(x - 80.0 / dens(x), x + 80.0 / dens(x)) for x in cuts]         # ~40 levels each side, x2 safety
    for (a0, b0), (a1, b1) in zip(wins[:-1], wins[1:]):
        if b0 >= a1:
            raise RuntimeError("intervals too small for disjoint cut windows; raise per_interval")
    marg = [2.0 * (half + 48) / dens(x) for x in cuts]
    tasks = []
    for i in range(n_int):
        lo = wins[i - 1][0] - marg[i - 1] if i > 0 else -np.inf
        hi = wins[i][1] + marg[i] if i < n_int - 1 else np.inf
        tasks.append((i, lo, hi, wins[i - 1] if i > 0 else None, wins[i] if i < n_int - 1 else None,
                      marg[i - 1] if i > 0 else 0.0, marg[i] if i < n_int - 1 else 0.0))
    states = scan if env is None else np.hstack([scan, env])
    norms = [max(abs(c.lo), abs(c.hi), 1.0) for c in counts]
    tau = 1e-10 * block_norm_bound(blocks) if tau is None else tau
    # every interval's pairing radius (Kahan, qpd.slicing) <= tau / 4, so its resolution stays below tau / 2
    radius_limit = 0.25 * tau
    # qpd.slicing.interval_eigh rejects an interval whose vectors have ||V^T V - I||_2 > 1e-10
    eta = 1e-10
    key = {"tasks": repr(tasks), "tau": repr(float(tau)), "smooth_span": smooth_span, "merge_tol": merge_tol,
           "sizes": [b.H.shape[0] for b in blocks], "n_cells": int(n_cells), "n_scan": int(scan.shape[1]),
           "n_env": int(0 if env is None else env.shape[1]), "dense_below": int(dense_below)}
    if parts is not None:
        if not parts:
            raise RuntimeError("no parts given")
        for p in parts:
            if p["key"] != key:
                raise RuntimeError(f"part {p['shard']} was planned with different settings or a different system")
            if not np.allclose(p["digest"], _states_digest(states), rtol=1e-10, atol=1e-12):
                raise RuntimeError(f"part {p['shard']} used different scan or envelope states")
        results = [r for p in parts for r in p["results"]]
        got = sorted(r["i"] for r in results)
        if got != list(range(n_int)):
            raise RuntimeError(f"the parts hold intervals {got[:8]}... ({len(got)}), expected each of 0..{n_int - 1} once")
        p_inf = np.sum([p["p_inf"] for p in parts], axis=0)
        p_erg = np.sum([p["p_erg"] for p in parts], axis=0)
    else:
        if shard is not None:
            i_shard, n_shard = shard
            tasks = [t for t in tasks if t[0] % n_shard == i_shard]
        workers = max(1, min(workers, len(tasks)))
        acc_inf = np.zeros((workers, n_cells, scan.shape[1]))
        acc_erg = np.zeros((workers, n_cells))
        if workers > 1:
            from multiprocessing import shared_memory
            shm = [shared_memory.SharedMemory(create=True, size=a.nbytes) for a in (acc_inf, acc_erg)]
            acc_inf = np.ndarray(acc_inf.shape, np.float64, buffer=shm[0].buf)
            acc_erg = np.ndarray(acc_erg.shape, np.float64, buffer=shm[1].buf)
            acc_inf[:] = 0.0
            acc_erg[:] = 0.0
        _W.update(blocks=blocks, counts=counts, states=states, n_scan=scan.shape[1],
                  n_env=float(0 if env is None else env.shape[1]), cell_fn=cell_fn, smooth_span=smooth_span,
                  tau=tau, merge_tol=merge_tol, batch=batch, radius_limit=radius_limit,
                  acc_inf=acc_inf, acc_erg=acc_erg, slot=0, dense_below=dense_below, eta=eta)
        results = []
        try:
            if workers == 1:
                for t in tasks:
                    results.append(_slice_task(t))
                    if progress:
                        progress(len(results), len(tasks))
            else:
                ctx = mp.get_context("fork")
                counter, lock = ctx.Value("i", 0), ctx.Lock()
                with ctx.Pool(workers, initializer=_slice_init, initargs=(counter, lock, 1)) as pool:
                    for r in pool.imap_unordered(_slice_task, tasks):
                        results.append(r)
                        if progress:
                            progress(len(results), len(tasks))
            p_inf = acc_inf.sum(axis=0)
            p_erg = acc_erg.sum(axis=0)
        finally:
            if workers > 1:
                for s in shm:
                    s.close()
                    s.unlink()
            _W.clear()
        if shard is not None:
            return {"shard": tuple(shard), "key": key, "digest": _states_digest(states), "results": results,
                    "p_inf": p_inf, "p_erg": p_erg, "intervals": n_int}
    results.sort(key=lambda r: r["i"])
    # ---- certificate
    owned = np.sum([r["owned"] for r in results], axis=0)
    for k, (w, b) in enumerate(zip(weights, blocks)):
        if owned[k] != w * b.H.shape[0]:
            raise RuntimeError(f"sector {b.label}: intervals own {owned[k]} entries, expected {w * b.H.shape[0]}")
    for r0, r1 in zip(results[:-1], results[1:]):
        c = r0["cuts"][1]
        if not math.isclose(c, r1["cuts"][0], rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError(f"neighbouring intervals placed different cuts: {c} vs {r1['cuts'][0]}")
        for k in range(len(blocks)):
            tol = r0["radius"][k] + r1["radius"][k] + 1e-13 * norms[k]          # both pair with the same eigenvalues
            up = r1["cuts"][1]
            a = np.sort(r0["values"][k][(r0["values"][k] >= c) & (r0["values"][k] < up)])   # r0's margin
            b = np.sort(r1["values"][k][(r1["values"][k] >= c) & (r1["values"][k] < min(up, r0["ext"][1]))])
            a = a[a < r0["ext"][1]]
            lo1 = max(r0["cuts"][0], r1["ext"][0])
            a2 = np.sort(r0["values"][k][(r0["values"][k] >= lo1) & (r0["values"][k] < c)])    # r0 owns these
            b2 = np.sort(r1["values"][k][(r1["values"][k] >= lo1) & (r1["values"][k] < c)])    # r1's margin
            for x, y in ((a, b), (a2, b2)):
                if x.size != y.size or (x.size and np.max(np.abs(x - y)) > tol):
                    raise RuntimeError(f"sector {blocks[k].label}: margin levels disagree near the cut {c}")
    _check_end_intervals([int(np.sum(r["owned"])) for r in results], half)
    bounds = _eigvec_bounds(results, scan.shape[1], eta, smooth_span, env is not None and env.shape[1] > 0,
                            one_basis=False)
    return {"p_inf": p_inf, "p_erg": p_erg if smooth_span is not None else None, **bounds,
            "merged_groups": int(sum(r["merged"] for r in results)), "intervals": n_int, "tau": tau,
            "max_residual": max(r["max_residual"] for r in results),
            "max_radius": max(max(r["radius"]) for r in results),
            "values": np.concatenate([r["owned_values"] for r in results]),
            "sectors": np.concatenate([r["owned_sectors"] for r in results])}
