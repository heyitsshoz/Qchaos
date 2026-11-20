"""qpd.transport: exact Wasserstein-1 distances with optimality certificates.

grid_w1   W1 between two distributions on a rectangular grid whose axes may be periodic, with the Euclidean
          (minimum-image) distance between cell centres: column generation on qpd.netsimplex.
graph_w1  W1 for the shortest-path metric of a graph: min-cost flow on its edges (see its docstring).

Why the grid result is exact
  1. Common mass. For a metric cost, W1(p, q) = sup over 1-Lipschitz f of sum f (p - q) (Kantorovich-Rubinstein),
     which depends only on p - q, so W1(p, q) = W1((p - q)+, (p - q)-). Every cell with a positive difference is a
     source (p > q) or a sink (q > p); nothing is cut off.
  2. Restricted problem. The transport LP is solved exactly by the network simplex on a candidate set of arcs:
     the north-west corner staircase (a feasible plan), each cell's nearest partners, and the support of the
     optimal plan one grid level coarser, lifted to the fine cells. The candidates affect only the speed.
  3. Certificate. The restricted optimum x is a feasible plan of the full problem, so W1 <= c.x = UB. Its duals
     phi (sources), psi (sinks) satisfy phi_i + psi_j <= c_ij on the candidate arcs only. The c-transform
     psi^c_j = min over ALL sources of (c_ij - phi_i) gives a pair feasible for the full dual, hence
     LB = a.phi + b.psi^c <= W1 (weak duality). If no pair has c_ij - phi_i - psi_j < 0, then psi^c = psi and
     LB = UB (strong duality of the restricted LP), so x is optimal for the full problem.
  4. Otherwise the most violated arc of every violating source and sink is added and the problem is re-solved
     from the current basis. Arcs are only added and there are finitely many, so this terminates.
  5. Pruning. For blocks X, Y of cells with coordinate boxes, every pair satisfies
     c_ij - phi_i - psi_j >= dist(box X, box Y) - max_X phi - max_Y psi (per-axis minimal separations; on a
     periodic axis the separation f = min(d, n - d) is concave in d, so its minimum over a box pair is at an
     end of the range of |x - y|). Block pairs whose bound clears the rounding margin are skipped. This changes
     the work, never the result: every source and sink also has a tight tree arc, so the c-transform is still
     exact.
  6. Rounding. LB subtracts a bound on the rounding error of every c-transform value; UB adds the cost of making
     the plan exactly feasible (Altschuler, Weed and Rigollet 2017, Lemma 7: at most 2 max_c (|r_a|_1 + |r_b|_1)
     for marginal residuals r); sums are correctly rounded (math.fsum). So LB <= W1 <= UB holds for the given
     float distributions, not just up to rounding.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from .netsimplex import NetworkSimplex

_U = np.finfo(np.float64).eps / 2          # unit roundoff of float64


# ----------------------------------------------------------------------------------------------------------------
# Grid metric
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GridMetric:
    """Cells of a grid of `shape`; distance = sqrt(sum_k (spacing_k * sep_k)^2), with the minimum-image
    separation sep_k = min(|dk|, n_k - |dk|) on periodic axes and |dk| otherwise."""

    shape: tuple
    spacings: tuple
    periodic: tuple

    def arrays(self):
        return (np.asarray(self.shape, np.int64), np.asarray(self.spacings, np.float64),
                np.asarray(self.periodic, np.bool_))

    @property
    def diameter(self) -> float:
        return math.sqrt(sum((s * ((n // 2) if per else (n - 1))) ** 2
                             for n, s, per in zip(self.shape, self.spacings, self.periodic)))

    def coarsened(self) -> "GridMetric":
        return GridMetric(tuple((n + 1) // 2 for n in self.shape), tuple(2.0 * s for s in self.spacings),
                          self.periodic)

    def cost(self, ca, cb):
        """Distances between cells ca[k] and cb[k] (integer coordinate rows)."""
        return _pair_costs(np.ascontiguousarray(ca, np.int64), np.ascontiguousarray(cb, np.int64), *self.arrays())


@njit(cache=True)
def _dist(ca, i, cb, j, shape, spacing, periodic):
    s = 0.0
    for k in range(shape.size):
        d = abs(ca[i, k] - cb[j, k])
        if periodic[k] and shape[k] - d < d:
            d = shape[k] - d
        x = d * spacing[k]
        s += x * x
    return math.sqrt(s)


@njit(parallel=True, cache=True)
def _pair_costs(ca, cb, shape, spacing, periodic):
    out = np.empty(ca.shape[0])
    for k in prange(ca.shape[0]):
        out[k] = _dist(ca, k, cb, k, shape, spacing, periodic)
    return out


@njit(cache=True)
def _box_dist(lo_a, hi_a, lo_b, hi_b, shape, spacing, periodic):
    """Lower bound of the distance between any cell of box A and any cell of box B."""
    s = 0.0
    for k in range(shape.size):
        dmin = max(0, lo_b[k] - hi_a[k], lo_a[k] - hi_b[k])
        if periodic[k]:
            dmax = max(hi_b[k] - lo_a[k], hi_a[k] - lo_b[k])
            sep = min(min(dmin, shape[k] - dmin), min(dmax, shape[k] - dmax))
        else:
            sep = dmin
        x = sep * spacing[k]
        s += x * x
    return math.sqrt(s)


# ----------------------------------------------------------------------------------------------------------------
# Spatial trees and the pruned all-pairs scan
# ----------------------------------------------------------------------------------------------------------------

@njit(cache=True)
def _morton(coords, bits):
    """Z-order keys: bit b of axis k goes to bit b*d + k. Cells sharing the key prefix key >> (d*l) form an aligned
    box of side 2^l, and in key order every such box is one contiguous range."""
    n, d = coords.shape
    keys = np.zeros(n, np.int64)
    for i in range(n):
        key = 0
        for b in range(bits):
            for k in range(d):
                key |= ((coords[i, k] >> b) & 1) << (b * d + k)
        keys[i] = key
    return keys


@dataclass
class SpatialTree:
    """Hierarchy of aligned boxes over a set of cells: level-l nodes are the runs of equal key >> (d*l) in Morton
    order, level 0 holding single cells... up to one root. Node arrays list the levels bottom-up."""

    perm: np.ndarray          # sorted position -> original index
    coords: np.ndarray        # coordinates in sorted order
    start: np.ndarray         # node members: sorted positions start[v] .. end[v]-1
    end: np.ndarray
    lo: np.ndarray            # tight coordinate box of the members
    hi: np.ndarray
    child_start: np.ndarray   # children are nodes child_start[v] .. child_start[v] + child_count[v] - 1
    child_count: np.ndarray
    level_start: np.ndarray   # nodes of level l are level_start[l] .. level_start[l+1]-1
    leaf_level: int

    @classmethod
    def build(cls, coords, leaf_level=1):
        coords = np.ascontiguousarray(coords, np.int64)
        n, d = coords.shape
        bits = max(1, int(coords.max()).bit_length())
        if bits * d > 62:
            raise ValueError("grid too large for 64-bit Morton keys")
        keys = _morton(coords, bits)
        perm = np.argsort(keys, kind="stable")
        skeys, sc = keys[perm], coords[perm]
        starts, ends, los, his, cstart, ccount, level_start = [], [], [], [], [], [], [0]
        prev_runs = None
        offset = 0
        level = leaf_level
        while True:
            prefix = skeys >> (d * level)
            rs = np.concatenate([[0], np.flatnonzero(np.diff(prefix)) + 1]).astype(np.int64)
            re = np.concatenate([rs[1:], [n]]).astype(np.int64)
            starts.append(rs)
            ends.append(re)
            los.append(np.minimum.reduceat(sc, rs, axis=0))
            his.append(np.maximum.reduceat(sc, rs, axis=0))
            if prev_runs is None:
                cstart.append(np.zeros(rs.size, np.int64))
                ccount.append(np.zeros(rs.size, np.int64))
            else:                                         # children: the previous level's runs inside each run
                first = np.searchsorted(prev_runs, rs)
                last = np.searchsorted(prev_runs, re)
                cstart.append(offset - prev_runs.size + first)
                ccount.append(last - first)
            offset += rs.size
            level_start.append(offset)
            prev_runs = rs
            if rs.size == 1:
                break
            level += 1
        return cls(perm.astype(np.int64), sc, np.concatenate(starts), np.concatenate(ends),
                   np.concatenate(los).astype(np.int64), np.concatenate(his).astype(np.int64),
                   np.concatenate(cstart).astype(np.int64), np.concatenate(ccount).astype(np.int64),
                   np.asarray(level_start, np.int64), leaf_level)

    def node_max(self, w_sorted):
        """max of w over the members of every node (w in sorted order), computed bottom-up."""
        out = np.empty(self.start.size)
        ls = self.level_start
        out[ls[0]:ls[1]] = np.maximum.reduceat(w_sorted, self.start[ls[0]:ls[1]])
        for l in range(1, ls.size - 1):
            v = slice(ls[l], ls[l + 1])
            out[v] = _children_max(out, self.child_start[v], self.child_count[v])
        return out

    def tasks(self, minimum):
        """Parallel work units: the nodes of the coarsest level that has at least `minimum` nodes (else leaves)."""
        ls = self.level_start
        for l in range(ls.size - 2, 0, -1):
            if ls[l + 1] - ls[l] >= minimum:
                return np.arange(ls[l], ls[l + 1], dtype=np.int64)
        return np.arange(ls[0], ls[1], dtype=np.int64)


@njit(cache=True)
def _children_max(values, cstart, ccount):
    out = np.empty(cstart.size)
    for v in range(cstart.size):
        m = -np.inf
        for c in range(cstart[v], cstart[v] + ccount[v]):
            m = max(m, values[c])
        out[v] = m
    return out


@njit(parallel=True, cache=True)
def _dual_tree_scan(xc, wx, xstart, xend, xlo, xhi, xcs, xcc, xroot, xwmax,
                    yc, wy, ystart, yend, ylo, yhi, ycs, ycc, ywmax, tasks,
                    best, arg, shape, spacing, periodic, margin):
    """For every y (sorted order): best[y] = min(best[y], min over x of c(x, y) - wx[x]), arg[y] = its x.

    A node pair (X, Y) is skipped when dist(box X, box Y) - max_X wx - max_Y wy >= margin. If best[y] <= wy[y] +
    margin on entry, a skipped pair cannot hold a smaller value, so the result equals the brute-force minimum.
    Each task is a Y node; tasks own disjoint sets of y, so the parallel updates do not race.
    """
    d = shape.size
    total = 0
    for t in prange(tasks.size):
        stack = np.empty((64 * (2 ** d) + 64, 2), np.int64)
        top = 0
        stack[0, 0] = xroot
        stack[0, 1] = tasks[t]
        local = 0
        while top >= 0:
            xn = stack[top, 0]
            yn = stack[top, 1]
            top -= 1
            bound = _box_dist(xlo[xn], xhi[xn], ylo[yn], yhi[yn], shape, spacing, periodic)
            if bound - xwmax[xn] - ywmax[yn] >= margin:
                continue
            xleaf = xcc[xn] == 0
            yleaf = ycc[yn] == 0
            if xleaf and yleaf:
                for y in range(ystart[yn], yend[yn]):
                    b_y = best[y]
                    a_y = arg[y]
                    for x in range(xstart[xn], xend[xn]):
                        v = _dist(xc, x, yc, y, shape, spacing, periodic) - wx[x]
                        if v < b_y:
                            b_y = v
                            a_y = x
                    best[y] = b_y
                    arg[y] = a_y
                local += (yend[yn] - ystart[yn]) * (xend[xn] - xstart[xn])
            elif (not xleaf) and (yleaf or xend[xn] - xstart[xn] >= yend[yn] - ystart[yn]):
                for c in range(xcs[xn], xcs[xn] + xcc[xn]):
                    top += 1
                    stack[top, 0] = c
                    stack[top, 1] = yn
            else:
                for c in range(ycs[yn], ycs[yn] + ycc[yn]):
                    top += 1
                    stack[top, 0] = xn
                    stack[top, 1] = c
        total += local
    return total


def pruned_min_scan(tx, wx, ty, wy, best, arg, metric, margin, n_tasks=256):
    """best[y] <- min(best[y], min_x c(x, y) - wx[x]) with argmin arg[y] (original indices; arg untouched where
    no x improves best). Requires best[y] <= wy[y] + margin on entry. Returns the number of pairs evaluated."""
    shape, spacing, periodic = metric.arrays()
    wxs, wys = wx[tx.perm], wy[ty.perm]
    bs, as_ = best[ty.perm].copy(), np.full(ty.perm.size, -1, np.int64)
    pairs = _dual_tree_scan(tx.coords, wxs, tx.start, tx.end, tx.lo, tx.hi, tx.child_start, tx.child_count,
                            tx.start.size - 1, tx.node_max(wxs),
                            ty.coords, wys, ty.start, ty.end, ty.lo, ty.hi, ty.child_start, ty.child_count,
                            ty.node_max(wys), ty.tasks(n_tasks), bs, as_, shape, spacing, periodic, margin)
    improved = as_ >= 0
    best[ty.perm] = bs
    arg[ty.perm[improved]] = tx.perm[as_[improved]]
    return int(pairs)


# ----------------------------------------------------------------------------------------------------------------
# Candidate arcs
# ----------------------------------------------------------------------------------------------------------------

def _nearest_arcs(ca, cb, metric, k):
    """Each source to its k nearest sinks and each sink to its k nearest sources (minimum-image metric)."""
    from scipy.spatial import cKDTree

    shape, spacing, periodic = metric.arrays()
    box = np.where(periodic, shape * spacing, (2 * shape + 1) * spacing)   # a non-periodic axis never wraps
    xa, xb = ca * spacing, cb * spacing
    pairs = []
    for X, Y, flip in ((xa, xb, False), (xb, xa, True)):
        kk = min(k, Y.shape[0])
        _, idx = cKDTree(Y, boxsize=box).query(X, k=kk)
        idx = idx.reshape(X.shape[0], kk)
        i = np.repeat(np.arange(X.shape[0]), kk)
        pairs.append((idx.ravel(), i) if flip else (i, idx.ravel()))
    return np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])


def _coarse_support(a, b, ca, cb, metric, options):
    """Support of the exact optimal plan between the 2x-coarsened distributions, lifted to all fine pairs."""
    cm = metric.coarsened()
    cshape = np.asarray(cm.shape, np.int64)
    ka = np.ravel_multi_index(tuple((ca // 2).T), cm.shape)
    kb = np.ravel_multi_index(tuple((cb // 2).T), cm.shape)
    ua, inv_a = np.unique(ka, return_inverse=True)
    ub, inv_b = np.unique(kb, return_inverse=True)
    A = np.bincount(inv_a, weights=a)
    B = np.bincount(inv_b, weights=b)
    coarse = _solve_masses(A, B, np.column_stack(np.unravel_index(ua, tuple(cshape))),
                           np.column_stack(np.unravel_index(ub, tuple(cshape))), cm, options)
    I, J = coarse.plan_support
    # members of every coarse cell, as CSR lists
    oa = np.argsort(inv_a, kind="stable")
    sa = np.concatenate([[0], np.cumsum(np.bincount(inv_a, minlength=ua.size))])
    ob = np.argsort(inv_b, kind="stable")
    sb = np.concatenate([[0], np.cumsum(np.bincount(inv_b, minlength=ub.size))])
    return _lift(I, J, oa, sa, ob, sb)


@njit(cache=True)
def _lift(I, J, oa, sa, ob, sb):
    total = 0
    for k in range(I.size):
        total += (sa[I[k] + 1] - sa[I[k]]) * (sb[J[k] + 1] - sb[J[k]])
    src = np.empty(total, np.int64)
    snk = np.empty(total, np.int64)
    t = 0
    for k in range(I.size):
        for s in range(sa[I[k]], sa[I[k] + 1]):
            for r in range(sb[J[k]], sb[J[k] + 1]):
                src[t] = oa[s]
                snk[t] = ob[r]
                t += 1
    return src, snk


# ----------------------------------------------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------------------------------------------

@dataclass
class W1Result:
    value: float                 # cost of the optimal plan found (= upper bound before the rounding term)
    lower: float                 # certified: lower <= W1 <= upper
    upper: float
    converged: bool              # no violated pair left and the network simplex reported optimality
    rounds: int = 0
    arcs: int = 0
    pivots: int = 0
    n_sources: int = 0
    n_sinks: int = 0
    pairs_checked: int = 0
    seconds: float = 0.0
    plan_support: tuple = field(default=(np.empty(0, np.int64), np.empty(0, np.int64)), repr=False)


@dataclass(frozen=True)
class GridOptions:
    k_nearest: int = 8           # nearest partners per cell in the initial candidate set
    multiscale: bool = True      # add the lifted support of the 2x-coarser optimal plan
    dense_pairs: int = 250_000   # at most this many source-sink pairs: use all of them, no column generation
    leaf_level: int = 1          # pruning-tree leaves are aligned boxes of side 2^leaf_level
    max_rounds: int = 500


def _solve_masses(a, b, ca, cb, metric, options: GridOptions) -> W1Result:
    """Exact W1 between source masses a at cells ca and sink masses b at cells cb (equal totals)."""
    t_start = time.perf_counter()
    na, nb = a.size, b.size
    shape, spacing, periodic = metric.arrays()

    def cost_fn(i, j):
        return _pair_costs(ca[i], cb[j], shape, spacing, periodic)

    if na * nb <= options.dense_pairs:
        I, J = (x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
        complete = True
    else:
        I, J = _nearest_arcs(ca, cb, metric, options.k_nearest)
        if options.multiscale and min(metric.shape) > 1:
            Ic, Jc = _coarse_support(a, b, ca, cb, metric, options)
            I, J = np.concatenate([I, Ic]), np.concatenate([J, Jc])
        complete = False
    keys = np.unique(I * nb + J)
    ns = NetworkSimplex.transportation(a, b, cost_fn, keys // nb, keys % nb)
    keys = np.union1d(keys, ns.tail[:na + nb - 1] * nb + (ns.head[:na + nb - 1] - na))

    trees = None
    rounds = 0
    pairs_checked = 0
    violated = True
    while True:
        rounds += 1
        status = ns.solve()
        if status != "optimal" or complete:
            violated = status != "optimal"
            break
        phi, psi = ns.pi[:na].copy(), -ns.pi[na:]
        tol = 1e-13 * (metric.diameter + np.abs(phi).max() + np.abs(psi).max())   # the simplex's own tolerance
        if trees is None:
            trees = (SpatialTree.build(ca, options.leaf_level), SpatialTree.build(cb, options.leaf_level))
        # Violations c_ij - phi_i - psi_j < -tol. Column pass: per sink the smallest c_ij - phi_i below psi_j - tol
        # (arg >= 0 marks a violation); row pass: per source the smallest c_ij - psi_j below phi_i - tol. A node
        # pair can be skipped when its bound is >= -tol: then every pair in it has c - phi - psi >= -tol.
        col_best, col_arg = psi - tol, np.full(nb, -1, np.int64)
        pairs_checked += pruned_min_scan(trees[0], phi, trees[1], psi, col_best, col_arg, metric, -tol)
        row_best, row_arg = phi - tol, np.full(na, -1, np.int64)
        pairs_checked += pruned_min_scan(trees[1], psi, trees[0], phi, row_best, row_arg, metric, -tol)
        cols = np.flatnonzero(col_arg >= 0)
        rows = np.flatnonzero(row_arg >= 0)
        if cols.size == 0 and rows.size == 0:
            violated = False
            break
        if rounds >= options.max_rounds:
            break
        new = np.unique(np.concatenate([col_arg[cols] * nb + cols, rows * nb + row_arg[rows]]))
        new = new[~np.isin(new, keys, assume_unique=True)]
        if new.size == 0:                                     # violation below the solver's own tolerance
            violated = False
            break
        keys = np.union1d(keys, new)
        ns.add_arcs(new // nb, na + new % nb, cost_fn(new // nb, new % nb))

    lower, upper = _certify(ns, a, b, ca, cb, metric, trees, options.leaf_level)
    tree = ns.parc[ns.parc >= 0]
    pos = tree[ns.flow[tree] > 0]
    return W1Result(value=ns.objective, lower=lower, upper=upper, converged=not violated,
                    rounds=rounds, arcs=ns.m, pivots=ns.iterations, n_sources=na, n_sinks=nb,
                    pairs_checked=pairs_checked, seconds=time.perf_counter() - t_start,
                    plan_support=(ns.tail[pos], ns.head[pos] - na))


def _certify(ns, a, b, ca, cb, metric, trees, leaf_level):
    """Rigorous bounds LB <= W1(a, b) <= UB for the current solution (see module docstring, items 3 and 6)."""
    na, nb = a.size, b.size
    shape, spacing, periodic = metric.arrays()
    phi = ns.pi[:na].copy()
    tree = ns.parc[ns.parc >= 0]
    ti, tj = ns.tail[tree], ns.head[tree] - na
    # c-transform over all sources, ctr_j = min_i (c_ij - phi_i). Start from the tree arcs (every sink has one).
    # A node pair is skipped only if its bound is >= max_Y psi + slack with slack = max_j (ctr_j - psi_j): then all
    # its values are >= psi_j + slack >= ctr_j, so skipping cannot hide a smaller value.
    ctr = np.full(nb, np.inf)
    np.minimum.at(ctr, tj, _pair_costs(ca[ti], cb[tj], shape, spacing, periodic) - phi[ti])
    if trees is None:
        trees = (SpatialTree.build(ca, leaf_level), SpatialTree.build(cb, leaf_level))
    psi = -ns.pi[na:]
    slack = max(0.0, float(np.max(ctr - psi)))
    pruned_min_scan(trees[0], phi, trees[1], psi, ctr, np.full(nb, -1, np.int64), metric, slack)
    cmax = metric.diameter
    # each computed value c_ij - phi_i (and each box bound) is within a few ulps of its exact value; 32 u of
    # the largest magnitude involved is a safe bound, so ctr - eta <= the exact c-transform
    eta = 32 * _U * (cmax + float(np.abs(phi).max()) + float(np.abs(psi).max()))
    lb_terms = np.concatenate([a * phi, b * (ctr - eta)])
    lower = math.fsum(lb_terms.tolist())
    lower -= 4 * _U * float(np.abs(lb_terms).sum())
    # upper bound: plan cost plus the cost of repairing its marginal residuals (Altschuler-Weed-Rigollet)
    x = ns.flow[tree]
    out = np.bincount(ti, weights=x, minlength=na)
    inn = np.bincount(tj, weights=x, minlength=nb)
    resid = (math.fsum(np.abs(out - a).tolist()) + math.fsum(np.abs(inn - b).tolist())) * (1 + 4 * _U)
    # a node's marginal is a sum of k = (its number of tree arcs) terms, with error <= (k - 1) u * (that sum)
    max_deg = int(max(np.bincount(ti).max(), np.bincount(tj).max()))
    resid += 2 * _U * max_deg * (math.fsum(out.tolist()) + math.fsum(inn.tolist()))
    c = _pair_costs(ca[ti], cb[tj], shape, spacing, periodic)
    plan = math.fsum((c * x).tolist())
    upper = plan * (1 + 24 * _U) + 2 * cmax * resid
    return lower, upper


def graph_w1(p, q, eu, ev, edge_cost=None, n_nodes=None) -> dict:
    """Exact W1 for the shortest-path metric of a connected graph, with a certificate lower <= W1 <= upper.

    p, q live on nodes 0..len(p)-1; nodes len(p)..n_nodes-1 carry no mass and only route flow (e.g. the
    (k-1)-spin layer of the Hamming graph). Edge k joins eu[k] and ev[k] at cost edge_cost[k] (default 1).

    Why exact: a plan that sends every pair along a shortest path is a flow of the same cost, and every
    feasible flow decomposes into source-to-sink paths (plus cycles of non-negative cost) that cost at least
    the shortest-path distances (flow decomposition; Ahuja, Magnanti and Orlin 1993). So the min-cost flow on the edges is W1.
    Certificate: the optimal node potentials f obey |f_u - f_v| <= c_uv on every edge, hence are 1-Lipschitz
    for the path metric, and sum f (p - q) <= W1 (Kantorovich-Rubinstein); at optimality it equals the flow
    cost. If rounding lets an edge exceed its cost by delta, f / (1 + delta / c_min) is still 1-Lipschitz.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path

    t0 = time.perf_counter()
    p = np.asarray(p, np.float64).ravel()
    q = np.asarray(q, np.float64).ravel()
    p = p / math.fsum(p.tolist())
    q = q / math.fsum(q.tolist())
    n = int(n_nodes or p.size)
    eu = np.asarray(eu, np.int64)
    ev = np.asarray(ev, np.int64)
    cost = np.ones(eu.size) if edge_cost is None else np.asarray(edge_cost, np.float64)
    if cost.size and cost.min() <= 0.0:
        raise ValueError("graph_w1 needs positive edge costs (a path metric)")
    supply = np.zeros(n)
    supply[:p.size] = p - q
    mass = 0.5 * math.fsum(np.abs(supply).tolist())

    # diameter bound: eccentricity of node 0 in hops, times 2 (triangle inequality) and the largest edge cost
    adj = coo_matrix((np.ones(2 * eu.size), (np.concatenate([eu, ev]), np.concatenate([ev, eu]))), shape=(n, n))
    hops = shortest_path(adj.tocsr(), unweighted=True, indices=0)
    if not np.all(np.isfinite(hops)):
        raise ValueError("graph_w1 needs a connected graph")
    diam = 2.0 * float(hops.max()) * float(cost.max(initial=0.0))
    input_slack = diam * 4 * _U * (math.fsum(p.tolist()) + math.fsum(q.tolist()))
    base = {"moving_mass": mass, "active_sources": int((supply > 0).sum()), "active_sinks": int((supply < 0).sum())}
    if mass == 0.0:
        return {**base, "value": 0.0, "lower": 0.0, "upper": input_slack, "converged": True, "pivots": 0,
                "seconds": time.perf_counter() - t0}

    ns = NetworkSimplex.transshipment(supply, eu, ev, cost)
    status = ns.solve()
    pi = ns.pi
    delta = float(np.max(np.abs(pi[eu] - pi[ev]) - cost)) + 2 * _U * float(np.abs(pi).max())
    shrink = 1.0 + max(delta, 0.0) / float(cost.min())
    terms = pi * supply
    lower = math.fsum(terms.tolist()) / shrink - 2 * _U * float(np.abs(terms).sum())
    t, h, c, x = ns.arcs
    tree = ns.parc[ns.parc >= 0]
    net = np.bincount(t[tree], weights=x[tree], minlength=n) - np.bincount(h[tree], weights=x[tree], minlength=n)
    max_deg = int(np.bincount(np.concatenate([t[tree], h[tree]]), minlength=n).max())
    resid = math.fsum(np.abs(net - supply).tolist()) * (1 + 4 * _U) + 2 * _U * max_deg * math.fsum(np.abs(supply).tolist())
    upper = ns.objective * (1 + 4 * _U) + diam * resid
    return {**base, "value": ns.objective, "lower": max(0.0, lower - input_slack), "upper": upper + input_slack,
            "converged": status == "optimal", "pivots": ns.iterations, "seconds": time.perf_counter() - t0}


def grid_w1(p, q, shape, spacings, periodic, options: GridOptions | None = None) -> dict:
    """Exact W1 between distributions p and q (arrays of `shape`, normalised here) with a certificate.

    Returns value (W1), lower <= W1 <= upper, moving_mass = TV distance, converged, and solver statistics.
    """
    options = options or GridOptions()
    t0 = time.perf_counter()
    metric = GridMetric(tuple(int(n) for n in shape), tuple(float(s) for s in spacings),
                        tuple(bool(x) for x in periodic))
    p = np.asarray(p, np.float64).ravel()
    q = np.asarray(q, np.float64).ravel()
    p = p / math.fsum(p.tolist())
    q = q / math.fsum(q.tolist())
    diff = p - q
    ia, ib = np.flatnonzero(diff > 0), np.flatnonzero(diff < 0)
    a, b = diff[ia], -diff[ib]
    mass = 0.5 * (math.fsum(a.tolist()) + math.fsum(b.tolist()))
    # rounding of p, q and of p - q moves at most this much mass, which costs at most diameter per unit
    input_slack = metric.diameter * 4 * _U * (math.fsum(np.abs(p).tolist()) + math.fsum(np.abs(q).tolist()))
    base = {"moving_mass": mass, "active_sources": int(ia.size), "active_sinks": int(ib.size)}
    if ia.size == 0 or ib.size == 0:
        return {**base, "value": 0.0, "lower": 0.0, "upper": input_slack, "converged": True,
                "rounds": 0, "arcs": 0, "pivots": 0, "pairs_checked": 0, "seconds": time.perf_counter() - t0}
    ca = np.column_stack(np.unravel_index(ia, metric.shape)).astype(np.int64)
    cb = np.column_stack(np.unravel_index(ib, metric.shape)).astype(np.int64)
    res = _solve_masses(a, b, ca, cb, metric, options)
    return {**base, "value": res.value, "lower": max(0.0, res.lower - input_slack),
            "upper": res.upper + input_slack, "converged": res.converged, "rounds": res.rounds,
            "arcs": res.arcs, "pivots": res.pivots, "pairs_checked": res.pairs_checked,
            "seconds": time.perf_counter() - t0}
