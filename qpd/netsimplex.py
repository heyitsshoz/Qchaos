"""qpd.netsimplex: exact minimum-cost flow by the primal network simplex method (uncapacitated arcs).

Problem. Nodes 0..n-1 with supplies b (sum b = 0), arcs a = tail[a] -> head[a] with costs cost[a] >= 0:

    minimise  sum_a cost[a] x[a]   subject to   outflow(v) - inflow(v) = b[v]  for all v,   x >= 0.

Its LP dual is   maximise sum_v b[v] pi[v]   subject to   pi[tail[a]] - pi[head[a]] <= cost[a],
so the reduced cost of an arc is  rc[a] = cost[a] - pi[tail[a]] + pi[head[a]].

Method (Dantzig's network simplex; Ahuja, Magnanti and Orlin, "Network Flows", 1993, ch. 11).
  * A basis is a spanning tree. Non-tree arcs carry no flow, the tree flow is fixed by the supplies, and the
    potentials make every tree arc tight (rc = 0): pi is a path sum of arc costs from the root, pi[root] = 0.
  * A pivot brings in a non-tree arc with rc < 0, pushes the largest possible flow delta around the cycle it
    closes and removes a blocking arc. The cost changes by rc * delta <= 0.
  * When no arc has rc < 0, the flow is primal feasible, pi is dual feasible and complementary slackness holds
    (only tree arcs carry flow, and they are tight), so both are optimal and sum c x = sum b pi (LP duality).

Termination. Every tree is kept strongly feasible: each tree arc that points away from the root carries
positive flow, so zero-flow tree arcs point towards the root. With the leaving arc chosen as the last blocking
arc met when the pivot cycle is traversed from its apex along the entering arc, the next tree is again strongly
feasible and the method cannot cycle (Cunningham 1976; AMO ch. 11). Both initial trees built here are
strongly feasible by construction, so no artificial arcs, and no big-M costs that would swamp float64
potentials, are needed.

Floating point. Pivot decisions use rc < -EPS * (|cost| + |pi_tail| + |pi_head|), well above the rounding error of
rc. Potentials are always recomputed as path sums from the parent chain (never accumulated by shifts), and the
caller certifies the final answer independently (qpd.transport), so a rounding error cannot pass unnoticed.
Pricing is block search (as in LEMON and POT): scan about sqrt(m) arcs, take the most negative reduced cost.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

OPTIMAL, ITERATION_LIMIT, UNBOUNDED = 0, 1, 2
STATUS_TEXT = {OPTIMAL: "optimal", ITERATION_LIMIT: "iteration limit reached", UNBOUNDED: "unbounded"}
EPS = 1e-13


# ----------------------------------------------------------------------------------------------------------------
# Tree primitives. The tree is stored by parent pointers (parent, parc = arc to the parent, up = arc points from
# the node to its parent) plus doubly linked child lists, so that a subtree can be traversed in O(its size).
# ----------------------------------------------------------------------------------------------------------------

@njit(cache=True)
def _link(p, v, first_child, next_sib, prev_sib):
    f = first_child[p]
    next_sib[v] = f
    prev_sib[v] = -1
    if f >= 0:
        prev_sib[f] = v
    first_child[p] = v


@njit(cache=True)
def _unlink(p, v, first_child, next_sib, prev_sib):
    nx = next_sib[v]
    pv = prev_sib[v]
    if pv >= 0:
        next_sib[pv] = nx
    else:
        first_child[p] = nx
    if nx >= 0:
        prev_sib[nx] = pv
    next_sib[v] = -1
    prev_sib[v] = -1


@njit(cache=True)
def _refresh_subtree(r, parent, parc, up, cost, pi, depth, first_child, next_sib, stack):
    """Recomputes potentials and depths of the subtree rooted at r from its parent (r = root: pi = 0)."""
    p = parent[r]
    if p < 0:
        pi[r] = 0.0
        depth[r] = 0
    else:
        a = parc[r]
        pi[r] = cost[a] + pi[p] if up[r] else pi[p] - cost[a]  # rc(a) = 0 for arc r -> p, resp. p -> r
        depth[r] = depth[p] + 1
    top = 0
    stack[0] = r
    while top >= 0:
        v = stack[top]
        top -= 1
        c = first_child[v]
        while c >= 0:
            a = parc[c]
            pi[c] = cost[a] + pi[v] if up[c] else pi[v] - cost[a]
            depth[c] = depth[v] + 1
            top += 1
            stack[top] = c
            c = next_sib[c]


@njit(cache=True)
def _init_tree(root, parent, first_child, next_sib, prev_sib):
    n = parent.size
    for v in range(n):
        first_child[v] = -1
        next_sib[v] = -1
        prev_sib[v] = -1
    for v in range(n):
        if v != root:
            _link(parent[v], v, first_child, next_sib, prev_sib)


# ----------------------------------------------------------------------------------------------------------------
# Pricing and pivoting
# ----------------------------------------------------------------------------------------------------------------

@njit(cache=True)
def _find_entering(m, tail, head, cost, in_tree, pi, block, start, eps):
    """Block search: most negative reduced cost within the first block that contains any; -1 if none at all."""
    best = -1
    best_rc = 0.0
    scanned = 0
    a = start
    for _ in range(m):
        if not in_tree[a]:
            pt = pi[tail[a]]
            ph = pi[head[a]]
            rc = cost[a] - pt + ph
            if rc < best_rc and rc < -eps * (abs(cost[a]) + abs(pt) + abs(ph)):
                best_rc = rc
                best = a
        scanned += 1
        a += 1
        if a == m:
            a = 0
        if scanned >= block and best >= 0:
            break
    return best, a


@njit(cache=True)
def _pivot(e, tail, head, cost, flow, in_tree, parent, parc, up, depth, pi, first_child, next_sib, prev_sib, stack):
    """One pivot on entering arc e = (t -> h). Returns False if the cycle has no blocking arc (unbounded)."""
    t = tail[e]
    h = head[e]

    # apex of the cycle = lowest common ancestor of t and h
    u = t
    v = h
    while u != v:
        if depth[u] > depth[v]:
            u = parent[u]
        elif depth[v] > depth[u]:
            v = parent[v]
        else:
            u = parent[u]
            v = parent[v]
    apex = u

    # Ratio test. The cycle is traversed apex -> ... -> t -> h -> ... -> apex (along e). On the h side the walk
    # u -> parent(u) goes against arcs that point down (parent -> u); on the t side the traversal parent(u) -> u
    # goes against arcs that point up (u -> parent). Those are the blocking arcs (their flow decreases).
    # Cunningham's rule: among blocking arcs with minimal flow take the last one in traversal order, i.e. on the
    # h side the one nearest the apex (ties: '<=' while walking up from h), else on the t side the one nearest t
    # (ties: '<' while walking up from t). A tie between the sides goes to the h side (traversed later).
    dh = np.inf
    nh = -1
    u = h
    while u != apex:
        if not up[u]:
            f = flow[parc[u]]
            if f <= dh:
                dh = f
                nh = u
        u = parent[u]
    dt = np.inf
    nt = -1
    u = t
    while u != apex:
        if up[u]:
            f = flow[parc[u]]
            if f < dt:
                dt = f
                nt = u
        u = parent[u]
    if nh < 0 and nt < 0:
        return False
    if nh >= 0 and dh <= dt:
        delta = dh
        leave = nh
        u_in = h
        u_out = t
    else:
        delta = dt
        leave = nt
        u_in = t
        u_out = h

    # push delta around the cycle (forward arcs +delta, blocking arcs -delta; x - delta >= 0 exactly for x >= delta)
    if delta > 0.0:
        flow[e] += delta
        u = h
        while u != apex:
            if up[u]:
                flow[parc[u]] += delta
            else:
                flow[parc[u]] -= delta
            u = parent[u]
        u = t
        while u != apex:
            if up[u]:
                flow[parc[u]] -= delta
            else:
                flow[parc[u]] += delta
            u = parent[u]
    leave_arc = parc[leave]
    flow[leave_arc] = 0.0
    in_tree[leave_arc] = False
    in_tree[e] = True

    # Remove the leaving arc: the subtree below it contains u_in. Re-root that subtree at u_in by reversing the
    # parent pointers on the path u_in -> leave, and hang it below u_out through e.
    prev_node = u_out
    prev_arc = e
    prev_up = tail[e] == u_in
    w = u_in
    while True:
        old_parent = parent[w]
        old_arc = parc[w]
        old_up = up[w]
        _unlink(old_parent, w, first_child, next_sib, prev_sib)
        parent[w] = prev_node
        parc[w] = prev_arc
        up[w] = prev_up
        _link(prev_node, w, first_child, next_sib, prev_sib)
        if w == leave:
            break
        prev_node = w
        prev_arc = old_arc
        prev_up = not old_up
        w = old_parent

    # only the moved subtree changes potentials and depths
    _refresh_subtree(u_in, parent, parc, up, cost, pi, depth, first_child, next_sib, stack)
    return True


@njit(cache=True)
def _simplex(tail, head, cost, flow, in_tree, parent, parc, up, depth, pi, first_child, next_sib, prev_sib, stack,
             m, start, max_iter, eps):
    block = max(10, int(math.sqrt(m)))
    it = 0
    nxt = start
    while it < max_iter:
        e, nxt = _find_entering(m, tail, head, cost, in_tree, pi, block, nxt, eps)
        if e < 0:
            return OPTIMAL, it, nxt
        if not _pivot(e, tail, head, cost, flow, in_tree, parent, parc, up, depth, pi,
                      first_child, next_sib, prev_sib, stack):
            return UNBOUNDED, it, nxt
        it += 1
    return ITERATION_LIMIT, it, nxt


@njit(cache=True)
def _strong_feasibility_violations(parent, parc, up, flow, root):
    """Number of tree arcs that point away from the root but carry no flow (0 for a strongly feasible tree)."""
    bad = 0
    for v in range(parent.size):
        if v != root and (not up[v]) and flow[parc[v]] <= 0.0:
            bad += 1
    return bad


# ----------------------------------------------------------------------------------------------------------------
# Strongly feasible initial trees
# ----------------------------------------------------------------------------------------------------------------

@njit(cache=True)
def northwest_corner_tree(a, b):
    """North-west corner plan of a transportation problem as a strongly feasible tree.

    Nodes: sources 0..na-1 (supplies a > 0), sinks na..na+nb-1 (demands b > 0); arcs point source -> sink.
    The staircase visits (i, j) from (0, 0) to (na-1, nb-1), one index step per arc (na + nb - 1 arcs, a spanning
    tree), rooted at source 0. A new sink hangs below its source through a down arc s_i -> t_j; this happens only
    while s_i still has supply (ra > 0), so the arc carries min(ra, b_j) > 0. A new source hangs below its sink
    through an up arc s_i -> t_j, which may carry zero (ties ra = rb = 0 always advance the source). Hence every
    zero-flow arc points up: the tree is strongly feasible. Once the last source (sink) is reached, the remaining
    arcs carry the full remaining demands (supplies), which is what exact arithmetic gives; float residuals at
    rounding level are left to the caller's feasibility repair.
    """
    na = a.size
    nb = b.size
    n = na + nb
    K = n - 1
    tails = np.empty(K, np.int64)
    heads = np.empty(K, np.int64)
    flows = np.empty(K, np.float64)
    parent = np.full(n, -1, np.int64)
    parc = np.full(n, -1, np.int64)
    up = np.zeros(n, np.bool_)

    i = 0
    j = 0
    ra = a[0]
    rb = b[0]
    x = min(ra, rb)
    tails[0] = 0
    heads[0] = na
    flows[0] = x
    parent[na] = 0
    parc[na] = 0
    ra -= x
    rb -= x
    for k in range(1, K):
        if j == nb - 1 or (i < na - 1 and ra == 0.0):
            i += 1                      # next source, hung below sink j through an up arc
            ra = a[i]
            x = ra if j == nb - 1 else min(ra, rb)
            parent[i] = na + j
            parc[i] = k
            up[i] = True
        else:
            j += 1                      # next sink, hung below source i through a down arc
            rb = b[j]
            x = rb if i == na - 1 else min(ra, rb)
            parent[na + j] = i
            parc[na + j] = k
            up[na + j] = False
        tails[k] = i
        heads[k] = na + j
        flows[k] = x
        ra -= x
        rb -= x
    return tails, heads, flows, parent, parc, up


@njit(cache=True)
def _subtree_supplies(order, parent, supply):
    """S(u) = total supply of the subtree of u, with `order` listing parents before children (BFS order)."""
    S = supply.copy()
    for k in range(order.size - 1, 0, -1):
        u = order[k]
        S[parent[u]] += S[u]
    return S


def spanning_tree_flow(n, eu, ev, supply, root=0):
    """Strongly feasible tree of a transshipment problem on a connected graph whose edges can be used both ways.

    Edge k joins eu[k] and ev[k]; arc 2k is eu -> ev and arc 2k+1 is ev -> eu. A breadth-first spanning tree is
    rooted at `root`. The tree edge above node u must carry S(u) = total supply of u's subtree out of the subtree:
    S >= 0 uses the up arc u -> parent (any flow is fine on an up arc), S < 0 uses the down arc parent -> u with
    flow -S > 0. So the tree flow is feasible and strongly feasible.
    Returns parent, parc (arc index), up, and the flow on every arc (zero off the tree).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order

    eu = np.asarray(eu, np.int64)
    ev = np.asarray(ev, np.int64)
    E = eu.size
    lo, hi = np.minimum(eu, ev), np.maximum(eu, ev)
    keys = lo * n + hi
    perm = np.argsort(keys, kind="stable")
    skeys = keys[perm]
    if np.any(lo == hi) or np.any(skeys[1:] == skeys[:-1]):
        raise ValueError("the graph must be simple (no loops, no repeated edges)")
    adj = coo_matrix((np.ones(2 * E), (np.concatenate([eu, ev]), np.concatenate([ev, eu]))), shape=(n, n)).tocsr()
    order, pred = breadth_first_order(adj, root, directed=True, return_predecessors=True)
    if order.size != n:
        raise ValueError(f"graph is not connected: {order.size} of {n} nodes reachable from node {root}")
    parent = pred.astype(np.int64)
    parent[root] = -1
    S = _subtree_supplies(order.astype(np.int64), parent, np.asarray(supply, np.float64))

    nodes = order[1:].astype(np.int64)
    par = parent[nodes]
    edge = perm[np.searchsorted(skeys, np.minimum(nodes, par) * n + np.maximum(nodes, par))]
    arc_up = np.where(eu[edge] == nodes, 2 * edge, 2 * edge + 1)        # the arc node -> parent
    goes_up = S[nodes] >= 0.0
    parc = np.full(n, -1, np.int64)
    up = np.zeros(n, np.bool_)
    parc[nodes] = np.where(goes_up, arc_up, arc_up ^ 1)                 # arc_up ^ 1 is parent -> node
    up[nodes] = goes_up
    flow = np.zeros(2 * E, np.float64)
    flow[parc[nodes]] = np.abs(S[nodes])
    return parent, parc, up, flow


# ----------------------------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------------------------

class NetworkSimplex:
    """Exact uncapacitated min-cost flow from a given strongly feasible tree; arcs can be added between solves.

    Use the constructors `transportation` (bipartite, arcs source -> sink) or `transshipment` (undirected graph,
    both directions). `solve()` returns the status; `objective` = sum c x, `dual_objective` = sum b pi (equal at
    optimality), `flow` per arc, `pi` per node.
    """

    def __init__(self, n_nodes, tail, head, cost, flow, parent, parc, up, root, supply):
        self.n = int(n_nodes)
        self.m = len(tail)
        cap = max(16, self.m)
        self.tail = np.empty(cap, np.int64)
        self.head = np.empty(cap, np.int64)
        self.cost = np.empty(cap, np.float64)
        self.flow = np.zeros(cap, np.float64)
        self.in_tree = np.zeros(cap, np.bool_)
        self.tail[:self.m] = tail
        self.head[:self.m] = head
        self.cost[:self.m] = cost
        self.flow[:self.m] = flow
        if self.m and float(np.min(self.cost[:self.m])) < 0.0:
            raise ValueError("costs must be non-negative")
        self.root = int(root)
        self.supply = np.asarray(supply, dtype=np.float64)
        self.parent = np.asarray(parent, np.int64).copy()
        self.parc = np.asarray(parc, np.int64).copy()
        self.up = np.asarray(up, np.bool_).copy()
        self.in_tree[self.parc[self.parc >= 0]] = True
        self.depth = np.zeros(self.n, np.int64)
        self.pi = np.zeros(self.n, np.float64)
        self.first_child = np.empty(self.n, np.int64)
        self.next_sib = np.empty(self.n, np.int64)
        self.prev_sib = np.empty(self.n, np.int64)
        self.stack = np.empty(self.n, np.int64)
        _init_tree(self.root, self.parent, self.first_child, self.next_sib, self.prev_sib)
        _refresh_subtree(self.root, self.parent, self.parc, self.up, self.cost, self.pi, self.depth,
                         self.first_child, self.next_sib, self.stack)
        if _strong_feasibility_violations(self.parent, self.parc, self.up, self.flow, self.root):
            raise ValueError("initial tree is not strongly feasible")
        self.status = None
        self.iterations = 0
        self._next = 0

    @classmethod
    def transportation(cls, a, b, cost_fn, src=(), snk=()):
        """Transportation problem: sources with supplies a, sinks with demands b (all > 0), arcs source -> sink.

        cost_fn(i, j) returns the costs of the arcs from local sources i to local sinks j (integer arrays). The
        arcs are the north-west corner staircase (the initial tree, stored first) plus the candidates
        src[k] -> snk[k]. Source i is node i and sink j is node na + j.
        """
        a = np.ascontiguousarray(a, np.float64)
        b = np.ascontiguousarray(b, np.float64)
        if a.size == 0 or b.size == 0 or a.min() <= 0.0 or b.min() <= 0.0:
            raise ValueError("transportation masses must be positive")
        t0, h0, f0, parent, parc, up = northwest_corner_tree(a, b)
        na = a.size
        i = np.concatenate([t0, np.asarray(src, np.int64)])
        j = np.concatenate([h0 - na, np.asarray(snk, np.int64)])
        flow = np.zeros(i.size)
        flow[:t0.size] = f0
        return cls(na + b.size, i, na + j, cost_fn(i, j), flow, parent, parc, up, 0, np.concatenate([a, -b]))

    @classmethod
    def transshipment(cls, supply, eu, ev, edge_cost, root=0):
        """Supplies on the nodes of a connected undirected graph; edge k (eu[k] -- ev[k]) usable both ways at cost
        edge_cost[k]. Arc 2k is eu -> ev, arc 2k+1 is ev -> eu."""
        supply = np.asarray(supply, dtype=np.float64)
        eu = np.asarray(eu, np.int64)
        ev = np.asarray(ev, np.int64)
        n = supply.size
        parent, parc, up, flow = spanning_tree_flow(n, eu, ev, supply, root)
        tail = np.empty(2 * eu.size, np.int64)
        head = np.empty(2 * eu.size, np.int64)
        tail[0::2], head[0::2] = eu, ev
        tail[1::2], head[1::2] = ev, eu
        cost = np.repeat(np.asarray(edge_cost, np.float64), 2)
        return cls(n, tail, head, cost, flow, parent, parc, up, root, supply)

    def add_arcs(self, tail, head, cost):
        """New non-tree arcs at zero flow. The current tree stays a strongly feasible basis (warm start)."""
        k = len(tail)
        if k == 0:
            return
        if np.min(cost) < 0.0:
            raise ValueError("costs must be non-negative")
        need = self.m + k
        if need > self.tail.size:
            cap = max(need, 2 * self.tail.size)
            for name, dtype in (("tail", np.int64), ("head", np.int64), ("cost", np.float64),
                                ("flow", np.float64), ("in_tree", np.bool_)):
                old = getattr(self, name)
                new = np.zeros(cap, dtype)
                new[:self.m] = old[:self.m]
                setattr(self, name, new)
        self.tail[self.m:need] = tail
        self.head[self.m:need] = head
        self.cost[self.m:need] = cost
        self.flow[self.m:need] = 0.0
        self.in_tree[self.m:need] = False
        self.m = need

    def solve(self, max_iter=None, eps=EPS):
        if max_iter is None:
            max_iter = 1000 * (self.n + self.m)
        status, it, self._next = _simplex(self.tail, self.head, self.cost, self.flow, self.in_tree, self.parent,
                                          self.parc, self.up, self.depth, self.pi, self.first_child, self.next_sib,
                                          self.prev_sib, self.stack, self.m, self._next % max(self.m, 1),
                                          int(max_iter), eps)
        self.iterations += it
        self.status = STATUS_TEXT[int(status)]
        return self.status

    @property
    def arcs(self):
        return self.tail[:self.m], self.head[:self.m], self.cost[:self.m], self.flow[:self.m]

    @property
    def objective(self):
        """sum c x over the tree arcs (the only arcs with flow), correctly rounded sum of the products."""
        idx = self.parc[self.parc >= 0]
        return math.fsum((self.cost[idx] * self.flow[idx]).tolist())

    @property
    def dual_objective(self):
        return math.fsum((self.supply * self.pi).tolist())

    def reduced_costs(self):
        t, h, c, _ = self.arcs
        return c - self.pi[t] + self.pi[h]

    def strong_feasibility_violations(self):
        return int(_strong_feasibility_violations(self.parent, self.parc, self.up, self.flow, self.root))
