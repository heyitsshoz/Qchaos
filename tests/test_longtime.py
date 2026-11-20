"""qpd.longtime (streamed, interval by interval) against the full-matrix reference formulas, the sliced engine
against the dense one, invariances, the error bound, and the completeness checks."""

import math

import numpy as np
import pytest

import quantum_physical_distance as q
from _reference import _ergodic_reference, _long_time_cell_distribution
from qpd.longtime import DenseProvider, SectorBlock, long_time_cells, long_time_cells_sliced
from qpd.spectral import bh_sector_blocks, bh_symmetric_eig, degenerate_groups, orthonormality_defect, pairing_radius


def _setup(L, grid=6):
    model = q.MatrixFreeBoseHubbard(L, 2.0, q.ArrayBackend("numpy"))
    phys = np.flatnonzero(model.mask.ravel())
    N = model.N
    n1, n2 = np.unravel_index(phys, (N + 1, N + 1))
    occ = np.stack([n1, n2, N - n1 - n2])
    H = model.sparse_hamiltonian()[phys][:, phys].tocsr()
    n2s = 0.2475
    pts_env = [p for p in q._bh_section_points(L, n2s, 0.8, 2.0, False, grid, envelope=True) if p[4] is not None]
    pts = [p for p in q._bh_section_points(L, n2s, 0.8, 2.0, False, grid) if p[4] is not None]
    st = lambda P: np.column_stack([model.make_coherent_state(p[2], p[3], n2s, p[4]).ravel()[phys] for p in P])
    shell = np.sort(np.random.default_rng(L).choice(L ** 4, size=max(8, L ** 4 // 3), replace=False))

    def cell_fn(U):
        block = np.zeros((L ** 4, U.shape[1]), complex)
        block[phys] = U
        return (np.fft.fftn(block.reshape(L, L, L, L, -1), axes=(1, 3)) / L).reshape(L ** 4, -1)[shell]

    blocks = [SectorBlock(lab, B, Hb, lab == "E") for lab, B, Hb in bh_sector_blocks(H, occ)]
    return H, occ, st(pts), st(pts_env), cell_fn, blocks


def _full_matrix(H, occ, scan, env, cell_fn, tol, span):
    E, V, _, _ = bh_symmetric_eig(H, occ)
    groups = degenerate_groups(E, tol)
    amps = cell_fn(V)
    envelope = np.sum(np.abs(V.T @ env) ** 2, axis=1)
    envelope /= envelope.sum()
    return _long_time_cell_distribution(amps, V.T @ scan, groups), _ergodic_reference(amps, envelope, groups, span)


@pytest.mark.parametrize("L,merge", [(3, None), (4, None), (5, None), (5, 1e-6), (6, 1e-6), (7, 1e-6)])
@pytest.mark.parametrize("per", [None, 40, 150])
def test_dense_engine_matches_full_matrix(L, merge, per):
    """Sector-resolved groups equal plain grouping at a tolerance where no two sectors come that close (L <= 5);
    the authors' 1e-6 merging of any sectors is compared at every L (cross-sector groups: up to 52 at L = 7)."""
    H, occ, scan, env, cell_fn, blocks = _setup(L)
    span = 14 if L < 6 else 40
    if merge is None:
        E, _, _, lab = bh_symmetric_eig(H, occ)
        o = np.argsort(E)
        assert not np.any((lab[o][1:] != lab[o][:-1]) & (np.diff(E[o]) < 1e-9))
    p_inf0, p_erg0 = _full_matrix(H, occ, scan, env, cell_fn, merge or 1e-9, span)
    r = long_time_cells(blocks, DenseProvider(blocks), cell_fn, scan, env, smooth_span=span, merge_tol=merge,
                        per_interval=per)
    assert np.abs(r["p_inf"] - p_inf0).max() <= 1e-12 * np.abs(p_inf0).max()
    assert np.abs(r["p_erg"] - p_erg0).max() <= 1e-12 * np.abs(p_erg0).max()


@pytest.mark.parametrize("L,per,workers,merge", [(7, 300, 1, None), (8, 500, 2, None), (8, 500, 2, 1e-6)])
def test_sliced_engine_matches_dense(L, per, workers, merge):
    H, occ, scan, env, cell_fn, blocks = _setup(L)
    ref = long_time_cells(blocks, DenseProvider(blocks), cell_fn, scan, env, smooth_span=40, merge_tol=merge)
    r = long_time_cells_sliced(blocks, cell_fn, ref["p_inf"].shape[0], scan, env, smooth_span=40, merge_tol=merge,
                               per_interval=per, workers=workers, dense_below=40)
    assert r["intervals"] > 1
    assert np.abs(r["p_inf"] - ref["p_inf"]).max() <= 1e-10 * np.abs(ref["p_inf"]).max()
    assert np.abs(r["p_erg"] - ref["p_erg"]).max() <= 1e-10 * np.abs(ref["p_erg"]).max()
    assert r["tau"] == ref["tau"]


def test_ergodic_weights_do_not_depend_on_the_order_of_near_ties():
    """Moving one level by 1e-13 (far below tau) swaps it with near-degenerate levels of other sectors at L = 9;
    the order clusters make the result independent of that order (without them it moves by ~1e-6)."""
    H, occ, scan, env, cell_fn, blocks = _setup(9, grid=4)
    prov = DenseProvider(blocks)
    base = long_time_cells(blocks, prov, cell_fn, scan, env, smooth_span=40)
    vals = prov.merged_values()
    close = np.flatnonzero(np.diff(vals) < 1e-12)
    assert close.size                                    # near ties across sectors exist at L = 9
    rng = np.random.default_rng(0)
    for k in range(len(blocks)):
        prov.values[k] = prov.values[k] + rng.choice([-1e-13, 1e-13], prov.values[k].size)
        prov.values[k].sort()
    moved = long_time_cells(blocks, prov, cell_fn, scan, env, smooth_span=40)
    assert np.abs(moved["p_erg"] - base["p_erg"]).max() <= 1e-12 * np.abs(base["p_erg"]).max()


def test_error_bound_dominates_a_real_eigenvector_perturbation():
    """Rotate the computed eigenvectors of close same-sector levels by known angles: the change of every scan
    distribution stays below the reported eps (l1), which is computed from residuals only."""
    H, occ, scan, env, cell_fn, blocks = _setup(7)
    prov = DenseProvider(blocks)
    base = long_time_cells(blocks, prov, cell_fn, scan, env, smooth_span=40)
    k = 2                                                # E sector
    e, V = prov.values[k], prov.vectors[k].copy()
    i = int(np.argmin(np.diff(e)))                       # its closest pair
    for ang in (1e-6, 1e-4, 1e-2):
        R = V.copy()
        c, s = math.cos(ang), math.sin(ang)
        R[:, [i, i + 1]] = V[:, [i, i + 1]] @ np.array([[c, -s], [s, c]])
        prov.vectors[k] = R
        prov.residuals[k] = np.linalg.norm(blocks[k].H @ R - R * e[None, :], axis=0)
        prov.radius[k] = pairing_radius(math.sqrt(math.fsum(prov.residuals[k] ** 2)), orthonormality_defect(R),
                                        prov.norm_bound, float(np.abs(e).max()))
        prov.resolution[k] = 2 * prov.radius[k] + 1e-15
        r = long_time_cells(blocks, prov, cell_fn, scan, env, smooth_span=40, tau=max(prov.resolution) * 1.01)
        change = np.abs(r["p_inf"] - base["p_inf"]).sum(axis=0).max()
        assert 0 < change <= r["eps_scan"]
    prov.vectors[k] = V


def test_missing_level_is_detected():
    H, occ, scan, env, cell_fn, blocks = _setup(5)
    prov = DenseProvider(blocks)
    prov.values[0] = np.delete(prov.values[0], 7)
    prov.vectors[0] = np.delete(prov.vectors[0], 7, axis=1)
    prov.residuals[0] = np.delete(prov.residuals[0], 7)
    with pytest.raises(RuntimeError, match="own"):
        long_time_cells(blocks, prov, cell_fn, scan, env, smooth_span=14)


def test_bh_poincare_mode_dense_equals_sliced(tmp_path):
    """The whole mode through the command-line path, both eigensolvers (L = 7: 2 slicing intervals)."""
    import argparse
    import json
    vals = {}
    for es in ("dense", "sliced"):
        out = tmp_path / f"{es}.json"
        args = argparse.Namespace(L=7, c_ratio=2.0, energy_target=0.8, paper_conventions=False, n2_init=None,
                                  workers=1, bh_grid=5, erg_smooth=40, eigensolver=es, slice_size=400,
                                  support_tol=0.0, output_json=out, output_csv=None, mode="bh-poincare")
        q.run_bh_poincare(args, q.ArrayBackend("numpy"))
        rec = json.loads(out.read_text())["records"]
        vals[es] = np.array([r["chaos_measure"] for r in rec if r["allowed"]])
        assert all(r["eigvec_w1_error_bound"] < 1e-6 for r in rec if r["allowed"])
    assert np.abs(vals["dense"] - vals["sliced"]).max() <= 1e-12


def test_sliced_certificate_detects_a_level_lost_by_the_eigensolver(monkeypatch):
    """Drop the lowest A1 eigenpair that the first interval's solver returns: it lies in that interval's owned
    range, so only the owned-count certificate can notice."""
    import qpd.slicing as slicing
    H, occ, scan, env, cell_fn, blocks = _setup(7)
    real = slicing.interval_eigh
    n_a1 = blocks[0].H.shape[0]

    def lossy(Hm, lo, hi, *a, **kw):
        e, V, r, rad = real(Hm, lo, hi, *a, **kw)
        if Hm.shape[0] == n_a1 and not np.isfinite(lo):
            return e[1:], V[:, 1:], r[1:], rad
        return e, V, r, rad

    monkeypatch.setattr(slicing, "interval_eigh", lossy)
    with pytest.raises(RuntimeError, match="own"):
        long_time_cells_sliced(blocks, cell_fn, cell_fn(scan[:, :1]).shape[0], scan, env, smooth_span=40,
                               per_interval=300, workers=1, dense_below=40)


# ----------------------------------------------------------------------------------------------------------------
# Eigenvector error bounds (qpd.longtime docstring): population-weighted and Cauchy-Schwarz forms
# ----------------------------------------------------------------------------------------------------------------

def _givens(V, rng, eps):
    """V times two layers of disjoint Givens rotations of neighbouring columns, angles uniform in [-eps, eps]: an
    orthogonal change that mixes every computed level with its neighbours."""
    R = np.array(V, copy=True)
    for start in (0, 1):
        for j in range(start, R.shape[1] - 1, 2):
            a = eps * rng.uniform(-1.0, 1.0)
            c, s = math.cos(a), math.sin(a)
            R[:, [j, j + 1]] = R[:, [j, j + 1]] @ np.array([[c, -s], [s, c]])
    return R


@pytest.mark.parametrize("eps", [1e-9, 1e-7])
def test_bounds_dominate_a_perturbation_of_every_eigenvector(eps):
    """Rotate every computed eigenvector of every sector into its neighbours: the change of every scan
    distribution and of the ergodic weights stays below the two runs' bounds added (each bounds its own distance
    to the exact result), in both forms, computed from residuals only. The weighted form is the tighter one."""
    H, occ, scan, env, cell_fn, blocks = _setup(7)
    base_p, pert = DenseProvider(blocks), DenseProvider(blocks)
    rng = np.random.default_rng(1)
    for k, b in enumerate(blocks):
        e, R = pert.values[k], _givens(pert.vectors[k], rng, eps)
        pert.vectors[k] = R
        pert.residuals[k] = np.linalg.norm(b.H @ R - R * e[None, :], axis=0)
        pert.defects[k] = orthonormality_defect(R)
        pert.radius[k] = pairing_radius(math.sqrt(math.fsum(pert.residuals[k] ** 2)), pert.defects[k],
                                        pert.norm_bound, float(np.abs(e).max()))
    pert.resolution = [2.0 * f + 1e-15 for f in pert.radius]
    tau = 1.01 * max(max(pert.resolution), max(base_p.resolution), 1e-10 * base_p.norm_bound)
    base = long_time_cells(blocks, base_p, cell_fn, scan, env, smooth_span=40, tau=tau)
    r = long_time_cells(blocks, pert, cell_fn, scan, env, smooth_span=40, tau=tau)
    change = np.abs(r["p_inf"] - base["p_inf"]).sum(axis=0)
    change_erg = np.abs(r["p_erg"] - base["p_erg"]).sum()
    assert change.min() > 0 and change_erg > 0
    for key in ("eps_scan_weighted_states", "eps_scan_states", "eps_scan_cauchy_schwarz"):
        assert np.all(change <= r[key] + base[key])
    for key in ("eps_erg_weighted", "eps_erg_cauchy_schwarz", "eps_erg"):
        assert change_erg <= r[key] + base[key]
    assert np.all(r["eps_scan_weighted_states"] < r["eps_scan_cauchy_schwarz"])
    assert r["eps_erg_weighted"] < r["eps_erg_cauchy_schwarz"]


def test_sliced_bounds_dominate_perturbed_intervals(monkeypatch):
    """Every slicing interval's vectors are rotated independently (so an interval's margins differ from the
    neighbour that owns those levels), with residuals and Kahan radii recomputed: the changes stay below the
    bounds of the slicing engine, whose ergodic term counts every group an interval uses, margins included."""
    import qpd.slicing as slicing
    from qpd.longtime import block_norm_bound
    H, occ, scan, env, cell_fn, blocks = _setup(8)
    tau = 1e-8 * block_norm_bound(blocks)
    real = slicing.interval_eigh

    def run(eps):
        def rotated(Hm, lo, hi, *a, **kw):
            e, V, r, rad = real(Hm, lo, hi, *a, **kw)
            if eps and V.shape[1] > 1:
                seed = abs(hash((float(lo) if np.isfinite(lo) else -1.0, Hm.shape[0]))) % 2 ** 32
                V = np.asfortranarray(_givens(V, np.random.default_rng(seed), eps))
                r, rad, eta = slicing.kahan_radius(Hm, e, V)
                assert eta <= 1e-10 and rad <= 0.25 * tau
            return e, V, r, rad

        monkeypatch.setattr(slicing, "interval_eigh", rotated)
        return long_time_cells_sliced(blocks, cell_fn, cell_fn(scan[:, :1]).shape[0], scan, env, smooth_span=40,
                                      per_interval=300, workers=1, dense_below=40, tau=tau)

    base, pert = run(0.0), run(1e-9)
    assert pert["intervals"] > 2
    change = np.abs(pert["p_inf"] - base["p_inf"]).sum(axis=0)
    change_erg = np.abs(pert["p_erg"] - base["p_erg"]).sum()
    assert change.min() > 0 and change_erg > 0
    assert np.all(change <= pert["eps_scan_states"] + base["eps_scan_states"])
    assert change_erg <= pert["eps_erg"] + base["eps_erg"]
    assert "eps_scan_cauchy_schwarz" not in pert          # not available without one orthonormal basis per sector


def test_bound_terms_do_not_depend_on_the_interval_plan():
    """Scan terms come from owned groups only; the ergodic term from every group an interval uses, weighted by
    that interval's own outputs. With the same vectors (dense), many intervals must reproduce one interval."""
    H, occ, scan, env, cell_fn, blocks = _setup(8)
    prov = DenseProvider(blocks)
    one = long_time_cells(blocks, prov, cell_fn, scan, env, smooth_span=40)
    many = long_time_cells(blocks, prov, cell_fn, scan, env, smooth_span=40, per_interval=300)
    assert one["intervals"] == 1 and many["intervals"] > 3
    assert np.allclose(many["eps_scan_weighted_states"], one["eps_scan_weighted_states"], rtol=1e-10, atol=0)
    for key in ("eps_erg_weighted", "S", "theta"):
        assert math.isclose(many[key], one[key], rel_tol=1e-10)


@pytest.mark.parametrize("L,span", [(5, 14), (6, 14), (7, 40)])
def test_bound_terms_match_a_direct_computation(L, span):
    """The bound formulas of the module docstring evaluated directly from full-space vectors (sector by sector,
    explicit smoothing matrix, sorted entries) equal what the interval code accumulates."""
    from qpd.longtime import matlab_smooth, _runs
    from qpd.spectral import sin_theta_bounds
    H, occ, scan, env, cell_fn, blocks = _setup(L)
    prov = DenseProvider(blocks)
    r = long_time_cells(blocks, prov, cell_fn, scan, env, smooth_span=span)
    tau, eta = r["tau"], max(prov.defects)
    gam = 1.0 / math.sqrt(1.0 - eta)
    states = np.hstack([scan, env])
    vals, bnd, coef, sizes, s2 = [], [], [], [], []
    for k, b in enumerate(blocks):
        e, V, res = prov.values[k], prov.vectors[k], prov.residuals[k]
        groups = degenerate_groups(e, tau)
        r_on = gam * res
        for g in groups:
            if g.size > 1:
                r_on[g] += 0.51 * eta * float(e[g].max() - e[g].min())
        sb = sin_theta_bounds(e, r_on, groups, r_global={0: prov.radius[k]}, edges=(-np.inf, np.inf))
        Z = b.basis @ V
        c1 = np.abs(Z.conj().T @ states) ** 2
        c2 = np.abs(Z.T @ states) ** 2 if b.paired else None
        s2.append(math.fsum(sb ** 2))
        for g, bg in zip(groups, sb):
            pop = c1[g].sum(axis=0) + (c2[g].sum(axis=0) if b.paired else 0.0)
            vals.append(e[g])
            bnd.append(bg)
            coef.append(pop)
            sizes.append((2 if b.paired else 1) * g.size)
    bnd, coef = np.array(bnd), np.array(coef)               # groups x states: |X_G^H psi|^2
    n_scan = scan.shape[1]
    a = np.sqrt(coef[:, :n_scan])
    S, theta = max(s2), float(bnd.max())
    eps_a = 2.0 * (1.0 + eta) * gam * (bnd @ a) + S + eta * (2.0 + eta) * gam ** 2 * coef[:, :n_scan].sum(axis=0)
    assert np.allclose(r["eps_scan_weighted_states"], eps_a, rtol=1e-10, atol=0)
    assert math.isclose(r["S"], S, rel_tol=1e-12) and math.isclose(r["theta"], theta, rel_tol=1e-12)
    # ergodic weights: entries sorted by value, envelope averaged over runs closer than tau, smoothed, averaged
    ent_val = np.concatenate([np.repeat(v, s // v.size) if s != v.size else v for v, s in zip(vals, sizes)])
    ent_grp = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
    order = np.argsort(ent_val, kind="stable")
    ent_val, ent_grp = ent_val[order], ent_grp[order]
    n_ent = ent_val.size
    env_pop = coef[:, n_scan:] / env.shape[1]               # per group, per envelope state
    x = np.zeros(n_ent)
    for gi in range(len(sizes)):                            # split a group's population evenly over its entries
        x[ent_grp == gi] = env_pop[gi].sum() / sizes[gi]
    runs = [np.arange(s, t) for s, t in zip(*_runs(ent_val, tau))]
    for c in runs:
        x[c] = x[c].mean()
    half = (span - (span % 2 == 0) - 1) // 2
    i = np.arange(n_ent)
    k = np.minimum(half, np.minimum(i, n_ent - 1 - i))
    W = np.zeros((n_ent, n_ent))
    for o in range(n_ent):
        W[o, o - k[o]:o + k[o] + 1] = 1.0 / (2 * k[o] + 1)
    s = W @ x
    assert np.allclose(s, matlab_smooth(x, k), rtol=1e-12, atol=1e-15)
    for c in runs:
        s[c] = s[c].mean()
    col = W.sum(axis=0)
    for c in runs:
        col[c] = col[c].mean()
    first = np.array([np.flatnonzero(ent_grp == gi)[0] for gi in range(len(sizes))])
    m1 = np.sqrt(coef[:, n_scan:]).mean(axis=1)
    m2 = coef[:, n_scan:].mean(axis=1)
    Q = float(np.dot(col[first], bnd * (2.0 * gam * m1 + bnd) + eta / (1.0 - eta) * m2))
    F = 2.0 * float(np.dot(s, bnd[ent_grp]))
    erg_a = F + eta * s.sum() + (1.0 + 2.0 * theta + 2.0 * eta) * Q
    assert math.isclose(r["eps_erg_weighted"], erg_a, rel_tol=1e-9)


@pytest.mark.parametrize("n,span", [(60, 15), (240, 41), (30, 41)])
def test_smoothing_column_sums_match_the_matrix(n, span):
    """Partial column sums (a subset of outputs) equal those of the explicit MATLAB smoothing matrix, which
    matlab_smooth applies; all outputs give column sums of 1 away from the ends and at most smoothing_l1_norm."""
    from qpd.longtime import matlab_smooth, smoothing_column_sums
    from qpd.spectral import smoothing_l1_norm
    half = (span - (span % 2 == 0) - 1) // 2
    i = np.arange(n)
    k = np.minimum(half, np.minimum(i, n - 1 - i))
    W = np.zeros((n, n))
    for a in range(n):
        W[a, a - k[a]:a + k[a] + 1] = 1.0 / (2 * k[a] + 1)
    y = np.random.default_rng(n).random(n)
    assert np.allclose(W @ y, matlab_smooth(y, k), rtol=1e-13, atol=0)
    sub = np.sort(np.random.default_rng(span).choice(n, n // 2, replace=False))
    assert np.allclose(smoothing_column_sums(sub, k[sub], n), W[sub].sum(axis=0), rtol=0, atol=1e-13)
    full = smoothing_column_sums(i, k, n)
    assert np.allclose(full, W.sum(axis=0), rtol=0, atol=1e-13)
    assert full.max() <= smoothing_l1_norm(span) + 1e-12
    if n > 4 * half:
        assert np.allclose(full[2 * half:n - 2 * half], 1.0, rtol=0, atol=1e-13)
