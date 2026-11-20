"""GPU paths (CuPy) against the CPU paths. Skipped where CuPy or a GPU is unavailable; run on a GPU node with
    python -m pytest -q tests/test_gpu.py
"""

import math

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:                                   # CuPy installed but no usable GPU
    pytest.skip("no CUDA device", allow_module_level=True)

import quantum_physical_distance as q
from qpd.propagation import ChebyshevPropagator
from qpd.spectral import bh_symmetric_eig, dense_hermitian_eig, kr_parity_eig


def test_dense_hermitian_eig_gpu_matches_cpu():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((300, 300))
    A = A + A.T
    e_c, v_c, r_c = dense_hermitian_eig(A)
    e_g, v_g, r_g = dense_hermitian_eig(A, xp=cp)
    assert np.allclose(e_c, e_g, atol=1e-10)
    assert r_g.max() <= 1e-10


def test_kr_parity_eig_gpu_matches_cpu():
    m, K = 10, 1.5
    N = m * m
    _, h, free = q._kr_phases(m, K)
    cpu = kr_parity_eig(N, h, free)
    gpu = kr_parity_eig(N, h, free, xp=cp)
    for c, g in zip(cpu, gpu):
        assert np.allclose(np.sort(np.angle(c[1])), np.sort(np.angle(g[1])), atol=1e-12)
        assert g[3].max() <= 1e-12


def test_bh_symmetric_eig_gpu_matches_cpu():
    L = 5
    model = q.MatrixFreeBoseHubbard(L, 2.0, q.ArrayBackend("numpy"))
    phys = np.flatnonzero(model.mask.ravel())
    N = model.N
    n1, n2 = np.unravel_index(phys, (N + 1, N + 1))
    occ = np.stack([n1, n2, N - n1 - n2])
    H = model.sparse_hamiltonian()[phys][:, phys].tocsr()
    E_c, _, _, _ = bh_symmetric_eig(H, occ)
    E_g, _, res_g, _ = bh_symmetric_eig(H, occ, xp=cp)
    assert np.allclose(E_c, E_g, atol=1e-10)
    assert res_g.max() <= 1e-10


def test_chebyshev_gpu_matches_cpu():
    import cupyx.scipy.sparse as cps
    rng = np.random.default_rng(1)
    from scipy.sparse import random as sparse_random
    A = sparse_random(200, 200, density=0.05, random_state=rng)
    H = ((A + A.T) * 0.5).tocsr()
    psi = rng.standard_normal(200) + 0j
    psi /= np.linalg.norm(psi)
    cpu = ChebyshevPropagator(H, 0.7).step(psi)
    gpu = ChebyshevPropagator(cps.csr_matrix(H), 0.7, xp=cp).step(cp.asarray(psi)).get()
    assert np.linalg.norm(cpu - gpu) <= 1e-12


def test_dense_provider_gpu_matches_cpu():
    from qpd.longtime import DenseProvider, SectorBlock, long_time_cells
    from qpd.spectral import bh_sector_blocks
    L = 6
    model = q.MatrixFreeBoseHubbard(L, 2.0, q.ArrayBackend("numpy"))
    phys = np.flatnonzero(model.mask.ravel())
    N = model.N
    n1, n2 = np.unravel_index(phys, (N + 1, N + 1))
    H = model.sparse_hamiltonian()[phys][:, phys].tocsr()
    blocks = [SectorBlock(lab, B, Hb, lab == "E") for lab, B, Hb in bh_sector_blocks(H, np.stack([n1, n2, N - n1 - n2]))]
    rng = np.random.default_rng(0)
    scan = rng.standard_normal((len(phys), 5)) + 1j * rng.standard_normal((len(phys), 5))
    scan /= np.linalg.norm(scan, axis=0)
    cell = lambda U: U[:200]
    a = long_time_cells(blocks, DenseProvider(blocks), cell, scan)
    b = long_time_cells(blocks, DenseProvider(blocks, xp=cp), cell, scan, tau=a["tau"])
    assert np.abs(a["p_inf"] - b["p_inf"]).max() <= 1e-10
