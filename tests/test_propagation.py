"""Checks of qpd.propagation against dense matrix exponentials and scipy's expm_multiply."""

import math

import numpy as np
import pytest
from scipy.linalg import eigh, expm
from scipy.sparse import random as sparse_random
from scipy.sparse.linalg import expm_multiply
from scipy.special import jv

from qpd.propagation import ChebyshevPropagator, chebyshev_terms, gershgorin_interval


def _random_hermitian(rng, n, density=0.2):
    A = sparse_random(n, n, density=density, random_state=rng) + 1j * sparse_random(n, n, density=density, random_state=rng)
    return ((A + A.conj().T) * 0.5).tocsr()


def test_gershgorin_interval_contains_the_spectrum():
    rng = np.random.default_rng(0)
    for _ in range(30):
        H = _random_hermitian(rng, int(rng.integers(2, 60))) * rng.uniform(0.1, 50)
        lo, hi = gershgorin_interval(H)
        ev = eigh(H.toarray(), eigvals_only=True)
        assert lo <= ev.min() + 1e-12 * max(1, abs(ev.min())) and ev.max() <= hi + 1e-12 * max(1, abs(ev.max()))


@pytest.mark.parametrize("x", [0.01, 0.7, 3.0, 20.0, 150.0, 900.0])
def test_tail_bound_dominates_the_true_bessel_tail(x):
    for tol in (1e-6, 1e-10, 1e-14):
        K, bound = chebyshev_terms(x, tol)
        true_tail = 2 * np.sum(np.abs(jv(np.arange(K, K + 4000), x)))
        assert bound <= tol
        assert true_tail <= bound * (1 + 1e-12) + 1e-300


@pytest.mark.parametrize("seed", range(10))
def test_matches_dense_exponential(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 80))
    H = _random_hermitian(rng, n) * rng.uniform(0.5, 30)
    dt = float(rng.uniform(0.01, 2.0))
    psi = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    psi /= np.linalg.norm(psi)
    prop = ChebyshevPropagator(H, dt, tol=1e-13)
    v = psi
    for _ in range(5):
        v = prop.step(v)
    ref = expm(-1j * 5 * dt * H.toarray()) @ psi
    assert np.linalg.norm(v - ref) <= prop.error_bound + 1e-12
    assert abs(np.linalg.norm(v) - 1) <= 1e-12


def test_backwards_step_inverts_forwards_step():
    rng = np.random.default_rng(3)
    H = _random_hermitian(rng, 50) * 10
    psi = rng.standard_normal(50) + 0j
    psi /= np.linalg.norm(psi)
    prop = ChebyshevPropagator(H, 0.3)
    assert prop.reversibility_error(psi, steps=20) <= 1e-12


@pytest.mark.parametrize("L", [3, 4, 6])
def test_bose_hubbard_matches_expm_multiply(L):
    import quantum_physical_distance as q
    model = q.MatrixFreeBoseHubbard(L, 2.0, q.ArrayBackend("numpy"))
    th2 = q.solve_mean_field_theta2(0.42, 0.8 * math.pi, 0.2475, 0.8, 2.0)
    psi0 = model.make_coherent_state(0.42, 0.8 * math.pi, 0.2475, th2)
    for t in (0.05, 0.7):
        new = model.propagate(psi0, t)
        H = model.sparse_hamiltonian()
        ref = expm_multiply((-1j * t) * H, psi0.ravel()).reshape(psi0.shape)
        assert np.linalg.norm(new - ref) <= 1e-11


# ----------------------------------------------------------------------------------------------------------------
# Round-trip checks of the dynamics recorded by the trajectory modes
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("paper", [False, True])
def test_kicked_rotor_inverse_step_undoes_the_step(paper):
    """_kr_step_inverse is the inverse Floquet map in both step orders: forward n steps and back returns the
    start up to rounding, and it agrees with the dense inverse U^H of the dense Floquet matrix."""
    import quantum_physical_distance as q
    m, K, n = 12, 1.5, 7
    kick, _, free = q._kr_phases(m, K)
    psi0 = q._kr_make_packet(m, 2.0, 1.0, np, paper)
    v = psi0
    for _ in range(n):
        v = q._kr_step(v, kick, free, np, paper)
    assert q._kr_round_trip(v, psi0, n, kick, free, np, paper) <= 1e-13
    U = q._kr_floquet_matrix(m, K, paper)
    w = q._kr_step(psi0, kick, free, np, paper)
    assert np.allclose(q._kr_step_inverse(w, kick, free, np, paper), U.conj().T @ (U @ psi0), atol=1e-13)


def _run_mode(tmp_path, args):
    import json
    import subprocess
    import sys
    from pathlib import Path
    out = tmp_path / "out.json"
    root = Path(__file__).resolve().parent.parent
    subprocess.run([sys.executable, str(root / "quantum_physical_distance.py"), *args, "--workers", "1",
                    "--output-json", str(out)], check=True, cwd=tmp_path, capture_output=True, text=True)
    return json.loads(out.read_text())


def test_trajectory_modes_record_their_round_trip(tmp_path):
    """kr-trajectory, kr-lyapunov and bh-trajectory end to end: the JSON parses and records the measured round
    trip (rounding near 1e-15 per state here) and its effect on W1; bh-trajectory also its rigorous truncation."""
    krt = _run_mode(tmp_path, ["--mode", "kr-trajectory", "--m", "16", "--k", "1.5", "--steps", "4"])["metadata"]
    assert len(krt["propagation"]["round_trip_errors"]) == 2
    assert max(krt["propagation"]["round_trip_errors"]) <= 1e-13 and krt["propagation"]["w1_effect_estimate"] <= 1e-12
    krl = _run_mode(tmp_path, ["--mode", "kr-lyapunov", "--m", "16", "--k", "1.5", "--pairs", "2", "--steps", "3",
                               "--bootstrap", "20", "--lam-kicks", "100"])["metadata"]
    assert 0 < krl["propagation"]["max_round_trip_error"] <= 1e-13
    bht = _run_mode(tmp_path, ["--mode", "bh-trajectory", "--regime", "chaotic", "--L", "6", "--steps", "3"])["metadata"]
    p = bht["propagation"]["L6"]
    assert max(p["round_trip_errors"]) <= 1e-12 and 0 < p["truncation_w1_bound_final"] <= 1e-11
