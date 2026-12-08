#!/usr/bin/env python3
"""Physical distance between quantum states (Z. Wang, Y. Wang and B. Wu, Phys. Rev. E 103, 042209 (2021)):
models, computations and command line.

Computes the physical distance (the Wasserstein-1 distance between distributions over Planck cells or S^z
configurations), its time dependence and infinite-time chaos measures for a kicked rotor, a three-site Bose-Hubbard
ring and an XXZ chain. Distances use the exact network-simplex W1 solver by default; the matrix-free FFT Sinkhorn
solver is an optional approximation, reported with certified lower and upper bounds on the exact W1, rounding
included.

Supported Modes (--mode):
  1. kr-trajectory : Quantum kicked rotor physical distance for one packet pair.
  2. kr-lyapunov   : Ensemble growth rate of the distance (Eq. 11 over finite times), with error bars and the
                     classical rate of the same pairs.
  3. kr-poincare   : Quantum kicked rotor phase-space Poincare section and chaos measure scan.
  4. bh-trajectory : 3-site Bose-Hubbard distance dynamics across particle numbers (exact propagation).
  5. bh-initial    : Exact t = 0 distance between the Fig. 6 coherent states for a list of L.
  6. bh-poincare   : 3-site Bose-Hubbard quantum Poincare section (exact rho_inf, energy-shell reference).
  7. spin-chain    : XXZ chain level statistics (Fig. 8) and exact chaos measure (Fig. 9).
  8. all           : Runs the kicked-rotor and Bose-Hubbard scaling suite.

--paper-conventions switches every mode to the authors' code conventions (docs/PAPER_COMPARISON.md) so the
published figures can be compared 1:1; without it the code follows the paper's text.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple

import numpy as np
from scipy.fft import fftn, ifftn
from scipy.linalg import schur
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.special import gammaln

from qpd.resources import require
from qpd.spectral import (EIGH_LABEL, EIGH_PEAK, bh_sector_blocks, bh_symmetric_eig, cross_sector_splittings,
                          degenerate_groups, dense_hermitian_eig, eigh_driver, kr_embed, kr_parity_eig,
                          orthonormality_defect, pairing_radius, sin_theta_bounds)


# ==============================================================================
# 1. Compute Backend (CPU NumPy/SciPy or GPU CuPy)
# ==============================================================================

class ArrayBackend:
    """Unified CPU (NumPy/SciPy) and GPU (CuPy) array & FFT adapter."""

    def __init__(self, backend_name: str = "auto", device_id: int | None = None):
        if backend_name == "auto":
            backend_name = "cupy" if self._cupy_available() else "numpy"
        if backend_name == "numpy":
            self.name = "numpy"
            self.xp = np
            self._fftn = fftn
            self._ifftn = ifftn
            self.device = "CPU"
        elif backend_name == "cupy":
            import cupy as cp
            if device_id is not None:
                cp.cuda.Device(device_id).use()
            self.name = "cupy"
            self.xp = cp
            self._fftn = cp.fft.fftn
            self._ifftn = cp.fft.ifftn
            dev_idx = cp.cuda.runtime.getDevice()
            props = cp.cuda.runtime.getDeviceProperties(dev_idx)
            dev_name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
            self.device = f"cuda:{dev_idx} ({dev_name})"
        else:
            raise ValueError(f"Unknown backend: {backend_name}")

    @staticmethod
    def _cupy_available() -> bool:
        try:
            import cupy as cp
            return cp.cuda.runtime.getDeviceCount() > 0
        except Exception:
            return False

    def asarray(self, x: Any, dtype=None) -> Any:
        dtype = self.xp.float64 if dtype is None else dtype
        return self.xp.asarray(x, dtype=dtype)

    def to_numpy(self, x: Any) -> np.ndarray:
        return self.xp.asnumpy(x) if self.name == "cupy" else np.asarray(x)

    def scalar(self, x: Any) -> float:
        return float(self.xp.asnumpy(x)) if self.name == "cupy" else float(x)

    def fftn(self, x: Any, axes=None) -> Any:
        return self._fftn(x, axes=axes)

    def ifftn(self, x: Any, axes=None) -> Any:
        return self._ifftn(x, axes=axes)

    def synchronize(self) -> None:
        if self.name == "cupy":
            self.xp.cuda.Stream.null.synchronize()


def _code_fingerprint() -> dict[str, Any]:
    """SHA-256 of this file and of every qpd engine."""
    here = Path(__file__).resolve().parent
    engines = sorted((here / "qpd").glob("*.py"))
    return {"code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "engine_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in engines}}


def _provenance(args: argparse.Namespace) -> dict[str, Any]:
    """Records exactly how a result file was produced: all CLI arguments and hashes of this file and the qpd engines."""
    return {
        "code_file": Path(__file__).name,
        **_code_fingerprint(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }


# ------------------------------------------------------------------------------
# One run split over several jobs (--shard i/n --shard-dir DIR, then --shard-dir DIR alone)
# ------------------------------------------------------------------------------
# kr-poincare splits its scan points (each part repeats the eigendecomposition and solves its share of the W1
# problems, which dominate at large m); bh-poincare with --eigensolver sliced splits its slicing intervals (the
# eigenpairs, which dominate there). A part writes DIR/part_<i>_of_<n>.<json|pkl> and no result file. The run
# without --shard reads all n parts and writes the result file; it refuses parts made by other code, with other
# settings (the arguments listed below), or an incomplete set. Part files in .pkl format are Python pickles: load
# only parts written by your own jobs.

_PART_ARGS = {"kr-poincare": ("m", "k", "scan_stride", "solver", "support_tol", "finite_time_average", "steps",
                              "paper_conventions", "epsilon", "no_certify"),
              "bh-poincare": ("L", "c_ratio", "energy_target", "n2_init", "bh_grid", "erg_smooth", "slice_size",
                              "eigensolver", "paper_conventions", "support_tol")}


def _parse_shard(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise SystemExit(f"--shard {text!r}: expected i/n with 0 <= i < n, e.g. 0/4") from None
    if n < 1 or not 0 <= i < n:
        raise SystemExit(f"--shard {text!r}: expected i/n with 0 <= i < n, e.g. 0/4")
    return i, n


def _part_args(args: argparse.Namespace) -> dict[str, Any]:
    return {k: getattr(args, k, None) for k in _PART_ARGS[args.mode]}


def _part_path(shard_dir: Path, shard: tuple[int, int], suffix: str) -> Path:
    return shard_dir / f"part_{shard[0]}_of_{shard[1]}{suffix}"


def _write_part(args: argparse.Namespace, payload: dict[str, Any], suffix: str) -> Path:
    """Writes a part atomically (a crash leaves no half-written part that could be assembled)."""
    import pickle
    import socket
    shard, shard_dir = _parse_shard(args.shard), Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    payload = {**payload, "shard": list(shard), "mode": args.mode, "part_args": _part_args(args),
               "code": _code_fingerprint(), "host": socket.gethostname(), "provenance": _provenance(args)}
    path = _part_path(shard_dir, shard, suffix)
    tmp = path.with_name(path.name + ".tmp")
    if suffix == ".json":
        tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    else:
        with open(tmp, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    print(f"[+] Part {shard[0]} of {shard[1]} saved to {path}; run the same command with --shard-dir and without "
          f"--shard once all {shard[1]} parts exist")
    return path


def _read_parts(args: argparse.Namespace, suffix: str) -> list[dict[str, Any]]:
    """All parts of a split run from --shard-dir, checked against this run (module comment above)."""
    import pickle
    shard_dir = Path(args.shard_dir)
    files = sorted(shard_dir.glob(f"part_*_of_*{suffix}"))
    if not files:
        raise SystemExit(f"--shard-dir {shard_dir}: no part_*_of_*{suffix} files; run the parts first (--shard i/n)")
    split = {}
    for f in files:
        i, n = f.name[len("part_"):-len(suffix)].split("_of_")
        split.setdefault(int(n), []).append(int(i))
    if len(split) != 1:
        raise SystemExit(f"--shard-dir {shard_dir}: parts of different splits {sorted(split)}; keep one")
    (n, have), = split.items()
    if sorted(have) != list(range(n)):
        raise SystemExit(f"--shard-dir {shard_dir}: parts {sorted(have)} of {n}; every part 0..{n - 1} is needed")
    parts = []
    for i in range(n):
        path = _part_path(shard_dir, (i, n), suffix)
        if suffix == ".json":
            part = json.loads(path.read_text(encoding="utf-8"))
        else:
            with open(path, "rb") as f:
                part = pickle.load(f)
        for what, mine, theirs in (("mode", args.mode, part.get("mode")), ("settings", _part_args(args),
                                   part.get("part_args")), ("code", _code_fingerprint(), part.get("code"))):
            if mine != theirs:
                raise SystemExit(f"{path}: made with different {what} than this run ({theirs} vs {mine}); "
                                 f"all parts and the assembly must use the same code and settings")
        parts.append(part)
    print(f"  assembling {n} parts from {shard_dir}")
    return parts


def _export_outputs(args: argparse.Namespace, metadata: dict[str, Any], records: list[dict[str, Any]]) -> None:
    """Exports experiment records to CSV and/or JSON if paths are provided."""
    if args.output_csv and records:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = []
        seen = set()
        for r in records:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        print(f"[+] Saved CSV results to: {args.output_csv}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"metadata": {**metadata, "provenance": _provenance(args)}, "records": records}
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[+] Saved JSON results to: {args.output_json}")


# ==============================================================================
# 2. Kantorovich-Reduced, Epsilon-Annealed Matrix-Free FFT Optimal Transport
# ==============================================================================

@dataclass(frozen=True)
class GridGeometry:
    shape: Tuple[int, ...]
    spacings: Tuple[float, ...]
    periodic_axes: Tuple[int, ...]


class MultiScaleFFTKernel:
    """Matrix-free multidimensional convolution kernel for arbitrary d-dimensional
    grids with arbitrary periodic and non-periodic axes. Memory complexity: O(N).
    """

    def __init__(self, geometry: GridGeometry, backend: ArrayBackend):
        self.geometry = geometry
        self.backend = backend
        self.xp = backend.xp
        self.periodic_axes = set(geometry.periodic_axes)
        self.fft_shape = tuple(
            n if axis in self.periodic_axes else 2 * n - 1
            for axis, n in enumerate(geometry.shape)
        )
        self.cost_grid = self._build_cost_grid()
        self.max_cost = self.backend.scalar(self.xp.max(self.cost_grid))
        self._cache: dict[float, Tuple[Any, Any]] = {}

    def _axis_displacements(self, axis: int) -> Any:
        n = self.geometry.shape[axis]
        spacing = self.geometry.spacings[axis]
        if axis in self.periodic_axes:
            raw = self.xp.arange(n, dtype=self.xp.float64)
            signed = self.xp.where(raw <= n / 2, raw, raw - n)
        else:
            size = 2 * n - 1
            raw = self.xp.arange(size, dtype=self.xp.float64)
            signed = self.xp.where(raw <= n - 1, raw, raw - size)
        return signed * spacing

    def _build_cost_grid(self) -> Any:
        grids = self.xp.meshgrid(
            *[self._axis_displacements(axis) for axis in range(len(self.geometry.shape))],
            indexing="ij",
            sparse=True,
        )
        squared = self.xp.zeros(self.fft_shape, dtype=self.xp.float64)
        for g in grids:
            squared = squared + g ** 2
        return self.xp.sqrt(squared)

    def get_kernels(self, epsilon: float) -> Tuple[Any, Any]:
        """FFTs of K = exp(-C/eps) and C*K. Only the current eps is kept, since the annealing schedule never returns
        to an earlier eps."""
        eps_key = round(float(epsilon), 8)
        if eps_key not in self._cache:
            self._cache.clear()
            K = self.xp.exp(-self.cost_grid / epsilon)
            CK = self.cost_grid * K
            self._cache[eps_key] = (self.backend.fftn(K), self.backend.fftn(CK))
        return self._cache[eps_key]

    def _pad(self, x: Any) -> Any:
        if self.fft_shape == self.geometry.shape:
            return x
        padded = self.xp.zeros(self.fft_shape, dtype=self.xp.float64)
        slices = tuple(slice(0, n) for n in self.geometry.shape)
        padded[slices] = x
        return padded

    def _crop(self, x: Any) -> Any:
        if self.fft_shape == self.geometry.shape:
            return x
        slices = tuple(slice(0, n) for n in self.geometry.shape)
        return x[slices]

    def apply_kernel_raw(self, x: Any, epsilon: float) -> Any:
        k_hat, _ = self.get_kernels(epsilon)
        conv = self.backend.ifftn(k_hat * self.backend.fftn(self._pad(x))).real
        return self._crop(conv)

    def apply_kernel(self, x: Any, epsilon: float) -> Any:
        cropped = self.apply_kernel_raw(x, epsilon)
        peak = self.xp.max(cropped)
        floor = self.xp.maximum(peak * 1e-15, 1e-300)
        return self.xp.maximum(cropped, floor)

    def apply_cost_kernel(self, x: Any, epsilon: float) -> Any:
        _, ck_hat = self.get_kernels(epsilon)
        conv = self.backend.ifftn(ck_hat * self.backend.fftn(self._pad(x))).real
        return self.xp.maximum(self._crop(conv), 0.0)


def _sinkhorn_core(
    a_dev: Any,
    b_dev: Any,
    kernel: MultiScaleFFTKernel,
    target_eps: float,
    start_eps: float = 0.5,
    anneal_factor: float = 0.85,
    max_iter: int = 1500,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """Epsilon-annealed FFT Sinkhorn solver.

    At each annealing stage, checks that >= 99% of the marginal mass is carried by Gibbs kernel values above the
    float64 FFT noise floor (1e-12 * peak). If a smaller epsilon makes long-distance transport underflow, annealing
    stops at the last valid stage, so effective_eps can be larger than the target. Returns the scalings (u, v) of
    the approximate plan diag(u) K diag(v) and that plan's transport cost, which is not an exact W_1.
    """
    backend = kernel.backend
    xp = backend.xp

    schedule = []
    curr = max(start_eps, target_eps, kernel.max_cost / 8.0)
    while curr > target_eps * 1.01:
        schedule.append(curr)
        curr *= anneal_factor
    schedule.append(target_eps)

    u = xp.ones_like(a_dev)
    v = xp.ones_like(b_dev)
    total_iters = 0
    best: dict[str, Any] | None = None

    for idx, eps in enumerate(schedule):
        is_final = (idx == len(schedule) - 1)
        stage_tol = tol if is_final else max(tol * 10.0, 1e-4)
        stage_max_iter = max_iter if is_final else 200
        u_prev = u.copy()
        v_prev = v.copy()
        stage_err = math.inf

        for it in range(1, stage_max_iter + 1):
            total_iters += 1
            kv = kernel.apply_kernel(v, eps)
            u = a_dev / kv
            ku = kernel.apply_kernel(u, eps)
            v = b_dev / ku

            if it % 10 == 0 or it == stage_max_iter:
                u_max = backend.scalar(xp.max(u))
                v_max = backend.scalar(xp.max(v))
                if u_max > 0 and v_max > 0:
                    scale = math.sqrt(u_max / v_max)
                    if 1e-100 < scale < 1e100:
                        u = u / scale
                        v = v * scale

                row = u * kernel.apply_kernel(v, eps)
                stage_err = backend.scalar(xp.sum(xp.abs(row - a_dev)))
                if stage_err <= stage_tol:
                    break

        # Verify how much mass is carried by real (un-clamped) FFT kernel values > 1e-12 * peak
        kv_raw = kernel.apply_kernel_raw(v, eps)
        peak_kv = backend.scalar(xp.max(kv_raw))
        kv_valid = xp.where(kv_raw > peak_kv * 1e-12, kv_raw, 0.0)
        real_mass = backend.scalar(xp.sum(u * kv_valid))

        if real_mass >= 0.99 and stage_err <= 1e-2:
            best = {
                "u": u.copy(),
                "v": v.copy(),
                "effective_eps": eps,
                "plan_cost": backend.scalar(xp.sum(u * kernel.apply_cost_kernel(v, eps))),
                "converged": stage_err <= stage_tol,
                "marginal_error": stage_err,
            }
        else:
            # Float64 FFT underflow detected at this epsilon; keep the last valid stage
            u = u_prev
            v = v_prev
            break

    if best is None:
        eps0 = schedule[0]
        best = {
            "u": u,
            "v": v,
            "effective_eps": eps0,
            "plan_cost": backend.scalar(xp.sum(u * kernel.apply_cost_kernel(v, eps0))),
            "converged": False,
            "marginal_error": math.inf,
        }
    best["iterations"] = total_iters
    return best


def _pairwise_cost(coords_a: np.ndarray, coords_b: np.ndarray, geometry: GridGeometry) -> np.ndarray:
    """Ground distances between two sets of grid cells (Euclidean, minimum image on periodic axes)."""
    sq_dist = np.zeros((len(coords_a), len(coords_b)), dtype=np.float64)
    for axis, (n, spacing) in enumerate(zip(geometry.shape, geometry.spacings)):
        diff = np.abs(coords_a[:, axis, None] - coords_b[None, :, axis])
        if axis in geometry.periodic_axes:
            diff = np.minimum(diff, n - diff)
        sq_dist += (diff * spacing) ** 2
    return np.sqrt(sq_dist)


def _grid_axes(geometry: GridGeometry) -> Tuple[Tuple[int, ...], Tuple[float, ...], Tuple[bool, ...]]:
    """shape, spacings and per-axis periodicity of a grid, as qpd.transport takes them."""
    periodic = tuple(axis in set(geometry.periodic_axes) for axis in range(len(geometry.shape)))
    return tuple(geometry.shape), tuple(geometry.spacings), periodic


def compute_physical_distance_w1(
    p1: Any,
    p2: Any,
    kernel: MultiScaleFFTKernel,
    target_eps: float | None = None,
    use_kr_reduction: bool = True,
    max_iter: int = 1500,
    tol: float = 1e-7,
    certify: bool = True,
) -> dict[str, Any]:
    """Approximate W_1: exact Kantorovich-Rubinstein (KR) common-mass removal,
        W_1(p1, p2) = M_diff * W_1((p1 - min(p1,p2))/M_diff, (p2 - min(p1,p2))/M_diff),
    followed by epsilon-annealed matrix-free FFT Sinkhorn.

    The entropic plan over-estimates W_1 when the distances being resolved are comparable to epsilon, so by
    default the answer is certified by qpd.transport.plan_bounds from the Sinkhorn potentials eps*log(u) and the
    plan u_i exp(-C_ij/eps) v_j, recomputed from the exact distances (no FFT): the exact W_1 of the given float64
    distributions lies in [physical_dist_lower, physical_dist_upper], rounding included, and physical_dist is the
    midpoint (0 if the distributions differ by at most 1e-15 in total, with the interval from the moving mass).
    With certify=False, physical_dist is the cost of the Sinkhorn plan, without any guarantee.
    The certificate costs O(sources x sinks) per distance. target_eps defaults to 0.1 x the smallest grid spacing.
    """
    from qpd.transport import plan_bounds

    backend = kernel.backend
    xp = backend.xp
    if target_eps is None:
        target_eps = 0.1 * min(kernel.geometry.spacings)
    backend.synchronize()
    t0 = time.perf_counter()

    a = backend.asarray(p1)
    b = backend.asarray(p2)
    a = a / xp.sum(a)
    b = b / xp.sum(b)

    if use_kr_reduction:
        common = xp.minimum(a, b)
        a_rem = a - common
        b_rem = b - common
        m_diff = backend.scalar(xp.sum(a_rem))
        if m_diff <= 1e-15:
            # nothing to transport beyond rounding: the bound from the moving mass alone
            cert = plan_bounds(backend.to_numpy(p1), backend.to_numpy(p2), *_grid_axes(kernel.geometry))
            backend.synchronize()
            return {
                "physical_dist": 0.0,
                "physical_dist_lower": cert["lower"],
                "physical_dist_upper": cert["upper"],
                "certified_gap": cert["upper"] - cert["lower"],
                "moving_mass": m_diff,
                "effective_eps": target_eps,
                "converged": True,
                "iterations": 0,
                "marginal_error": 0.0,
                "seconds": time.perf_counter() - t0,
            }
        a_norm = a_rem / m_diff
        b_norm = b_rem / m_diff
    else:
        m_diff = 1.0
        a_norm = a
        b_norm = b

    res = _sinkhorn_core(a_norm, b_norm, kernel, target_eps=target_eps, max_iter=max_iter, tol=tol)
    backend.synchronize()
    out: dict[str, Any] = {
        "physical_dist": m_diff * res["plan_cost"],
        "moving_mass": m_diff,
        "effective_eps": res["effective_eps"],
        "converged": res["converged"],
        "iterations": res["iterations"],
        "marginal_error": res["marginal_error"],
    }
    if certify:
        eps = res["effective_eps"]
        with np.errstate(divide="ignore", invalid="ignore"):
            lu = np.log(backend.to_numpy(res["u"]).ravel())
            lv = np.log(backend.to_numpy(res["v"]).ravel())
        lu[~np.isfinite(lu)] = -np.inf          # cells without a usable scaling carry no plan and no potential
        lv[~np.isfinite(lv)] = -np.inf

        def sinkhorn_plan(src: np.ndarray, snk: np.ndarray, cost: np.ndarray) -> np.ndarray:
            return np.exp(np.minimum(lu[src, None] + lv[None, snk] - cost / eps, 700.0))

        cert = plan_bounds(backend.to_numpy(p1), backend.to_numpy(p2), *_grid_axes(kernel.geometry),
                           potentials=eps * lu, plan_block=sinkhorn_plan)
        lower, upper = cert["lower"], cert["upper"]
        out["physical_dist"] = 0.5 * (lower + upper)
        out["physical_dist_lower"] = lower
        out["physical_dist_upper"] = upper
        out["certified_gap"] = upper - lower
        if upper - lower > 0.05 * upper:
            print(f"  [!] Sinkhorn certificate is loose ({100 * (upper - lower) / upper:.1f}% of the upper bound); "
                  f"use --solver exact or a smaller --epsilon.")
    out["seconds"] = time.perf_counter() - t0
    return out


def compute_physical_distance_w1_exact(p1: Any, p2: Any, kernel: Any, support_tol: float = 0.0) -> dict[str, Any]:
    """Exact W_1 on the grid of `kernel.geometry`, with a certificate lower <= W_1 <= upper (qpd.transport).

    Column generation on a sparse network simplex, closed by a full dual check, so every cell enters (no tail
    cut: support_tol is accepted for signature compatibility and ignored) and memory grows linearly with the
    number of cells. physical_dist is the cost of the optimal plan; lower and upper bracket the exact value.
    """
    from qpd.transport import grid_w1

    geometry = kernel.geometry
    periodic = tuple(axis in set(geometry.periodic_axes) for axis in range(len(geometry.shape)))
    res = grid_w1(kernel.backend.to_numpy(p1), kernel.backend.to_numpy(p2), geometry.shape, geometry.spacings, periodic)
    return {
        "physical_dist": res["value"],
        "physical_dist_lower": res["lower"],
        "physical_dist_upper": res["upper"],
        "certified_gap": res["upper"] - res["lower"],
        "moving_mass": res["moving_mass"],
        "effective_eps": 0.0,
        "converged": res["converged"],
        "iterations": res["pivots"],
        "cg_rounds": res["rounds"],
        "arcs": res["arcs"],
        "marginal_error": 0.0,
        "truncation_bound": 0.0,
        "active_sources": res["active_sources"],
        "active_sinks": res["active_sinks"],
        "seconds": res["seconds"],
    }


def compute_physical_distance_w1_dense(
    p1: Any,
    p2: Any,
    kernel: MultiScaleFFTKernel,
    support_tol: float = 1e-14,
    max_iter: int = 2_000_000,
) -> dict[str, Any]:
    """Reference solver (--solver exact-dense): W_1 by POT's dense network simplex after KR common-mass removal.
    Stores an (active sources) x (active sinks) cost matrix; cells whose mass difference is at most support_tol
    are dropped. physical_dist is m_diff times the optimal cost of the truncated, renormalised problem;
    truncation_bound = max_cost * (dropped mass) bounds the effect of the truncation on it (triangle inequality).
    [physical_dist_lower, physical_dist_upper] is certified by qpd.transport.plan_bounds from POT's plan and dual
    potentials on the full, untruncated problem, so it contains the exact W_1 of the given float64
    distributions with the truncation and all rounding included, even if the simplex stopped early.
    """
    import ot  # Python Optimal Transport (Network Simplex LP)
    from qpd.transport import plan_bounds

    t0 = time.perf_counter()
    p1_np = np.asarray(kernel.backend.to_numpy(p1), dtype=np.float64)
    p2_np = np.asarray(kernel.backend.to_numpy(p2), dtype=np.float64)
    a = p1_np.ravel().copy()
    b = p2_np.ravel().copy()
    sum_a = float(np.sum(a))
    sum_b = float(np.sum(b))
    if sum_a > 0:
        a /= sum_a
    if sum_b > 0:
        b /= sum_b

    # 1. Exact Kantorovich-Rubinstein common-mass removal
    common = np.minimum(a, b)
    a_rem = a - common
    b_rem = b - common
    m_diff = float(np.sum(a_rem))
    if m_diff <= 1e-15:
        # nothing to transport beyond rounding: the bound from the moving mass alone
        cert = plan_bounds(p1_np, p2_np, *_grid_axes(kernel.geometry))
        return {
            "physical_dist": 0.0,
            "physical_dist_lower": cert["lower"],
            "physical_dist_upper": cert["upper"],
            "certified_gap": cert["upper"] - cert["lower"],
            "moving_mass": m_diff,
            "effective_eps": 0.0,
            "converged": True,
            "iterations": 0,
            "marginal_error": 0.0,
            "truncation_bound": 0.0,
            "active_sources": 0,
            "active_sinks": 0,
            "seconds": time.perf_counter() - t0,
        }

    # 2. Active support: cells above support_tol
    if support_tol > 0:
        idx_a = np.flatnonzero(a_rem > support_tol)
        idx_b = np.flatnonzero(b_rem > support_tol)
    else:
        idx_a = np.flatnonzero(a_rem > 0)
        idx_b = np.flatnonzero(b_rem > 0)

    dropped_a = float(m_diff - np.sum(a_rem[idx_a]))
    dropped_b = float(m_diff - np.sum(b_rem[idx_b]))
    # |W1(a_rem/m, b_rem/m) - W1(a_sub, b_sub)| <= max_cost * (dropped_a + dropped_b) / m_diff by the triangle
    # inequality, hence max_cost * (dropped_a + dropped_b) for physical_dist = m_diff * W1(a_sub, b_sub)
    trunc_bound = float(kernel.max_cost * (dropped_a + dropped_b))

    a_sub = a_rem[idx_a] / np.sum(a_rem[idx_a])
    b_sub = b_rem[idx_b] / np.sum(b_rem[idx_b])

    # 3. Exact pairwise Euclidean distance matrix on active coordinates
    coords_a = np.column_stack(np.unravel_index(idx_a, kernel.geometry.shape))
    coords_b = np.column_stack(np.unravel_index(idx_b, kernel.geometry.shape))
    cost_matrix = _pairwise_cost(coords_a, coords_b, kernel.geometry)
    plan, ot_log = ot.emd(a_sub, b_sub, cost_matrix, numItermax=max_iter, log=True)
    w1_sub = float(ot_log["cost"])
    converged = ot_log["warning"] is None
    if not converged:
        print(f"  [!] Network simplex stopped before optimality ({ot_log['warning']}); "
              f"the certified interval still holds but may be wide.")

    # 4. Certificate on the full problem from POT's plan and its source potentials
    n_cells = a.size
    potentials = np.full(n_cells, np.nan)
    potentials[idx_a] = ot_log["u"]
    row_of, col_of = np.full(n_cells, -1, np.int64), np.full(n_cells, -1, np.int64)
    row_of[idx_a] = np.arange(idx_a.size)
    col_of[idx_b] = np.arange(idx_b.size)

    def dense_plan(src: np.ndarray, snk: np.ndarray, cost: np.ndarray) -> np.ndarray:
        rows, cols = row_of[src], col_of[snk]
        block = np.zeros((src.size, snk.size))
        ri, ci = np.flatnonzero(rows >= 0), np.flatnonzero(cols >= 0)
        if ri.size and ci.size:
            block[np.ix_(ri, ci)] = plan[np.ix_(rows[ri], cols[ci])]
        return block

    cert = plan_bounds(p1_np, p2_np, *_grid_axes(kernel.geometry), potentials=potentials, plan_block=dense_plan)
    elapsed = time.perf_counter() - t0

    return {
        "physical_dist": m_diff * w1_sub,
        "physical_dist_lower": cert["lower"],
        "physical_dist_upper": cert["upper"],
        "certified_gap": cert["upper"] - cert["lower"],
        "moving_mass": m_diff,
        "effective_eps": 0.0,
        "converged": converged,
        "iterations": 0,
        "marginal_error": 0.0,
        "truncation_bound": trunc_bound,
        "active_sources": len(idx_a),
        "active_sinks": len(idx_b),
        "seconds": elapsed,
    }


def compute_w1(p1: Any, p2: Any, kernel: MultiScaleFFTKernel, args: argparse.Namespace) -> dict[str, Any]:
    """Dispatches to the exact certified solver (default), the dense reference, or the certified Sinkhorn approximation."""
    solver = getattr(args, "solver", "exact")
    if solver == "exact":
        return compute_physical_distance_w1_exact(p1, p2, kernel)
    if solver == "exact-dense":
        return compute_physical_distance_w1_dense(p1, p2, kernel, support_tol=getattr(args, "support_tol", 1e-14))
    return compute_physical_distance_w1(p1, p2, kernel, target_eps=getattr(args, "epsilon", None),
                                        certify=not getattr(args, "no_certify", False))


def _parallel_map(fn: Any, tasks: list[Any], workers: int) -> list[Any]:
    """Maps fn over tasks in order, in worker processes when workers > 1 (cores shared out among them)."""
    if workers <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    workers = min(workers, len(tasks))
    with ProcessPoolExecutor(max_workers=workers, initializer=_w1_worker_init,
                             initargs=(max(1, get_adaptive_workers(None) // workers),)) as executor:
        return list(executor.map(fn, tasks, chunksize=max(1, len(tasks) // (8 * workers))))


def _run_key(args: argparse.Namespace) -> str:
    """Identifies a run: every argument except outputs and parallelism, plus the code and engine hashes. Checkpoint
    entries written by any other run (or other code) therefore never match."""
    skip = {"output_csv", "output_json", "workers", "checkpoint"}
    payload = {k: (str(v) if isinstance(v, Path) else v) for k, v in sorted(vars(args).items()) if k not in skip}
    prov = _provenance(args)
    blob = json.dumps([payload, prov["code_sha256"], prov["engine_sha256"]], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _w1_worker_init(threads: int) -> None:
    """Worker processes share the cores: numba and BLAS threads per worker (threadpoolctl, if installed)."""
    try:
        import numba
        numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
    except (ImportError, ValueError):
        pass
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(threads)
    except ImportError:
        pass


def _w1_batch(items: list[Tuple[str, np.ndarray, np.ndarray, GridGeometry]], args: argparse.Namespace) -> list[dict[str, Any]]:
    """Exact W1 for independent (label, p, q, geometry) items in worker processes; results in input order.

    With --checkpoint FILE every finished item is appended to FILE as a JSON line keyed by the run and the label,
    and a restarted run reuses them, so a wall-time limit loses at most the solves in progress.
    """
    tasks = [(np.asarray(p, np.float64).ravel(), np.asarray(q, np.float64).ravel(), g.shape, g.spacings,
              g.periodic_axes, 0.0) for _, p, q, g in items]
    path = getattr(args, "checkpoint", None)
    run = _run_key(args)
    keys = [f"{run}:{label}" for label, _, _, _ in items]
    done: dict[str, Any] = {}
    if path and Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["key"]] = rec["result"]
    results: list[Any] = [done.get(k) for k in keys]
    todo = [i for i, r in enumerate(results) if r is None]

    def finish(i: int, res: dict[str, Any]) -> None:
        results[i] = res
        if path:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": keys[i], "result": res}, default=lambda o: o.item()) + "\n")

    workers = max(1, min(get_adaptive_workers(getattr(args, "workers", None)), len(todo)))
    if workers == 1:
        for i in todo:
            finish(i, _exact_w1_on_grid(tasks[i]))
    else:
        cores = get_adaptive_workers(None)
        with ProcessPoolExecutor(max_workers=workers, initializer=_w1_worker_init,
                                 initargs=(max(1, cores // workers),)) as executor:
            futures = {executor.submit(_exact_w1_on_grid, tasks[i]): i for i in todo}
            for fut in as_completed(futures):
                finish(futures[fut], fut.result())
    return results


def _exact_w1_on_grid(task: Tuple[np.ndarray, np.ndarray, Tuple[int, ...], Tuple[float, ...], Tuple[int, ...], float]) -> dict[str, Any]:
    """Worker: exact W_1 between two distributions on a grid given by (shape, spacings, periodic axes)."""
    p1, p2, shape, spacings, periodic, support_tol = task
    kernel = _GridOnlyKernel(GridGeometry(shape, spacings, periodic))
    return compute_physical_distance_w1_exact(p1.reshape(shape), p2.reshape(shape), kernel, support_tol=support_tol)


class _GridOnlyKernel:
    """Minimal stand-in for MultiScaleFFTKernel when only the exact solver is needed (no FFT grids built)."""

    def __init__(self, geometry: GridGeometry):
        self.geometry = geometry
        self.periodic_axes = set(geometry.periodic_axes)
        self.backend = ArrayBackend("numpy")
        half = [(n // 2 if axis in self.periodic_axes else n - 1) * h
                for axis, (n, h) in enumerate(zip(geometry.shape, geometry.spacings))]
        self.max_cost = float(np.sqrt(np.sum(np.square(half))))


# ==============================================================================
# 3. Mode 1 & 2: Quantum Kicked Rotor (Trajectory & Quantum Poincare Section)
# ==============================================================================

def _kr_make_packet(m: int, xc: Any, pc: Any, xp: Any, paper_conventions: bool = False) -> Any:
    """Gaussian packet(s) centred at (xc, pc) on the N = m^2 position grid (xc, pc may be (B, 1) arrays).

    Default: Eq. (18), |psi|^2 width sqrt(hbar_eff / 2) in both q and p (minimum uncertainty).
    paper_conventions: the authors' gaus() in kickedRotor/*.py, |psi|^2 width 2*pi/m (one Planck cell)
    in q, which is what produced the published Fig. 4. Like theirs, it is not periodised in q: packets
    centred within about two cells of q = 0 are cut at the edge of [0, 2*pi).
    """
    N = m * m
    hbar_eff = (2.0 * math.pi) / N
    j = xp.arange(N, dtype=xp.float64)
    theta = j * ((2.0 * math.pi) / N)
    if paper_conventions:
        psi = xp.exp(-((theta - xc) ** 2) / (4.0 * (2.0 * math.pi / m) ** 2) + 1j * (theta - xc) * (pc / hbar_eff))
    else:
        d_theta = ((theta - xc + math.pi) % (2.0 * math.pi)) - math.pi
        psi = xp.exp(-(d_theta ** 2) / (2.0 * hbar_eff) + 1j * theta * (pc / hbar_eff))
    return psi / xp.sqrt(xp.sum(xp.abs(psi) ** 2, axis=-1, keepdims=True))


def _kr_step(psi: Any, kick_phase: Any, free_phase: Any, xp: Any, paper_conventions: bool = False) -> Any:
    """One Floquet period on the position grid (last axis).

    Default: kick, then free evolution: the same order as the classical map (Eq. 17).
    paper_conventions: free evolution, then kick, as in the authors' Floquet matrix
    F[i, j] = Kick[i, j] * Free[j] (their classical map still kicks first).
    """
    if paper_conventions:
        return xp.fft.ifft(xp.fft.fft(psi, axis=-1, norm="ortho") * free_phase, axis=-1, norm="ortho") * kick_phase
    return xp.fft.ifft(xp.fft.fft(psi * kick_phase, axis=-1, norm="ortho") * free_phase, axis=-1, norm="ortho")


def _kr_step_inverse(psi: Any, kick_phase: Any, free_phase: Any, xp: Any, paper_conventions: bool = False) -> Any:
    """The inverse of _kr_step (U^-1 = U^H: the conjugate phases, in reverse order)."""
    if paper_conventions:
        return xp.fft.ifft(xp.fft.fft(psi * xp.conj(kick_phase), axis=-1, norm="ortho") * xp.conj(free_phase),
                           axis=-1, norm="ortho")
    return xp.fft.ifft(xp.fft.fft(psi, axis=-1, norm="ortho") * xp.conj(free_phase), axis=-1,
                       norm="ortho") * xp.conj(kick_phase)


def _kr_round_trip(psi_end: Any, psi_start: Any, steps: int, kick_phase: Any, free_phase: Any, xp: Any,
                   paper_conventions: bool = False) -> float:
    """||U^-n psi_end - psi_start|| for psi_end computed as U^n psi_start: the rounding of n steps forward and n
    back, measured (a posteriori; the map itself is exact, so there is no truncation)."""
    v = psi_end
    for _ in range(steps):
        v = _kr_step_inverse(v, kick_phase, free_phase, xp, paper_conventions)
    return float(xp.linalg.norm(v - psi_start))


def _kr_wannier_proj(psi: Any, m: int, xp: Any) -> Any:
    N = m * m
    c = (xp.fft.fft(psi) / math.sqrt(N)).reshape((m, m))
    w_PX = xp.fft.ifft(c, axis=1) * math.sqrt(m)
    prob = (xp.abs(w_PX) ** 2).T
    return prob / xp.sum(prob)


def _kr_cell_amplitudes(vectors: np.ndarray, m: int) -> np.ndarray:
    """<cell|v> for position-space column vectors (N x n); rows ordered like _kr_wannier_proj (X * m + P)."""
    N = m * m
    c = (np.fft.fft(vectors, axis=0) / math.sqrt(N)).reshape(m, m, -1)
    w = np.fft.ifft(c, axis=1) * math.sqrt(m)
    return w.transpose(1, 0, 2).reshape(N, -1)


def _kr_authors_centroid(psi: Any, m: int, xp: Any) -> Tuple[float, float]:
    """The authors' 'expectation' (Edis in kickedRotorDyna.py): mean cell coordinates of the coarse-grained
    cell distribution, with their FFT sign convention inside each momentum block."""
    N = m * m
    c = (xp.fft.fft(psi) / math.sqrt(N)).reshape((m, m))
    prob = (xp.abs(xp.fft.fft(c, axis=1) / math.sqrt(m)) ** 2).T
    prob = prob / xp.sum(prob)
    coord = xp.arange(m, dtype=xp.float64) * (2.0 * math.pi / m)
    return float(xp.sum(xp.sum(prob, axis=1) * coord)), float(xp.sum(xp.sum(prob, axis=0) * coord))


def _kr_expectations(psi: Any, m: int, xp: Any) -> Tuple[float, float, float, float]:
    """Two kinds of position and momentum expectation values:
    1. Linear operator expectations (<q>, <p>) on [0, 2*pi), as defined in PRE 103, 042209. They are not
       periodic: a packet crossing 2*pi -> 0 makes them jump.
    2. Circular (Frechet) means (q_circ, p_circ) on the circle S^1.
    """
    N = m * m
    hbar_eff = (2.0 * math.pi) / N
    j = xp.arange(N, dtype=xp.float64)
    q_grid = j * ((2.0 * math.pi) / N)
    p_grid = j * hbar_eff

    # 1. Linear coordinate operators
    q_lin = float(xp.sum(q_grid * (xp.abs(psi) ** 2)))
    c = xp.fft.fft(psi) / math.sqrt(N)
    p_lin = float(xp.sum(p_grid * (xp.abs(c) ** 2)))

    # 2. Continuous circular Frechet means
    zq = xp.sum((xp.abs(psi) ** 2) * xp.exp(1j * q_grid))
    zp = xp.sum((xp.abs(c) ** 2) * xp.exp(1j * p_grid))
    q_circ = float(xp.angle(zq)) % (2.0 * math.pi)
    p_circ = float(xp.angle(zp)) % (2.0 * math.pi)

    return q_lin, p_lin, q_circ, p_circ


def _torus_dist(q_a: float, p_a: float, q_b: float, p_b: float) -> float:
    dq = min(abs(q_a - q_b) % (2 * math.pi), 2 * math.pi - (abs(q_a - q_b) % (2 * math.pi)))
    dp = min(abs(p_a - p_b) % (2 * math.pi), 2 * math.pi - (abs(p_a - p_b) % (2 * math.pi)))
    return math.sqrt(dq * dq + dp * dp)


def _kr_phases(m: int, K: float, xp: Any = np) -> Tuple[Any, Any, Any]:
    """(kick, kick_half, free) phase vectors on the N = m^2 grid: exp(-i (K/hbar) cos(2 pi j/N)), its square root
    exp(-i (K/2hbar) cos(2 pi j/N)), and exp(-i pi j^2/N). The free phase is reduced exactly in integers (j^2 mod
    2N); the kick argument, up to K N / 2pi, is formed and reduced in extended precision. Plain float64 would carry
    an error of order u K N rad (3.8e-11 at N = 160 000, K = 1.5) into every eigenvalue."""
    N = m * m
    j = np.arange(N, dtype=np.int64)
    free = np.exp(-1j * math.pi * ((j * j) % (2 * N)).astype(np.float64) / N)
    ld = np.longdouble
    pi = np.arccos(ld(-1.0))
    arg = (ld(K) * ld(N) / (2 * pi)) * np.cos((2 * pi / ld(N)) * j.astype(ld))
    kick = np.exp(-1j * np.mod(arg, 2 * pi).astype(np.float64))
    half = np.exp(-0.5j * np.mod(arg, 4 * pi).astype(np.float64))
    return xp.asarray(kick), xp.asarray(half), xp.asarray(free)


def _kr_floquet_matrix(m: int, K: float, paper_conventions: bool = False) -> np.ndarray:
    """Dense one-period Floquet operator on the N = m^2 position grid (column j = image of basis state j)."""
    kick_phase, _, free_phase = _kr_phases(m, K)
    return _kr_step(np.eye(m * m, dtype=np.complex128), kick_phase, free_phase, np, paper_conventions).T


def _kr_floquet_parts(m: int, K: float, paper_conventions: bool = False, xp: Any = np):
    """Floquet eigenpairs block by block: the two parity blocks for even N (qpd.spectral.kr_parity_eig, real
    arithmetic, no N x N matrix), one complex Schur block for odd N. Returns (parts, to_position, method) with
    parts = [(label, eigenvalues, coordinates O, residual norms, basis)]; to_position(O, basis) gives eigenvectors
    of U on the position grid (U = D_h* Us D_h for kick-then-free, D_h Us D_h* for the authors' order)."""
    N = m * m
    _, half, free = _kr_phases(m, K)
    if N % 2 == 0:
        parts = kr_parity_eig(N, half, free, xp=xp)
        factor = half if paper_conventions else half.conj()
        return parts, (lambda O, basis: factor[:, None] * kr_embed(O.astype(np.complex128), basis, N)), \
            "parity blocks, real orthogonal (split half circles)"
    U = _kr_floquet_matrix(m, K, paper_conventions)
    T, Z = schur(U, output="complex")
    lam = np.diag(T).copy()
    res = np.linalg.norm(U @ Z - Z * lam[None, :], axis=0)
    return [("all", lam, Z, res, None)], (lambda O, basis: O), "complex Schur (odd N)"


def _kr_floquet_eigs(m: int, K: float, paper_conventions: bool = False, xp: Any = np):
    """All Floquet eigenpairs as full matrices (small N; the authors' indicator needs every eigenvector).
    Returns (eigenvalues, unitary eigenvector matrix, residual norms, method, sector label of each level)."""
    parts, to_pos, method = _kr_floquet_parts(m, K, paper_conventions, xp)
    lam = np.concatenate([p[1] for p in parts])
    Z = np.hstack([to_pos(p[2], p[4]) for p in parts])
    return lam, Z, np.concatenate([p[3] for p in parts]), method, np.concatenate([[p[0]] * p[1].size for p in parts])


def _kr_long_time_cells(parts, to_pos, packets: np.ndarray, m: int, batch: int = 1024):
    """Cell distributions (packets x cells) of the infinite-time average of every packet, streaming over the
    eigenvectors so that no N x N matrix beyond the eigenvector blocks is held.

    Levels of different parity blocks are never merged; inside a block, levels closer than its resolution are
    (qpd.spectral). Also returns, for every packet, a bound on the l1 error of its (unnormalized) distribution
    from the eigenvector errors, and diagnostics. The bound is the one of qpd.longtime (module docstring) with the
    two parity blocks as the sectors: the same derivation holds for a unitary operator, whose eigenvalues enter
    Hoffman-Wielandt and Davis-Kahan through complex distances (chords; qpd.spectral docstring). Per packet psi
    with computed group populations a_g = ||X_g^H psi||: (a) 2 (1 + eta) gamma sum_g b_g a_g + S
    + eta (2 + eta) gamma^2 sum_g a_g^2, or (b) the Cauchy-Schwarz form 2 (1 + 1.5 eta) sqrt(S) + 2.1 eta (each
    block is one dense eigendecomposition, so one orthonormal basis up to eta); the smaller is kept. b_g is the
    Davis-Kahan bound of group g from residuals of an orthonormal basis of its computed span, S the largest over
    the blocks of sum_g b_g^2, eta the largest orthonormality defect. Returns (distributions, l1 bounds (a and b
    combined), l1 bounds (a), bound (b), info)."""
    from qpd.longtime import orthonormal_basis_residuals, scan_state_bounds
    N = m * m
    n_pk = packets.shape[0]
    out = np.zeros((N, n_pk))
    T, A2 = np.zeros(n_pk), np.zeros(n_pk)
    merged, s2, smax, labels, phases, radii, defects = 0, [], 0.0, [], [], [], []
    for label, lam, O, res, basis in parts:
        ph = np.angle(lam)
        eta_k = orthonormality_defect(O)                 # ||O^T O - I||_F >= the 2-norm the bound needs
        defects.append(eta_k)
        radii.append(pairing_radius(float(np.linalg.norm(res)), eta_k, 1.0, float(np.abs(lam).max())))  # ||U|| = 1
        groups = degenerate_groups(ph, _phase_resolution(radii[-1]), periodic=True)
        sin_t = sin_theta_bounds(ph, orthonormal_basis_residuals(ph, res, groups, eta_k, periodic=True), groups,
                                 periodic=True, r_global={0: radii[-1]})
        s2.append(math.fsum(sin_t ** 2))
        smax = max(smax, float(sin_t.max()))
        labels += [label] * ph.size
        phases.append(ph)
        b_level = np.empty(ph.size)
        for g, bg in zip(groups, sin_t):
            b_level[g] = bg
        singles = np.array([g[0] for g in groups if g.size == 1], dtype=np.int64)
        for s in range(0, singles.size, batch):
            sel = singles[s:s + batch]
            Zb = to_pos(O[:, sel], basis)
            pop = np.abs(Zb.conj().T @ packets.T) ** 2                 # computed populations, levels x packets
            out += (np.abs(_kr_cell_amplitudes(Zb, m)) ** 2) @ pop
            T += b_level[sel] @ np.sqrt(pop)
            A2 += pop.sum(axis=0)
        for g, bg in zip(groups, sin_t):
            if g.size == 1:
                continue
            merged += 1
            Zg = to_pos(O[:, g], basis)
            coef = Zg.conj().T @ packets.T
            out += np.abs(_kr_cell_amplitudes(Zg, m) @ coef) ** 2
            pop_g = np.sum(np.abs(coef) ** 2, axis=0)
            T += bg * np.sqrt(pop_g)
            A2 += pop_g
    eta = max(defects)
    S = max(s2)
    weighted, cauchy_schwarz = scan_state_bounds(T, A2, S, eta)
    info = {"merged_within_block_groups": merged, "sin_theta_max": smax, "pairing_radius": max(radii),
            "orthonormality_defect": eta, "eigvec_bound_terms": {"S": S, "eta": eta},
            "cross_parity_splittings": cross_sector_splittings(np.concatenate(phases), np.array(labels), periodic=True)}
    return out.T, np.minimum(weighted, cauchy_schwarz), weighted, cauchy_schwarz, info


def _eigen_resolution(radius: float) -> float:
    """Computed eigenvalues closer than this cannot be told apart: twice the pairing radius of a complete set of
    computed eigenvectors (qpd.spectral: Hoffman-Wielandt, with their measured orthonormality defect)."""
    return 2.0 * radius + 1e-15


def _phase_resolution(radius: float) -> float:
    """_eigen_resolution for unit-modulus eigenvalues, as an angle (an arc is at most pi/2 times its chord)."""
    return 0.5 * math.pi * _eigen_resolution(radius)


def _choose_lean(fast_bytes: float, lean_bytes: float, what: str) -> bool:
    """False (LAPACK divide and conquer, the fastest and most orthogonal) if fast_bytes fits in memory, True (MRRR
    with O(n) workspace) if only lean_bytes does; otherwise MemoryError from qpd.resources.require."""
    try:
        require(fast_bytes, what)
        return False
    except MemoryError:
        require(lean_bytes, what + " (lean eigensolver)")
        return True


def run_kr_trajectory(args: argparse.Namespace, backend: ArrayBackend) -> None:
    xp = backend.xp
    m = args.m if args.m is not None else 96
    N = m * m
    K = args.k if args.k is not None else 1.5
    steps = args.steps if args.steps is not None else 20
    hbar_eff = (2.0 * math.pi) / N
    dx = args.dx if args.dx is not None else (2.0 * math.pi / m)
    dp = args.dp if args.dp is not None else (2.0 * math.pi / m)
    x0 = args.x0 if args.x0 is not None else 4.7
    p0 = args.p0 if args.p0 is not None else 3.0
    x1, p1 = (x0 + dx) % (2.0 * math.pi), (p0 + dp) % (2.0 * math.pi)
    paper = getattr(args, "paper_conventions", False)

    solver_mode = getattr(args, "solver", "exact")
    print("=" * 96)
    print(f"  [MODE 1] KICKED ROTOR TRAJECTORY (m={m}, N={N}, K={K}, solver={solver_mode}, "
          f"paper_conventions={paper}, device={backend.device})")
    print("=" * 96)

    psi1 = _kr_make_packet(m, x0, p0, xp, paper)
    psi2 = _kr_make_packet(m, x1, p1, xp, paper)
    starts = (psi1, psi2)
    qc1, pc1, qc2, pc2 = x0, p0, x1, p1

    geom = GridGeometry(shape=(m, m), spacings=(2 * math.pi / m, 2 * math.pi / m), periodic_axes=(0, 1))
    kernel = MultiScaleFFTKernel(geom, backend)

    kick_phase, _, free_phase = _kr_phases(m, K, xp)

    print(
        f"{'Kick':<6} {'Classical':<13} {'Expectation':<13} {'Physical (W1)':<15} "
        f"{'Moving Mass':<13} {'Eff Eps':<10} {'Iters':<8} {'Sec':<8}"
    )
    print("-" * 96)

    # dynamics first (cheap, sequential), then the distances, which are independent of each other
    rows, pairs = [], []
    for step in range(steps + 1):
        d_class = _torus_dist(qc1, pc1, qc2, pc2)
        q1_l, p1_l, q1_c, p1_c = _kr_expectations(psi1, m, xp)
        q2_l, p2_l, q2_c, p2_c = _kr_expectations(psi2, m, xp)
        d_exp_op = _torus_dist(q1_l, p1_l, q2_l, p2_l)
        d_exp_circ = _torus_dist(q1_c, p1_c, q2_c, p2_c)
        if paper:
            d_exp = _torus_dist(*_kr_authors_centroid(psi1, m, xp), *_kr_authors_centroid(psi2, m, xp))
        else:
            d_exp = d_exp_op
        rows.append((step, d_class, d_exp, d_exp_op, d_exp_circ))
        pairs.append((_kr_wannier_proj(psi1, m, xp), _kr_wannier_proj(psi2, m, xp)))

        if step < steps:
            pc1 = (pc1 + K * math.sin(qc1)) % (2.0 * math.pi)
            qc1 = (qc1 + pc1) % (2.0 * math.pi)
            pc2 = (pc2 + K * math.sin(qc2)) % (2.0 * math.pi)
            qc2 = (qc2 + pc2) % (2.0 * math.pi)

            psi1 = _kr_step(psi1, kick_phase, free_phase, xp, paper)
            psi2 = _kr_step(psi2, kick_phase, free_phase, xp, paper)

    # propagation check: the Floquet map is exact; its rounding is measured by running both states back to the
    # start. A state error e moves W1 by at most diameter * e (qpd.propagation docstring), so diameter times the
    # round-trip errors estimates the effect on every distance (the round trip counts each step twice).
    trips = [_kr_round_trip(end, start, steps, kick_phase, free_phase, xp, paper)
             for end, start in zip((psi1, psi2), starts)]
    drift = max(abs(backend.scalar(xp.linalg.norm(v)) - 1.0) for v in (psi1, psi2))
    diam = _GridOnlyKernel(geom).max_cost
    propagation = {"method": "exact Floquet map by FFT (no truncation)", "round_trip_errors": trips,
                   "max_norm_drift": drift, "w1_effect_estimate": diam * sum(trips)}
    print(f"  Propagation: round trip {max(trips):.1e} (both states), norm drift {drift:.1e}, effect on W1 about "
          f"{diam * sum(trips):.1e} or less")

    if solver_mode == "exact":
        results = _w1_batch([(f"kick{s}", backend.to_numpy(w1), backend.to_numpy(w2), geom)
                             for (s, *_), (w1, w2) in zip(rows, pairs)], args)
    else:
        results = [compute_w1(w1, w2, kernel, args) for w1, w2 in pairs]

    records = []
    for (step, d_class, d_exp, d_exp_op, d_exp_circ), res in zip(rows, results):
        print(
            f"{step:<6} {d_class:<13.6f} {d_exp:<13.6f} {res['physical_dist']:<15.6f} "
            f"{res['moving_mass']:<13.6f} {res['effective_eps']:<10.4f} {res['iterations']:<8} {res['seconds']:<8.4f}"
        )
        rec = {
            "kick": step,
            "classical_dist": d_class,
            "expectation_dist": d_exp,
            "operator_expectation_dist": d_exp_op,
            "circular_exp_dist": d_exp_circ,
            "physical_dist": res["physical_dist"],
            "moving_mass": res["moving_mass"],
            "effective_eps": res["effective_eps"],
            "converged": res["converged"],
            "iterations": res["iterations"],
            "seconds": res["seconds"],
        }
        for key in ("physical_dist_lower", "physical_dist_upper", "certified_gap",
                    "truncation_bound", "active_sources", "active_sinks"):
            if key in res:
                rec[key] = res[key]
        records.append(rec)

    _export_outputs(args, {
        "mode": "kr-trajectory", "m": m, "K": K, "solver": solver_mode,
        "epsilon": records[0]["effective_eps"] if solver_mode == "sinkhorn" else None,
        "x0": x0, "p0": p0, "dx": dx, "dp": dp, "steps": steps, "paper_conventions": paper,
        "packet": "authors' gaus(), width 2pi/m" if paper else "Eq. (18), width sqrt(hbar_eff/2)",
        "quantum_step": "free then kick (authors' code)" if paper else "kick then free (same as classical map)",
        "expectation_dist": "centroid of cell distribution (authors' code)" if paper else "operator <q>, <p> on [0, 2pi)",
        "propagation": propagation,
    }, records)


_KR_AUTHORS_DMAT: np.ndarray | None = None


def _kr_authors_init(dmat: np.ndarray) -> None:
    global _KR_AUTHORS_DMAT
    _KR_AUTHORS_DMAT = dmat


def _kr_authors_indicator(occ: np.ndarray) -> Tuple[float, bool]:
    """W_1 between an eigenstate occupation and the uniform one, with the authors' eigenstate cost matrix (not a
    metric, so no common-mass removal), and whether the network simplex reached optimality."""
    import ot
    value, log = ot.emd2(occ, np.full(len(occ), 1.0 / len(occ)), _KR_AUTHORS_DMAT, numItermax=10_000_000, log=True)
    return float(value), log["warning"] is None


def _run_kr_poincare_authors(args: argparse.Namespace, m: int, K: float, workers: int) -> None:
    """The eigenbasis chaos indicator of the authors' kickedRotorStat.py. Fig. 5 itself was made with their
    kickedRotorStatXP.py, which paper_reproduction/fig5_check/ reproduces.

    The initial packet's occupation p_n of the Floquet eigenstates is compared with the uniform occupation
    by W_1 with ground cost d_ij = sum_cells (P_i - P_j)^2 between the eigenstates' cell distributions.
    Packets are their gaus() on a 3m x 3m grid; their Floquet matrix applies free evolution before the kick.
    Differences from their script: the kick is the exact torus operator for every K (the script as used for the
    paper keeps the momentum images |l| <= int(3K/pi), so only l = 0 for K < pi/3), and the eigenvectors come
    from a Schur decomposition. Also records their effDim = 1 / sum p_n^2.
    """
    N = m * m
    t0 = time.perf_counter()
    _, Z, *_ = _kr_floquet_eigs(m, K, paper_conventions=True)
    P = np.abs(_kr_cell_amplitudes(Z, m)) ** 2
    sq = np.sum(P ** 2, axis=0)
    dmat = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (P.T @ P), 0.0)
    np.fill_diagonal(dmat, 0.0)

    siz = 3 * m
    pts = [(ix, ip) for ix in range(siz) for ip in range(siz)]
    q0 = np.array([ix * 2.0 * math.pi / siz for ix, _ in pts])[:, None]
    p0 = np.array([ip * 2.0 * math.pi / siz for _, ip in pts])[:, None]
    occ = np.abs(Z.conj().T @ _kr_make_packet(m, q0, p0, np, paper_conventions=True).T) ** 2
    occ /= occ.sum(axis=0, keepdims=True)
    tasks = [np.ascontiguousarray(occ[:, i]) for i in range(len(pts))]

    print(f"  Authors' eigenbasis chaos indicator: {len(pts)} packets on a {siz}x{siz} grid, {workers} workers")
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_kr_authors_init, initargs=(dmat,)) as executor:
            solved = list(executor.map(_kr_authors_indicator, tasks, chunksize=max(1, len(tasks) // (8 * workers))))
    else:
        _kr_authors_init(dmat)
        solved = [_kr_authors_indicator(t) for t in tasks]
    indicators = [v for v, _ in solved]

    eff_dim = 1.0 / np.sum(occ ** 2, axis=0)
    records = [{
        "ix": ix, "ip": ip,
        "q_over_2pi": ix / siz, "p_over_2pi": ip / siz,
        "chaos_measure": indicators[i], "chaos_indicator": indicators[i], "eff_dim": float(eff_dim[i]),
        "converged": solved[i][1],
    } for i, (ix, ip) in enumerate(pts)]
    print(f"  Indicator range [{min(indicators):.4f}, {max(indicators):.4f}], effDim range "
          f"[{eff_dim.min():.2f}, {eff_dim.max():.2f}] ({time.perf_counter() - t0:.1f} s)")
    _export_outputs(args, {
        "mode": "kr-poincare", "m": m, "K": K, "paper_conventions": True, "grid": f"{siz}x{siz}",
        "method": "authors' kickedRotorStat.py: W1 over Floquet eigenstates, cost sum_cells (P_i - P_j)^2",
    }, records)


def run_kr_poincare(args: argparse.Namespace, backend: ArrayBackend) -> None:
    """Fig. 5(b), 5(d): quantum chaos measure Upsilon (Eq. 13) for packets started on every Planck cell.

    Default: Upsilon = W_1(cell distribution of the infinite-time average rho_inf, uniform), with rho_inf
    computed exactly from the Floquet eigenvectors whenever the eigendecomposition fits in memory; with
    --finite-time-average (an approximation, opt-in) from an average over --steps kicks instead. The method used
    is recorded in the metadata.
    paper_conventions: the eigenbasis indicator of the authors' kickedRotorStat.py instead (see
    _run_kr_poincare_authors).
    """
    xp = backend.xp
    m = args.m if args.m is not None else 30
    N = m * m
    K = args.k if args.k is not None else 0.9
    steps = args.steps if args.steps is not None else 400
    hbar_eff = (2.0 * math.pi) / N
    grid_stride = max(1, args.scan_stride)
    workers = get_adaptive_workers(getattr(args, "workers", None))
    solver_mode = getattr(args, "solver", "exact")
    cell = 2.0 * math.pi / m

    shard = _parse_shard(getattr(args, "shard", None))
    if getattr(args, "paper_conventions", False):
        if getattr(args, "shard_dir", None):
            raise SystemExit("--shard / --shard-dir: the authors' indicator (--paper-conventions) is not split")
        _run_kr_poincare_authors(args, m, K, workers)
        return
    if getattr(args, "shard_dir", None) and shard is None:
        _assemble_kr_poincare(args, m, grid_stride)
        return

    coords = [
        (ix, ip, (ix + 0.5) * cell, (ip + 0.5) * cell)
        for ix in range(0, m, grid_stride)
        for ip in range(0, m, grid_stride)
    ]
    if shard is not None:                          # part i of n: every n-th scan point from the i-th
        coords = coords[shard[0]::shard[1]]
    exact_average = not getattr(args, "finite_time_average", False)
    n_packets = len(coords)
    if exact_average:     # blocks of n ~ N/2: the block being solved (EIGH_PEAK n^2) + the other's vectors (n^2)
        rest = 24.0 * n_packets * N + 64.0 * 1024 * N
        nb = N // 2 + 1
        lean = _choose_lean(8.0 * (EIGH_PEAK[eigh_driver(nb)] + 1) * nb * nb + rest,
                            8.0 * (EIGH_PEAK["evr"] + 1) * nb * nb + rest, f"exact long-time average for m = {m}") \
            if N % 2 == 0 else (require(64.0 * N * N + rest, f"complex Schur for odd N = {N}") or False)
    method = ("exact infinite-time average from Floquet eigenvectors" if exact_average
              else f"finite-time average over {steps} kicks")
    print("=" * 90)
    print(f"  [MODE 2] KICKED ROTOR QUANTUM POINCARE SECTION (m={m}, K={K}, stride={grid_stride}, {method})"
          + (f", part {shard[0]} of {shard[1]}: {len(coords)} scan points" if shard else ""))
    print("=" * 90)

    xc = np.array([c[2] for c in coords])[:, None]
    pc = np.array([c[3] for c in coords])[:, None]

    eig_info: dict[str, Any] = {}
    if exact_average:
        t_eig = time.perf_counter()
        split_angles: list[dict] = []
        if N % 2 == 0:
            _, half, free = _kr_phases(m, K)

            def note(d):                                  # one line per split angle (hours each at large m)
                split_angles.append(d)
                print(f"  {d['block']} parity block (n = {d['n']}): split angle {d['split_angle']:.4f} rad, worst "
                      f"residual {d['max_residual']:.1e} (limit {d['limit']:.1e}): "
                      f"{'accepted' if d['accepted'] else 'rejected'}", flush=True)

            parts = kr_parity_eig(N, half, free, xp=backend.xp, lean=lean, trace=note)
            to_pos = lambda O, basis: half.conj()[:, None] * kr_embed(O.astype(np.complex128), basis, N)
            if backend.xp is np:
                routes = "LAPACK " + " / ".join(sorted({EIGH_LABEL[eigh_driver(n, lean=lean)]
                                                       for n in (N // 2 + 1, N // 2 - 1)}))
            else:
                routes = "cuSOLVER syevd"
            eig_method = f"parity blocks, real orthogonal (split half circles; {routes} for the blocks)"
        else:
            parts, to_pos, eig_method = _kr_floquet_parts(m, K, xp=backend.xp)
        max_res = max(float(p[3].max()) for p in parts)
        t_eig = time.perf_counter() - t_eig
        probs, eps_states, eps_weighted, eps_cs, eig_info = _kr_long_time_cells(parts, to_pos,
                                                                                _kr_make_packet(m, xc, pc, np), m)
        del parts
        # the distributions are normalized below: the l1 change of a normalized distribution is at most twice the
        # unnormalized one (whose exact total is 1), and W1 moves by at most diameter / 2 times it
        diam = _GridOnlyKernel(GridGeometry((m, m), (cell, cell), (0, 1))).max_cost
        w1_bounds = diam * eps_states
        eig_info.update({"eigensolver": eig_method, "max_eigen_residual": max_res, "eigen_seconds": t_eig,
                         "split_angles": split_angles, "eigvec_l1_error_bound": float(eps_states.max()),
                         "eigvec_w1_error_bound": float(w1_bounds.max()),
                         "eigvec_w1_error_bound_cauchy_schwarz": float(diam * eps_cs),
                         "eigvec_bound": "per value: the smaller of the population-weighted and the Cauchy-Schwarz "
                                         "form (qpd.longtime docstring)"})
        eig_info["eigvec_bound_terms"]["eps_scan_weighted_max"] = float(eps_weighted.max())
        print(f"  Floquet eigenvectors: {eig_method}, max residual {max_res:.1e}, "
              f"{eig_info['merged_within_block_groups']} merged groups inside a parity block, cross-parity "
              f"splittings {eig_info['cross_parity_splittings']}, eigenvector W1 error <= "
              f"{eig_info['eigvec_w1_error_bound']:.1e} (Cauchy-Schwarz form alone: "
              f"{eig_info['eigvec_w1_error_bound_cauchy_schwarz']:.1e}) ({t_eig:.1f} s)")
    else:
        kick_phase, _, free_phase = _kr_phases(m, K, xp)
        kick_phase, free_phase = kick_phase[None, :], free_phase[None, :]
        probs = np.zeros((len(coords), N))
        for start in range(0, len(coords), 64):
            sl = slice(start, start + 64)
            psi = _kr_make_packet(m, xp.asarray(xc[sl]), xp.asarray(pc[sl]), xp)
            B = psi.shape[0]
            accum = xp.zeros((B, m, m), dtype=xp.float64)
            for _ in range(steps):
                c = (xp.fft.fft(psi, axis=1) / math.sqrt(N)).reshape((B, m, m))
                prob = (xp.abs(xp.fft.ifft(c, axis=2) * math.sqrt(m)) ** 2).transpose(0, 2, 1)
                accum += prob / xp.sum(prob, axis=(1, 2), keepdims=True)
                psi = _kr_step(psi, kick_phase, free_phase, xp)
            probs[sl] = backend.to_numpy(accum / steps).reshape(B, N)
    probs /= probs.sum(axis=1, keepdims=True)

    uniform = np.full(N, 1.0 / N)
    if solver_mode == "exact":
        tasks = [(probs[i], uniform, (m, m), (cell, cell), (0, 1), args.support_tol) for i in range(len(coords))]
        results = _parallel_map(_exact_w1_on_grid, tasks, workers)
    else:
        kernel = MultiScaleFFTKernel(GridGeometry((m, m), (cell, cell), (0, 1)), backend)
        results = [compute_w1(probs[i].reshape(m, m), uniform.reshape(m, m), kernel, args) for i in range(len(coords))]

    records = []
    for i, ((ix, ip, x_init, p_init), res) in enumerate(zip(coords, results)):
        rec = {
            "ix": ix,
            "ip": ip,
            "q_over_2pi": x_init / (2.0 * math.pi),
            "p_over_2pi": p_init / (2.0 * math.pi),
            "chaos_measure": res["physical_dist"],
            "converged": res["converged"],
        }
        for key in ("physical_dist_lower", "physical_dist_upper"):
            if key in res:
                rec[key] = res[key]
        if exact_average:
            rec["eigvec_w1_error_bound"] = float(w1_bounds[i])
            rec["eigvec_w1_error_bound_cauchy_schwarz"] = eig_info["eigvec_w1_error_bound_cauchy_schwarz"]
        records.append(rec)

    vals = [r["chaos_measure"] for r in records]
    print("-" * 90)
    print(f"  Poincare Scan Complete | Chaos Measure Range: [{min(vals):.4f}, {max(vals):.4f}]")
    meta = {"mode": "kr-poincare", "m": m, "K": K, "solver": solver_mode, "method": method,
            "T": None if exact_average else steps, "paper_conventions": False,
            "degeneracies": "levels of different parity never merged; inside a parity block, levels "
                            "closer than the numerical resolution merged (qpd.spectral)",
            **eig_info}
    if shard is not None:
        _write_part(args, {"metadata": meta, "records": records}, ".json")
        return
    _export_outputs(args, meta, records)


def _assemble_kr_poincare(args: argparse.Namespace, m: int, grid_stride: int) -> None:
    """The result of a kr-poincare run split over several jobs (--shard): its parts' records, every scan point
    exactly once. Each value keeps the eigenvector bound of the part (eigendecomposition) that computed it; the
    run-level numbers are the largest over the parts, and every part's own diagnostics are kept under 'parts'."""
    parts = _read_parts(args, ".json")
    records = sorted((r for p in parts for r in p["records"]), key=lambda r: (r["ix"], r["ip"]))
    expected = sorted((ix, ip) for ix in range(0, m, grid_stride) for ip in range(0, m, grid_stride))
    if [(r["ix"], r["ip"]) for r in records] != expected:
        raise SystemExit("the parts do not hold every scan point exactly once")
    metas = [p["metadata"] for p in parts]
    meta = dict(metas[0])
    for key in ("max_eigen_residual", "pairing_radius", "orthonormality_defect", "sin_theta_max", "eigen_seconds",
                "eigvec_l1_error_bound", "eigvec_w1_error_bound", "eigvec_w1_error_bound_cauchy_schwarz",
                "merged_within_block_groups"):
        found = [mt[key] for mt in metas if mt.get(key) is not None]
        if found:
            meta[key] = max(found)
    if "split_angles" in meta:
        meta["split_angles"] = [{**a, "part": i} for i, mt in enumerate(metas) for a in mt.get("split_angles", [])]
    meta["parts"] = [{"shard": p["shard"], "host": p["host"], "created_utc": p["provenance"]["created_utc"],
                      "points": len(p["records"]),
                      **{k: mt.get(k) for k in ("eigensolver", "eigen_seconds", "max_eigen_residual",
                                                "merged_within_block_groups", "cross_parity_splittings",
                                                "eigvec_bound_terms", "eigvec_w1_error_bound")}}
                     for p, mt in zip(parts, metas)]
    meta["assembled_from_parts"] = len(parts)
    vals = [r["chaos_measure"] for r in records]
    print(f"  {len(records)} scan points from {len(parts)} parts: Chaos Measure Range [{min(vals):.4f}, "
          f"{max(vals):.4f}]")
    _export_outputs(args, meta, records)


# ==============================================================================
# 3b. Mode: Ensemble Quantum Lyapunov Exponent (Eq. 11) with Exact W1
# ==============================================================================

def _standard_map_orbits(K: float, q0: np.ndarray, p0: np.ndarray, kicks: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized classical map (Eq. 17) for many orbits.

    Returns q, p of shape (kicks + 1, n) and the tangent-map log-stretch ln|J^t v0| along each
    orbit for v0 = (1, 1)/sqrt(2): the infinitesimal-separation growth in the same direction
    as the quantum pair separation (dx, dp).
    """
    two_pi = 2.0 * math.pi
    q = np.empty((kicks + 1, len(q0)))
    p = np.empty_like(q)
    stretch = np.zeros_like(q)
    q[0], p[0] = q0 % two_pi, p0 % two_pi
    vq = np.full(len(q0), 1.0 / math.sqrt(2.0))
    vp = vq.copy()
    for t in range(kicks):
        kc = K * np.cos(q[t])
        vq, vp = (1.0 + kc) * vq + vp, kc * vq + vp
        norm = np.hypot(vq, vp)
        vq, vp = vq / norm, vp / norm
        stretch[t + 1] = stretch[t] + np.log(norm)
        p[t + 1] = (p[t] + K * np.sin(q[t])) % two_pi
        q[t + 1] = (q[t] + p[t + 1]) % two_pi
    return q, p, stretch


def _standard_map_lyapunov(K: float, q0: np.ndarray, p0: np.ndarray, kicks: int) -> np.ndarray:
    """Long-time tangent-map Lyapunov exponent of each orbit (used to select chaotic-sea starts)."""
    two_pi = 2.0 * math.pi
    q, p = q0 % two_pi, p0 % two_pi
    vq = np.full(len(q0), 1.0 / math.sqrt(2.0))
    vp = vq.copy()
    total = np.zeros(len(q0))
    for _ in range(kicks):
        kc = K * np.cos(q)
        vq, vp = (1.0 + kc) * vq + vp, kc * vq + vp
        norm = np.hypot(vq, vp)
        vq, vp = vq / norm, vp / norm
        total += np.log(norm)
        p = (p + K * np.sin(q)) % two_pi
        q = (q + p) % two_pi
    return total / kicks


def _kr_lyapunov_pair(task: Tuple[int, float, int, float, float, float, float, float]) -> dict[str, Any]:
    """Evolves one packet pair with the exact Floquet map and returns the exact W1 after every kick."""
    m, K, steps, x0, p0, dx, dp, support_tol = task
    N = m * m
    hbar_eff = (2.0 * math.pi) / N
    cell = 2.0 * math.pi / m
    kernel = MultiScaleFFTKernel(GridGeometry((m, m), (cell, cell), (0, 1)), ArrayBackend("numpy"))
    kick_phase, _, free_phase = _kr_phases(m, K)
    psi1 = _kr_make_packet(m, x0, p0, np)
    psi2 = _kr_make_packet(m, (x0 + dx) % (2.0 * math.pi), (p0 + dp) % (2.0 * math.pi), np)
    starts = (psi1, psi2)

    dists, lower, upper = [], [], []
    converged = True
    for step in range(steps + 1):
        res = compute_physical_distance_w1_exact(
            _kr_wannier_proj(psi1, m, np), _kr_wannier_proj(psi2, m, np), kernel, support_tol=support_tol
        )
        dists.append(res["physical_dist"])
        lower.append(res["physical_dist_lower"])
        upper.append(res["physical_dist_upper"])
        converged = converged and res["converged"]
        if step < steps:
            psi1 = np.fft.ifft((np.fft.fft(psi1 * kick_phase) / math.sqrt(N)) * free_phase) * math.sqrt(N)
            psi2 = np.fft.ifft((np.fft.fft(psi2 * kick_phase) / math.sqrt(N)) * free_phase) * math.sqrt(N)
    trips = [_kr_round_trip(end, start, steps, kick_phase, free_phase, np) for end, start in zip((psi1, psi2), starts)]
    return {"physical_dist": dists, "lower": lower, "upper": upper, "converged": converged, "round_trip": trips}


def _ensemble_slope(t: np.ndarray, curves: np.ndarray, window: np.ndarray) -> float:
    """Slope of the ensemble-mean curve (rows = kicks, columns = pairs) over the fit window."""
    return float(np.polyfit(t[window], curves[window].mean(axis=1), 1)[0])


def _bootstrap_stderr(t: np.ndarray, curves: np.ndarray, window: np.ndarray, rng: np.random.Generator, n_boot: int) -> float:
    """Standard error of the ensemble slope from resampling pairs with replacement."""
    n = curves.shape[1]
    slopes = [_ensemble_slope(t, curves[:, rng.integers(0, n, n)], window) for _ in range(n_boot)]
    return float(np.std(slopes, ddof=1))


def run_kr_lyapunov(args: argparse.Namespace, backend: ArrayBackend) -> dict[str, Any]:
    """Quantum Lyapunov exponent (Eq. 11), estimated as far as finite hbar_eff allows.

    - exact Floquet dynamics and exact W1 (network simplex) for every pair and kick, no Sinkhorn;
    - an ensemble of packet pairs started in the chaotic sea: one pair's growth rate is not a
      Lyapunov exponent, because finite-time rates of single orbits scatter widely;
    - slope of the ensemble-mean ln[D(t)/D(0)] inside a stated pre-saturation window, with a
      bootstrap standard error over pairs (at finite hbar the t -> infinity of Eq. 11 means a time before the
      packets spread, as the paper's Sec. IV A says);
    - the classical counterpart on the same pairs and window, for the same finite separation and
      for infinitesimal separation (tangent map), plus each orbit's long-time Lyapunov exponent.
    Eq. (12) says gamma_Q -> gamma_C only as hbar_eff = 2 pi / m^2 -> 0, so compare several m.
    """
    m = args.m if args.m is not None else 96
    K = args.k if args.k is not None else 1.5
    steps = args.steps if args.steps is not None else 12
    dx = args.dx if args.dx is not None else (2.0 * math.pi / m)
    dp = args.dp if args.dp is not None else (2.0 * math.pi / m)
    two_pi = 2.0 * math.pi
    rng = np.random.default_rng(args.seed)

    # 1. Starting points in the chaotic sea: long-time classical Lyapunov exponent above lam_min.
    cand_q = rng.uniform(0.0, two_pi, 20 * args.pairs)
    cand_p = rng.uniform(0.0, two_pi, 20 * args.pairs)
    lam_cand = _standard_map_lyapunov(K, cand_q, cand_p, args.lam_kicks)
    chosen = np.flatnonzero(lam_cand > args.lam_min)[:args.pairs]
    if len(chosen) < 2:
        raise RuntimeError(f"Fewer than 2 starts with classical lambda > {args.lam_min}: no chaotic sea at K={K}?")
    if len(chosen) < args.pairs:
        print(f"  [!] Only {len(chosen)} chaotic-sea starts found; using those.")
    x0s, p0s, lam_inf = cand_q[chosen], cand_p[chosen], lam_cand[chosen]
    n = len(chosen)

    print("=" * 96)
    print(f"  [MODE kr-lyapunov] ENSEMBLE QUANTUM LYAPUNOV EXPONENT (m={m}, hbar_eff={two_pi / (m * m):.3e}, "
          f"K={K}, pairs={n}, kicks={steps}, exact W1)")
    print("=" * 96)

    # 2. Classical: same pairs, same finite separation, and infinitesimal separation (tangent map).
    qa, pa, tangent = _standard_map_orbits(K, x0s, p0s, steps)
    qb, pb, _ = _standard_map_orbits(K, x0s + dx, p0s + dp, steps)
    dq = np.abs(qa - qb)
    dpp = np.abs(pa - pb)
    d_class = np.hypot(np.minimum(dq, two_pi - dq), np.minimum(dpp, two_pi - dpp))

    # 3. Quantum: exact Floquet evolution + exact W1, one task per pair.
    tasks = [(m, K, steps, float(x), float(p), dx, dp, args.support_tol) for x, p in zip(x0s, p0s)]
    num_workers = min(get_adaptive_workers(getattr(args, "workers", None)), n)
    t_start = time.perf_counter()
    results = []
    if num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers, initializer=_w1_worker_init,
                                 initargs=(max(1, get_adaptive_workers(None) // num_workers),)) as executor:
            for res in executor.map(_kr_lyapunov_pair, tasks):
                results.append(res)
                print(f"  pair {len(results)}/{n} done ({time.perf_counter() - t_start:.1f} s)")
    else:
        for task in tasks:
            results.append(_kr_lyapunov_pair(task))
            print(f"  pair {len(results)}/{n} done ({time.perf_counter() - t_start:.1f} s)")
    d_quant = np.array([r["physical_dist"] for r in results]).T          # executor.map keeps the task order
    d_lower, d_upper = (np.array([r[key] for r in results]).T for key in ("lower", "upper"))
    all_converged = all(r["converged"] for r in results)
    # rounding of the exact Floquet dynamics, measured by running every state back to its start; times the torus
    # diameter it estimates the largest effect on any distance (qpd.propagation docstring)
    trip = max(sum(r["round_trip"]) for r in results)
    diam = _GridOnlyKernel(GridGeometry((m, m), (two_pi / m, two_pi / m), (0, 1))).max_cost
    propagation = {"method": "exact Floquet map by FFT (no truncation)",
                   "max_round_trip_error": max(max(r["round_trip"]) for r in results),
                   "w1_effect_estimate": diam * trip}
    print(f"  Propagation: largest round trip {propagation['max_round_trip_error']:.1e}, effect on W1 about "
          f"{diam * trip:.1e} or less")

    # 4. Ensemble growth curves ln[D(t)/D(0)] (rows = kicks, columns = pairs).
    t = np.arange(steps + 1, dtype=np.float64)
    curves = {
        "quantum": np.log(d_quant / d_quant[0]),
        "classical_same_separation": np.log(d_class / d_class[0]),
        "classical_tangent": tangent,
    }

    # 5. Pre-saturation fit window.
    d_sat = float(np.mean(MultiScaleFFTKernel(
        GridGeometry((m, m), (two_pi / m, two_pi / m), (0, 1)), ArrayBackend("numpy")).cost_grid))
    mean_dq = d_quant.mean(axis=1)
    if args.fit_tmax is not None:
        t_max = args.fit_tmax
        rule = "user-specified"
    else:
        above = np.flatnonzero(mean_dq > args.sat_frac * d_sat)
        t_max = int(above[0]) - 1 if len(above) else steps
        rule = f"last kick with <D_Q> <= {args.sat_frac} x D_sat (D_sat = {d_sat:.3f}, mean torus distance)"
    window = (t >= args.fit_tmin) & (t <= t_max)

    fit: dict[str, Any] = {"t_min": args.fit_tmin, "t_max": t_max, "window_rule": rule, "D_sat": d_sat,
                           "pairs": n, "all_exact_w1_converged": all_converged}
    labels = {
        "quantum": "gamma_Q   quantum, exact W1",
        "classical_same_separation": "gamma_C   classical, same separation",
        "classical_tangent": "lambda_C  classical, tangent map",
    }
    print("-" * 96)
    if window.sum() < 2:
        print(f"  [!] No pre-saturation window: <D_Q> already exceeds {args.sat_frac} x D_sat by kick {args.fit_tmin + 1}.")
        print("      At this m the Ehrenfest time is too short to fit any exponential growth.")
    else:
        print(f"  Fit window: kicks {args.fit_tmin}..{t_max} ({rule})")
        for key, curve in curves.items():
            fit[key] = {"slope": _ensemble_slope(t, curve, window),
                        "stderr": _bootstrap_stderr(t, curve, window, rng, args.bootstrap)}
            print(f"  {labels[key]:<40} = {fit[key]['slope']:+.4f} +/- {fit[key]['stderr']:.4f}")
        diff = curves["quantum"] - curves["classical_same_separation"]
        fit["quantum_minus_classical"] = {"slope": _ensemble_slope(t, diff, window),
                                          "stderr": _bootstrap_stderr(t, diff, window, rng, args.bootstrap)}
        print(f"  {'gamma_Q - gamma_C (paired)':<40} = {fit['quantum_minus_classical']['slope']:+.4f} "
              f"+/- {fit['quantum_minus_classical']['stderr']:.4f}")
    fit["classical_long_time"] = {"mean": float(lam_inf.mean()), "stderr": float(lam_inf.std(ddof=1) / math.sqrt(n)),
                                  "kicks": args.lam_kicks}
    print(f"  {'classical long-time lambda (same orbits)':<40} = {lam_inf.mean():+.4f} +/- "
          f"{fit['classical_long_time']['stderr']:.4f}  ({args.lam_kicks} kicks)")
    if not all_converged:
        print("  [!] Some exact W1 solves hit the iteration limit; affected values are upper bounds.")

    records = []
    for k in range(steps + 1):
        rec: dict[str, Any] = {"kick": k, "mean_quantum_dist": float(mean_dq[k]), "mean_classical_dist": float(d_class[k].mean()),
                               "in_fit_window": bool(window[k])}
        for key, curve in curves.items():
            rec[f"{key}_mean_log_growth"] = float(curve[k].mean())
            rec[f"{key}_stderr"] = float(curve[k].std(ddof=1) / math.sqrt(n))
        records.append(rec)

    _export_outputs(args, {
        "mode": "kr-lyapunov", "m": m, "K": K, "hbar_eff": two_pi / (m * m), "steps": steps, "dx": dx, "dp": dp,
        "seed": args.seed, "lam_min": args.lam_min, "solver": "exact", "fit": fit, "propagation": propagation,
        "per_pair": [{"x0": float(x0s[i]), "p0": float(p0s[i]), "lambda_long_time": float(lam_inf[i]),
                      "quantum_dist": d_quant[:, i].tolist(), "quantum_dist_lower": d_lower[:, i].tolist(),
                      "quantum_dist_upper": d_upper[:, i].tolist(), "classical_dist": d_class[:, i].tolist(),
                      "tangent_log_stretch": tangent[:, i].tolist()} for i in range(n)],
    }, records)
    return fit


# ==============================================================================
# 4. Mode 3 & 4: 3-Site Bose-Hubbard (Classical + Multi-L Trajectories & Poincare)
# ==============================================================================

def solve_mean_field_theta2(n1: float, theta1: float, n2: float, E: float, c_over_c0: float) -> float | None:
    """Solves H_mf = E with dn2/dt > 0 for theta2 on the Poincare section (Fig. 7a)."""
    n3 = 1.0 - n1 - n2
    if n1 <= 0 or n2 <= 0 or n3 <= 0:
        return None
    A = -(math.sqrt(n2 * n3) + math.sqrt(n1 * n2) * math.cos(theta1))
    B = -math.sqrt(n1 * n2) * math.sin(theta1)
    rhs = E - 0.5 * c_over_c0 * (n1 ** 2 + n2 ** 2 + n3 ** 2) + math.sqrt(n1 * n3) * math.cos(theta1)
    R = math.hypot(A, B)
    if R <= 1e-14 or abs(rhs / R) > 1.0:
        return None
    phi = math.atan2(B, A)
    acos_val = math.acos(max(-1.0, min(1.0, rhs / R)))
    for sign in (+1.0, -1.0):
        theta2 = (phi + sign * acos_val) % (2.0 * math.pi)
        # Exact dn2/dt = +dH_mf/d(theta2) > 0 Poincare section condition:
        n2_dot = math.sqrt(n2 * n3) * math.sin(theta2) + math.sqrt(n1 * n2) * math.sin(theta2 - theta1)
        if n2_dot > 0:
            return theta2
    return None


class MeanFieldBoseHubbard:
    """Classical Mean-Field 3-Site Bose-Hubbard solver (Eq. 20)."""

    def __init__(self, c_over_c0: float = 2.0):
        self.c = c_over_c0

    @staticmethod
    def coords_to_amplitudes(n1: float, theta1: float, n2: float, theta2: float) -> np.ndarray:
        n3 = max(0.0, 1.0 - n1 - n2)
        return np.array([
            math.sqrt(n1) * np.exp(1j * theta1),
            math.sqrt(n2) * np.exp(1j * theta2),
            math.sqrt(n3) + 0.0j,
        ], dtype=np.complex128)

    @staticmethod
    def amplitudes_to_coords(a: np.ndarray) -> Tuple[float, float, float, float]:
        n1 = float(np.abs(a[0]) ** 2)
        n2 = float(np.abs(a[1]) ** 2)
        phi3 = float(np.angle(a[2]))
        theta1 = (float(np.angle(a[0])) - phi3) % (2.0 * math.pi)
        theta2 = (float(np.angle(a[1])) - phi3) % (2.0 * math.pi)
        return n1, theta1, n2, theta2

    def rhs(self, a: np.ndarray) -> np.ndarray:
        sum_all = np.sum(a)
        hop = -0.5 * (sum_all - a)
        nonlinear = self.c * (np.abs(a) ** 2) * a
        return -1j * (hop + nonlinear)

    def trajectory(self, a0: np.ndarray, times: np.ndarray, rtol: float = 1e-13) -> np.ndarray:
        """Amplitudes at `times` by DOP853 (8th-order adaptive Runge-Kutta) at relative tolerance rtol.
        Compare two tolerances to estimate the error; the exact flow keeps |a| = 1."""
        from scipy.integrate import solve_ivp

        sol = solve_ivp(lambda _t, a: self.rhs(a), (float(times[0]), float(times[-1])), a0.astype(np.complex128),
                        method="DOP853", t_eval=times, rtol=rtol, atol=1e-2 * rtol)
        if not sol.success:
            raise RuntimeError(f"mean-field integration failed: {sol.message}")
        return sol.y.T

    @staticmethod
    def classical_distance(a1: np.ndarray, a2: np.ndarray, absolute_phases: bool = False) -> float:
        """Continuum limit (L -> inf) of the 4D metric in Eq. (21), using the paper's relative phases
        theta_i = arg(a_i) - arg(a_3). absolute_phases=True compares arg(a_1), arg(a_2) directly, as the
        authors' plotLEcurves.m does for the published Fig. 6 classical curve."""
        if absolute_phases:
            n1_a, n2_a, th1_a, th2_a = abs(a1[0]) ** 2, abs(a1[1]) ** 2, float(np.angle(a1[0])), float(np.angle(a1[1]))
            n1_b, n2_b, th1_b, th2_b = abs(a2[0]) ** 2, abs(a2[1]) ** 2, float(np.angle(a2[0])), float(np.angle(a2[1]))
        else:
            n1_a, th1_a, n2_a, th2_a = MeanFieldBoseHubbard.amplitudes_to_coords(a1)
            n1_b, th1_b, n2_b, th2_b = MeanFieldBoseHubbard.amplitudes_to_coords(a2)
        dn1 = n1_a - n1_b
        dn2 = n2_a - n2_b
        dth1 = abs(th1_a - th1_b) % (2.0 * math.pi)
        dth2 = abs(th2_a - th2_b) % (2.0 * math.pi)
        dth1 = min(dth1, 2.0 * math.pi - dth1) / (2.0 * math.pi)
        dth2 = min(dth2, 2.0 * math.pi - dth2) / (2.0 * math.pi)
        return float(math.sqrt(dn1 ** 2 + dn2 ** 2 + dth1 ** 2 + dth2 ** 2))


class MatrixFreeBoseHubbard:
    """Matrix-free quantum 3-site Bose-Hubbard solver in O(L^4) space & time."""

    def __init__(self, L: int, c_over_c0: float, backend: ArrayBackend):
        self.L = L
        self.N = L * L - 1
        self.c = c_over_c0
        self.backend = backend
        self.xp = backend.xp

        xp = self.xp
        idx = xp.arange(self.N + 1, dtype=xp.float64)
        self.N1, self.N2 = xp.meshgrid(idx, idx, indexing="ij")
        self.N3 = self.N - self.N1 - self.N2
        self.mask = (self.N3 >= 0)
        self.N3_safe = xp.maximum(self.N3, 0.0)

        self.V_diag = (self.c / (2.0 * self.N)) * (
            self.N1 * (self.N1 - 1.0) + self.N2 * (self.N2 - 1.0) + self.N3_safe * (self.N3_safe - 1.0)
        ) * self.mask

        self.hop_12 = xp.sqrt((self.N1 + 1.0) * self.N2) * (self.N3 >= 0) * (self.N1 + 1 <= self.N) * (self.N2 >= 1)
        self.hop_21 = xp.sqrt((self.N2 + 1.0) * self.N1) * (self.N3 >= 0) * (self.N2 + 1 <= self.N) * (self.N1 >= 1)
        self.hop_13 = xp.sqrt((self.N1 + 1.0) * self.N3_safe) * (self.N3 >= 1)
        self.hop_31 = xp.sqrt((self.N3_safe + 1.0) * self.N1) * (self.N3 >= 0) * (self.N1 >= 1)
        self.hop_23 = xp.sqrt((self.N2 + 1.0) * self.N3_safe) * (self.N3 >= 1)
        self.hop_32 = xp.sqrt((self.N3_safe + 1.0) * self.N2) * (self.N3 >= 0) * (self.N2 >= 1)
        self._H: csr_matrix | None = None

    def make_coherent_state(self, n1: float, theta1: float, n2: float, theta2: float) -> Any:
        n3 = 1.0 - n1 - n2
        n1_np = self.backend.to_numpy(self.N1)
        n2_np = self.backend.to_numpy(self.N2)
        n3_np = self.backend.to_numpy(self.N3_safe)
        mask_np = self.backend.to_numpy(self.mask)

        log_amp = 0.5 * (
            gammaln(self.N + 1.0) - gammaln(n1_np + 1.0) - gammaln(n2_np + 1.0) - gammaln(n3_np + 1.0)
            + n1_np * math.log(max(n1, 1e-300))
            + n2_np * math.log(max(n2, 1e-300))
            + n3_np * math.log(max(n3, 1e-300))
        )
        phase = n1_np * theta1 + n2_np * theta2
        psi_np = np.where(mask_np, np.exp(log_amp) * np.exp(1j * phase), 0.0 + 0.0j)
        psi = self.backend.asarray(psi_np, dtype=self.xp.complex128)
        return psi / self.xp.linalg.norm(psi)

    def apply_H(self, psi: Any) -> Any:
        xp = self.xp
        out = self.V_diag * psi
        hop = xp.zeros_like(psi)

        # 1 <-> 2
        hop[1:, :-1] += self.hop_12[:-1, 1:] * psi[:-1, 1:]
        hop[:-1, 1:] += self.hop_21[1:, :-1] * psi[1:, :-1]
        # 1 <-> 3
        hop[1:, :] += self.hop_13[:-1, :] * psi[:-1, :]
        hop[:-1, :] += self.hop_31[1:, :] * psi[1:, :]
        # 2 <-> 3
        hop[:, 1:] += self.hop_23[:, :-1] * psi[:, :-1]
        hop[:, :-1] += self.hop_32[:, 1:] * psi[:, 1:]

        return (out - 0.5 * hop) * self.mask

    def sparse_hamiltonian(self) -> csr_matrix:
        """Eq. (19) as a CSR matrix on the flattened (N+1) x (N+1) Fock grid.
        Grid points with N3 < 0 have no entries, so they stay decoupled and empty."""
        N = self.N
        n1, n2 = np.meshgrid(np.arange(N + 1), np.arange(N + 1), indexing="ij")
        phys = (N - n1 - n2) >= 0
        occ = np.stack([n1[phys], n2[phys], N - n1[phys] - n2[phys]]).astype(np.float64)
        src = (occ[0] * (N + 1) + occ[1]).astype(np.int64)
        rows, cols = [src], [src]
        vals = [(self.c / (2.0 * N)) * np.sum(occ * (occ - 1.0), axis=0)]
        # -(c0/2) a_a^dag a_b moves one boson from mode b to mode a: amplitude sqrt(n_b (n_a + 1))
        for a, b in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)):
            ok = occ[b] > 0
            new = occ[:, ok].copy()
            new[b] -= 1.0
            new[a] += 1.0
            rows.append((new[0] * (N + 1) + new[1]).astype(np.int64))
            cols.append(src[ok])
            vals.append(-0.5 * np.sqrt(occ[b, ok] * (occ[a, ok] + 1.0)))
        dim = (N + 1) ** 2
        return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(dim, dim))

    def propagate(self, psi: Any, t: float) -> Any:
        """exp(-iHt)|psi> by a Chebyshev expansion on the physical Fock states, with a rigorous truncation bound
        of 1e-14 per call (qpd.propagation); the accumulated bound is self.propagation_error_bound."""
        from qpd.propagation import ChebyshevPropagator

        if self._H is None:
            H = self.sparse_hamiltonian()
            self._phys = np.flatnonzero(self.backend.to_numpy(self.mask).ravel())
            self._H = H[self._phys][:, self._phys].tocsr()
            self._props = {}
            self.propagation_error_bound = 0.0
        prop = self._props.get(t)
        if prop is None:
            prop = self._props[t] = ChebyshevPropagator(self._H, t, tol=1e-14)
        vec = self.backend.to_numpy(psi).ravel()
        out = np.zeros_like(vec, dtype=np.complex128)
        out[self._phys] = prop.step(vec[self._phys].astype(np.complex128))
        self.propagation_error_bound += prop.bound
        return self.backend.asarray(out.reshape(self.N + 1, self.N + 1), dtype=self.xp.complex128)

    def project_4d_phase_space(self, psi: Any) -> Any:
        """Exact unitary 2D block-FFT projection onto the L x L x L x L Planck-cell
        basis <l1, v1; l2, v2 | psi> defined in Eq. (A1). Complexity: O(L^4 log L).
        """
        L = self.L
        blocks = psi.reshape((L, L, L, L))
        w = self.backend.fftn(blocks, axes=(1, 3)) / L
        prob = self.xp.abs(w) ** 2
        return prob / self.xp.sum(prob)

    def cell_diagonal_energies(self, normalized: bool = True) -> np.ndarray:
        """<cell|H|cell> for every Planck cell |l1, v1; l2, v2> of Eq. (A1), in the phase convention of
        project_4d_phase_space. Cells reaching past N1 + N2 = N are only partly physical: normalized=True
        divides by <cell|cell> (the energy expectation value; NaN for fully unphysical cells), while
        normalized=False keeps the raw matrix element, as the authors' E_Shell.m does."""
        L, N = self.L, self.N
        H = self.sparse_hamiltonian()
        n = np.arange(L)
        F2 = np.kron(np.exp(2j * math.pi * np.outer(n, n) / L), np.exp(2j * math.pi * np.outer(n, n) / L)) / L
        mask = self.backend.to_numpy(self.mask)
        energies = np.zeros((L, L, L, L))
        for l1 in range(L):
            for l2 in range(L):
                rows = ((l1 * L + n)[:, None] * (N + 1) + (l2 * L + n)[None, :]).ravel()
                e = np.real(np.sum(F2.conj() * (H[rows][:, rows] @ F2), axis=0)).reshape(L, L)
                if normalized:
                    norm = mask[l1 * L:(l1 + 1) * L, l2 * L:(l2 + 1) * L].sum() / (L * L)
                    e = e / norm if norm > 0 else np.full((L, L), np.nan)
                energies[l1, :, l2, :] = e
        return energies


def run_bh_trajectory(args: argparse.Namespace, backend: ArrayBackend) -> None:
    """Reproduces Fig. 6(a) and 6(b) and scales to higher L: compares the classical
    mean-field trajectory against one or more quantum resolutions L.
    """
    L_values = [int(x) for x in args.L_list.split(",")] if args.L_list else [args.L]
    steps = args.steps if args.steps is not None else 160
    c_ratio = getattr(args, "c_ratio", 2.0)
    E_target = getattr(args, "energy_target", 0.8)
    n2_init = _resolve_n2(args)
    pert = getattr(args, "perturbation", 0.001)
    paper = getattr(args, "paper_conventions", False)
    n1_a = 0.220 if args.regime == "regular" else 0.420
    n1_b = n1_a + pert
    theta1_init = 0.8 * math.pi

    theta2_a = solve_mean_field_theta2(n1_a, theta1_init, n2_init, E_target, c_ratio)
    theta2_b = solve_mean_field_theta2(n1_b, theta1_init, n2_init, E_target, c_ratio)
    if theta2_a is None or theta2_b is None:
        raise RuntimeError("Initial (n1, theta1) lies outside the energetically allowed Poincare section.")

    report_interval = 0.05
    solver_mode = getattr(args, "solver", "exact")

    print("=" * 96)
    print(
        f"  [MODE 3] 3-SITE BOSE-HUBBARD TRAJECTORY "
        f"(Regime={args.regime}, L={L_values}, quantum: Chebyshev propagation, mean field: DOP853, "
        f"solver={solver_mode}, paper_conventions={paper})"
    )
    print("=" * 96)

    # mean field: DOP853 at rtol 1e-13; a second run at rtol 1e-11 estimates the error of the distance
    mf = MeanFieldBoseHubbard(c_over_c0=c_ratio)
    times = report_interval * np.arange(steps + 1)
    starts = [mf.coords_to_amplitudes(n1_a, theta1_init, n2_init, theta2_a),
              mf.coords_to_amplitudes(n1_b, theta1_init, n2_init, theta2_b)]
    traj = [mf.trajectory(a0, times) for a0 in starts]
    check = [mf.trajectory(a0, times, rtol=1e-11) for a0 in starts]
    d_check = [mf.classical_distance(check[0][s], check[1][s], absolute_phases=paper) for s in range(steps + 1)]

    models = {}
    states = {}
    kernels = {}
    for L in L_values:
        mod = MatrixFreeBoseHubbard(L, c_ratio, backend)
        models[L] = mod
        states[L] = (
            mod.make_coherent_state(n1_a, theta1_init, n2_init, theta2_a),
            mod.make_coherent_state(n1_b, theta1_init, n2_init, theta2_b),
        )
        geom = GridGeometry(
            shape=(L, L, L, L),
            spacings=(1.0 / L, 1.0 / L, 1.0 / L, 1.0 / L),
            periodic_axes=(1, 3),
        )
        kernels[L] = MultiScaleFFTKernel(geom, backend)
    initial = dict(states)

    header = f"{'c0*t':<8} {'Classical (x1e-3)':<20}" + "".join([f"{f'L={L} (x1e-3)':<18}" for L in L_values])
    print(header)
    print("-" * len(header))

    # dynamics first (sequential in time), then all distances, which are independent of each other
    records, items = [], []
    max_norm_drift = 0.0
    mf_error = 0.0
    for step in range(steps + 1):
        t_val = step * report_interval
        d_class = mf.classical_distance(traj[0][step], traj[1][step], absolute_phases=paper)
        mf_error = max(mf_error, abs(d_class - d_check[step]))
        row: dict[str, Any] = {"c0_t": round(t_val, 4), "classical_dist": d_class}
        for L in L_values:
            psi1, psi2 = states[L]
            max_norm_drift = max(max_norm_drift, abs(backend.scalar(backend.xp.linalg.norm(psi1)) - 1.0))
            items.append((step, L, models[L].project_4d_phase_space(psi1), models[L].project_4d_phase_space(psi2)))
            # state errors e1 + e2 move W1 by at most diameter * (e1 + e2) (qpd.propagation docstring)
            row[f"dynamics_error_bound_L{L}"] = kernels[L].max_cost * getattr(models[L], "propagation_error_bound", 0.0)
        records.append(row)
        if step < steps:
            for L in L_values:
                psi1, psi2 = states[L]
                states[L] = (models[L].propagate(psi1, report_interval), models[L].propagate(psi2, report_interval))

    # propagation check: the Chebyshev truncation is bounded rigorously (dynamics_error_bound_L* in every row);
    # rounding is measured by running both final states back to t = 0 (truncation and rounding of both ways)
    propagation = {}
    for L in L_values:
        back = list(states[L])
        for _ in range(steps):
            back = [models[L].propagate(v, -report_interval) for v in back]
        trips = [float(backend.scalar(backend.xp.linalg.norm(b - a))) for b, a in zip(back, initial[L])]
        propagation[f"L{L}"] = {"round_trip_errors": trips, "w1_effect_estimate": kernels[L].max_cost * sum(trips),
                                "truncation_w1_bound_final": records[-1][f"dynamics_error_bound_L{L}"]}
        print(f"  Propagation at L = {L}: round trip {max(trips):.1e} (both states), effect on W1 about "
              f"{kernels[L].max_cost * sum(trips):.1e} or less; truncation bound "
              f"{records[-1][f'dynamics_error_bound_L{L}']:.1e} (rigorous)")

    if solver_mode == "exact":
        results = _w1_batch([(f"t{step}_L{L}", backend.to_numpy(p1), backend.to_numpy(p2), kernels[L].geometry)
                             for step, L, p1, p2 in items], args)
    else:
        results = [compute_w1(p1, p2, kernels[L], args) for _, L, p1, p2 in items]
    for (step, L, _, _), res in zip(items, results):
        row = records[step]
        row[f"physical_dist_L{L}"] = res["physical_dist"]
        row[f"converged_L{L}"] = res["converged"]
        for key in ("physical_dist_lower", "physical_dist_upper"):
            if key in res:
                row[f"{key}_L{L}"] = res[key]
    for row in records:
        print(f"{row['c0_t']:<8.2f} {row['classical_dist'] * 1e3:<20.4f}"
              + "".join(f"{row[f'physical_dist_L{L}'] * 1e3:<18.4f}" for L in L_values))

    print("-" * len(header))
    print(f"  Max norm drift across all L: {max_norm_drift:.2e}; mean-field distance error estimate: {mf_error:.2e}")
    _export_outputs(args, {
        "mode": "bh-trajectory", "regime": args.regime, "L_values": L_values, "solver": solver_mode,
        "epsilon": args.epsilon if solver_mode == "sinkhorn" else None,
        "c_over_c0": c_ratio, "E": E_target, "n2": n2_init, "theta1": theta1_init,
        "n1_pair": [n1_a, n1_b], "theta2_pair": [theta2_a, theta2_b],
        "report_interval": report_interval, "paper_conventions": paper,
        "quantum_propagation": "Chebyshev expansion, truncation <= 1e-14 per step (rigorous)",
        "mean_field_integrator": "DOP853 rtol 1e-13", "mean_field_distance_error_estimate": mf_error,
        "max_norm_drift": max_norm_drift, "propagation": propagation,
        "classical_phases": "absolute arg(a_i) (authors' plotLEcurves.m)" if paper else "relative arg(a_i) - arg(a_3)",
    }, records)


def get_adaptive_workers(requested: int | None = None) -> int:
    """Number of worker processes: the requested number; else the scheduler's allocation (qpd.resources); else the
    cores available to this process (affinity mask), less a few for the operating system on larger machines.
    """
    if requested is not None and requested > 0:
        return requested
    from qpd.resources import available_cores, scheduled_cores
    if scheduled_cores():
        return scheduled_cores()          # the job's whole allocation
    avail_cpus = available_cores()

    if avail_cpus <= 2:
        return avail_cpus
    elif avail_cpus <= 8:
        return avail_cpus - 1
    elif avail_cpus <= 32:
        return max(2, avail_cpus - 2)
    else:
        return max(4, min(avail_cpus - 4, int(avail_cpus * 0.85)))


def _resolve_n2(args: argparse.Namespace) -> float:
    """Poincare-section coordinate n2: --n2-init if given; otherwise 0.24747 under --paper-conventions
    (the authors' code value, centre of cell row P2 = 2 at L = 10) or the paper's quoted 0.2475."""
    if getattr(args, "n2_init", None) is not None:
        return float(args.n2_init)
    return 0.24747 if getattr(args, "paper_conventions", False) else 0.2475


def _bh_section_points(
    L: int, n2: float, E: float, c_ratio: float, paper_grid: bool, grid_res: int, envelope: bool = False
) -> list[Tuple[int, int, float, float, float | None]]:
    """Points (in1, ith, n1, theta1, theta2 or None if forbidden) on the section n2 = const, E = const, dn2/dt > 0.

    paper_grid: the authors' grids, n1 = d/2 : d : 1 - n2 with d = 1/(3L) and theta1 = M1 2pi/L with
    M1 = 0 : 1/3 : L - 1/3 (CI.m); the energy envelope uses 1/(4L) and 1/4 steps instead (QPSenvelope.m).
    Otherwise grid_res x grid_res points with n1 in [0.02, 0.72] and theta1 in [0, 2pi).
    """
    if paper_grid:
        div = 4 if envelope else 3
        n1_vals = np.arange(0.5 / (div * L), 1.0 - n2 + 1e-12, 1.0 / (div * L))
        th1_vals = np.arange(0.0, L - 1e-9, 1.0 / div) * (2.0 * math.pi / L)
    else:
        n1_vals = np.linspace(0.02, 0.72, grid_res)
        th1_vals = np.linspace(0.0, 2.0 * math.pi, grid_res, endpoint=False)
    return [(i, k, float(n1), float(th1), solve_mean_field_theta2(float(n1), float(th1), n2, E, c_ratio))
            for i, n1 in enumerate(n1_vals) for k, th1 in enumerate(th1_vals)]


def _bh_dense_bytes(sizes: list[int], D: int, n_states: int, cells: int, lean) -> float:
    """Peak bytes of the dense Bose-Hubbard path. DenseProvider solves the sectors largest first: while sector i is
    solved, the eigenvectors of the larger ones are kept (n^2 reals each) and sector i's route holds EIGH_PEAK
    n_i^2 (qpd.spectral.eigh_driver); plus states and interval buffers (qpd.longtime). lean: one flag or one per
    sector."""
    leans = list(lean) if isinstance(lean, (list, tuple)) else [lean] * len(sizes)
    kept, peak = 0, 0
    for n, ln in sorted(zip(sizes, leans), key=lambda t: -t[0]):
        peak = max(peak, kept + EIGH_PEAK[eigh_driver(n, np.float64, ln)] * n * n)
        kept += n * n
    return 8.0 * max(peak, kept) + 16.0 * D * n_states + 2.0 ** 31 + 16.0 * 256 * (D + cells)


def _slice_progress(i: int, n: int) -> None:
    """Progress of a sliced run: about 20 lines over its n intervals, and the last one."""
    if i % max(1, n // 20) == 0 or i == n:
        print(f"    slice {i}/{n}", flush=True)


def run_bh_poincare(args: argparse.Namespace, backend: ArrayBackend) -> None:
    """Fig. 7(b): quantum chaos measure on the Poincare section, following the paper's Sec. V B.

    rho_inf is the exact infinite-time average from the S3 symmetry sectors (A1, A2, E; qpd.spectral): levels of
    different sectors are never merged, the two partners of an E level always are (qpd.spectral docstring). Planck
    cells are kept if their energy <cell|H|cell>/N lies within mu +/- 3 sigma of the energy envelope of all section
    coherent states (mu and sigma from <H> and <H^2> of those states, no eigenvectors needed); the ergodic
    reference rho_erg is that envelope smoothed over the eigen-index (--erg-smooth levels, MATLAB smooth, averaged
    over eigenspaces and over runs of levels closer than tau, so it depends on no arbitrary basis or order).
    Upsilon = exact W_1 between rho_inf and rho_erg projected on those cells (Eq. 21 metric).
    Eigenpairs: dense per sector while they fit in memory, else spectrum slicing (qpd.slicing); --eigensolver.
    Everything is streamed through qpd.longtime: no D x D matrix is formed. Each value carries a bound on its
    change from the eigenvector errors (eigvec_w1_error_bound).
    --paper-conventions uses the authors' grids, n2 = 0.24747, their shell bounds (64.3, 93.3) at L = 10, their
    1e-6 degeneracy tolerance (merging levels of any sectors) and unnormalized cell energies.
    """
    from qpd.longtime import DenseProvider, SectorBlock, long_time_cells, long_time_cells_sliced

    L = args.L
    N = L * L - 1
    c_ratio = getattr(args, "c_ratio", 2.0)
    E_target = getattr(args, "energy_target", 0.8)
    paper = getattr(args, "paper_conventions", False)
    n2_sec = _resolve_n2(args)
    workers = get_adaptive_workers(getattr(args, "workers", None))
    t_start = time.perf_counter()
    shard = _parse_shard(getattr(args, "shard", None))
    shard_dir = getattr(args, "shard_dir", None)
    if shard_dir and getattr(args, "eigensolver", "auto") != "sliced":
        raise SystemExit("--shard / --shard-dir split the slicing intervals of bh-poincare: add --eigensolver sliced")

    model = MatrixFreeBoseHubbard(L, c_ratio, ArrayBackend("numpy"))
    phys = np.flatnonzero(model.backend.to_numpy(model.mask).ravel())
    D = len(phys)
    print("=" * 94)
    print(f"  [MODE 4] 3-SITE BOSE-HUBBARD QUANTUM POINCARE SECTION (L={L}, N={N}, dim={D}, "
          f"n2={n2_sec}, paper_conventions={paper}, workers={workers})")
    print("=" * 94)

    n1_occ, n2_occ = np.unravel_index(phys, (N + 1, N + 1))
    H = model.sparse_hamiltonian()[phys][:, phys].tocsr()
    blocks = [SectorBlock(lab, B, Hb, lab == "E")
              for lab, B, Hb in bh_sector_blocks(H, np.stack([n1_occ, n2_occ, N - n1_occ - n2_occ]))]
    sizes = [b.H.shape[0] for b in blocks]

    def states(points):
        valid = [p for p in points if p[4] is not None]
        return valid, np.column_stack([model.make_coherent_state(p[2], p[3], n2_sec, p[4]).ravel()[phys]
                                       for p in valid])

    _, env_states = states(_bh_section_points(L, n2_sec, E_target, c_ratio, paper, args.bh_grid, envelope=True))
    scan = _bh_section_points(L, n2_sec, E_target, c_ratio, paper, args.bh_grid)
    valid, scan_states = states(scan)

    # energy envelope: mean and spread of H over the section states (exact: sum_n env_n E_n = <psi|H|psi>)
    Hs = H @ env_states
    mu = float(np.real(np.vdot(env_states, Hs)) / env_states.shape[1])
    sigma = float(math.sqrt(max(np.real(np.vdot(Hs, Hs)) / env_states.shape[1] - mu * mu, 0.0)))
    e_low, e_up = (64.3, 93.3) if (paper and L == 10) else (mu - 3.0 * sigma, mu + 3.0 * sigma)
    with np.errstate(invalid="ignore"):
        cell_energy = model.cell_diagonal_energies(normalized=not paper) / N
        shell_idx = np.flatnonzero(((cell_energy > e_low / N) & (cell_energy < e_up / N)).ravel())
    print(f"  Energy envelope mu={mu:.2f}, sigma={sigma:.2f}; shell ({e_low:.2f}, {e_up:.2f}) keeps "
          f"{len(shell_idx)} of {L ** 4} cells; sectors {dict(zip([b.label for b in blocks], sizes))}")

    def cell_fn(U):
        out = np.empty((len(shell_idx), U.shape[1]), np.complex128)
        for s in range(0, U.shape[1], 16):
            block = np.zeros((L ** 4, min(16, U.shape[1] - s)), np.complex128)
            block[phys] = U[:, s:s + 16]
            out[:, s:s + 16] = (np.fft.fftn(block.reshape(L, L, L, L, -1), axes=(1, 3)) / L).reshape(L ** 4, -1)[shell_idx]
        return out

    n_states = scan_states.shape[1] + env_states.shape[1]
    choice = getattr(args, "eigensolver", "auto")
    lean = [False] * len(sizes)                    # per sector: MRRR only where divide and conquer does not fit
    dense_bytes = lambda: _bh_dense_bytes(sizes, D, n_states, len(shell_idx), lean)
    if choice == "auto":
        from qpd.resources import available_bytes
        budget = 0.85 * available_bytes()
        for i in sorted(range(len(sizes)), key=lambda j: -sizes[j]):
            if dense_bytes() <= budget:
                break
            lean[i] = True
        choice = "dense" if dense_bytes() <= budget else "sliced"
    merge_tol = 1e-6 if paper else None
    eig_diag: dict[str, Any] = {}
    t_eig = time.perf_counter()
    if choice == "dense":
        require(dense_bytes(), f"bh-poincare dense sectors at L = {L}")
        prov = DenseProvider(blocks, xp=backend.xp, lean=lean)
        out = long_time_cells(blocks, prov, cell_fn, scan_states, env_states, smooth_span=args.erg_smooth,
                              merge_tol=merge_tol)
        solver = "dense sector eigendecompositions (" + ", ".join(
            f"{b.label}: " + (f"LAPACK {EIGH_LABEL[d]}" if d in EIGH_LABEL else "cuSOLVER syevd")
            for b, d in zip(blocks, prov.drivers)) + ")"
        eig_diag = {"pairing_radius": dict(zip([b.label for b in blocks], prov.radius)),
                    "orthonormality_defect": dict(zip([b.label for b in blocks], prov.defects))}
        del prov
    else:
        kw = dict(smooth_span=args.erg_smooth, merge_tol=merge_tol, per_interval=getattr(args, "slice_size", 1500),
                  workers=workers, progress=_slice_progress)
        if shard is not None:                       # part i of n: every n-th slicing interval from the i-th
            part = long_time_cells_sliced(blocks, cell_fn, len(shell_idx), scan_states, env_states, shard=shard, **kw)
            _write_part(args, {"part": part, "seconds": time.perf_counter() - t_eig}, ".pkl")
            return
        parts = _read_parts(args, ".pkl") if shard_dir else None
        out = long_time_cells_sliced(blocks, cell_fn, len(shell_idx), scan_states, env_states,
                                     parts=[p["part"] for p in parts] if parts else None, **kw)
        solver = f"spectrum slicing, {out['intervals']} intervals (shift-invert Lanczos, qpd.slicing)" + \
            (f", solved in {len(parts)} parts (separate jobs)" if parts else "")
        eig_diag = {"pairing_radius": out["max_radius"], "max_eigen_residual": out["max_residual"]}
        if parts:
            eig_diag["parts"] = [{"shard": p["shard"], "host": p["host"], "seconds": p["seconds"],
                                  "created_utc": p["provenance"]["created_utc"],
                                  "intervals": len(p["part"]["results"])} for p in parts]
    t_eig = time.perf_counter() - t_eig
    p_inf, p_erg = out["p_inf"], out["p_erg"]
    grid_erg = np.zeros(L ** 4)
    grid_erg[shell_idx] = p_erg / p_erg.sum()
    captured = p_inf.sum(axis=0)
    cross = cross_sector_splittings(out["values"], out["sectors"])
    print(f"  Eigenpairs: {solver}; tau {out['tau']:.1e}; {out['merged_groups']} merged groups beyond symmetry "
          f"multiplets; cross-sector splittings {cross} ({t_eig:.1f} s)")

    # Infinite-time averages of the scan states, projected on the shell
    tasks = []
    for i in range(len(valid)):
        grid_inf = np.zeros(L ** 4)
        grid_inf[shell_idx] = p_inf[:, i] / captured[i]
        tasks.append((grid_inf, grid_erg, (L, L, L, L), (1.0 / L,) * 4, (1, 3), args.support_tol))
    results = _parallel_map(_exact_w1_on_grid, tasks, workers)

    # change of each value from the eigenvector errors (qpd.longtime docstring): W1 moves by at most
    # diameter/2 times the l1 change of each normalized distribution, which is at most twice the unnormalized one
    # divided by the computed mass; each scan state has its own l1 bound
    diam = _GridOnlyKernel(GridGeometry((L, L, L, L), (1.0 / L,) * 4, (1, 3))).max_cost
    w1_bound = lambda eps_scan_i, frac, eps_erg: 0.5 * diam * (2.0 * eps_scan_i / frac + 2.0 * eps_erg / p_erg.sum())
    by_point = {(p[0], p[1]): (res, float(captured[i]),
                               w1_bound(out["eps_scan_states"][i], captured[i], out["eps_erg"]),
                               # the Cauchy-Schwarz form alone (dense only), recorded alongside for comparison
                               w1_bound(out["eps_scan_cauchy_schwarz"], captured[i], out["eps_erg_cauchy_schwarz"])
                               if "eps_erg_cauchy_schwarz" in out else None)
                for i, (p, res) in enumerate(zip(valid, results))}
    records = []
    for in1, ith, n1_val, th1_val, th2_val in scan:
        res, frac, bound, bound_cs = by_point.get((in1, ith), (None, None, None, None))
        records.append({
            "in1": in1,
            "ith": ith,
            "n1": n1_val,
            "theta1_over_2pi": th1_val / (2.0 * math.pi),
            "allowed": res is not None,
            "chaos_measure": res["physical_dist"] if res else None,
            "chaos_measure_lower": res.get("physical_dist_lower") if res else None,
            "chaos_measure_upper": res.get("physical_dist_upper") if res else None,
            "eigvec_w1_error_bound": bound,
            "eigvec_w1_error_bound_cauchy_schwarz": bound_cs,
            "captured_fraction": frac,
            "converged": res["converged"] if res else None,
        })
    vals = [r["chaos_measure"] for r in records if r["allowed"]]
    print(f"  {len(valid)} allowed points: Upsilon in [{min(vals):.4f}, {max(vals):.4f}], captured fraction "
          f"{100 * captured.mean():.1f}% +/- {100 * captured.std():.1f}%, eigenvector W1 error <= "
          f"{max(r['eigvec_w1_error_bound'] for r in records if r['allowed']):.1e} ({time.perf_counter() - t_start:.1f} s)")
    _export_outputs(args, {
        "mode": "bh-poincare", "L": L, "N": N, "dim": D, "n2": n2_sec, "E": E_target, "c_over_c0": c_ratio,
        "paper_conventions": paper, "grid": "authors' 1/(3L) x 1/3 grid" if paper else f"{args.bh_grid}x{args.bh_grid}",
        "time_average": "exact infinite-time average (sector eigenpairs, streamed)",
        "degeneracies": "authors' 1e-6 tolerance across sectors" if paper else
                        "levels of different S3 sectors never merged; E partners always; inside a sector, levels "
                        "closer than tau merged (qpd.spectral, qpd.longtime)",
        "tau": out["tau"], "merged_groups": out["merged_groups"], "cross_sector_splittings": cross,
        "energy_mean": mu, "energy_sigma": sigma, "shell_bounds": [e_low, e_up], "shell_cells": int(len(shell_idx)),
        "erg_smooth": args.erg_smooth, "captured_fraction_mean": float(captured.mean()),
        "ergodic_reference": "envelope smoothed over the eigen-index, averaged within eigenspaces and within runs "
                             "of levels closer than tau (basis- and order-invariant form of the authors' definition)",
        "eigensolver": solver, "sector_sizes": dict(zip([b.label for b in blocks], sizes)),
        "eigen_seconds": t_eig, "eigvec_l1_error_bound_scan": out["eps_scan"], "eigvec_sin_theta_max": out["theta"],
        "eigvec_l1_error_bound_ergodic": out["eps_erg"],
        "eigvec_bound_terms": {k: out[k] for k in ("S", "eta", "eps_scan_weighted_max", "eps_scan_cauchy_schwarz",
                                                   "eps_erg_weighted", "eps_erg_cauchy_schwarz") if k in out},
        "captured_fraction_std": float(captured.std()), "solver": "exact", **eig_diag,
    }, records)


def run_bh_initial(args: argparse.Namespace, backend: ArrayBackend) -> None:
    """Exact W_1 between the two Fig. 6 coherent states at t = 0 for every L in --L-list (no dynamics).

    It shows how the coarse-grained distance compares with the
    classical separation as the Planck cells shrink. --theta2-zero puts both states at theta2 = 0 (off the
    E = 0.8 shell), a pure n1 displacement whose classical distance equals --perturbation exactly.
    """
    L_values = [int(x) for x in args.L_list.split(",")] if args.L_list else [args.L]
    c_ratio = getattr(args, "c_ratio", 2.0)
    E_target = getattr(args, "energy_target", 0.8)
    n2 = _resolve_n2(args)
    pert = getattr(args, "perturbation", 0.001)
    n1_a = 0.220 if args.regime == "regular" else 0.420
    n1_b = n1_a + pert
    th1 = 0.8 * math.pi
    if args.theta2_zero:
        th2_a = th2_b = 0.0
    else:
        th2_a = solve_mean_field_theta2(n1_a, th1, n2, E_target, c_ratio)
        th2_b = solve_mean_field_theta2(n1_b, th1, n2, E_target, c_ratio)
        if th2_a is None or th2_b is None:
            raise RuntimeError("Initial (n1, theta1) lies outside the energetically allowed Poincare section.")
    mf = MeanFieldBoseHubbard(c_ratio)
    d_class = mf.classical_distance(mf.coords_to_amplitudes(n1_a, th1, n2, th2_a), mf.coords_to_amplitudes(n1_b, th1, n2, th2_b))
    solver_mode = getattr(args, "solver", "exact")

    print("=" * 96)
    print(f"  [MODE bh-initial] t = 0 DISTANCE vs L (regime={args.regime}, theta2_zero={args.theta2_zero}, "
          f"solver={solver_mode}, classical={d_class:.6e})")
    print("=" * 96)
    records = []
    for L in L_values:
        model = MatrixFreeBoseHubbard(L, c_ratio, backend)
        pa = model.project_4d_phase_space(model.make_coherent_state(n1_a, th1, n2, th2_a))
        pb = model.project_4d_phase_space(model.make_coherent_state(n1_b, th1, n2, th2_b))
        kernel = MultiScaleFFTKernel(GridGeometry((L, L, L, L), (1.0 / L,) * 4, (1, 3)), backend)
        res = compute_w1(pa, pb, kernel, args)
        rec = {"L": L, "N_bosons": L * L - 1, "cells": L ** 4, "classical_dist": d_class,
               "physical_dist": res["physical_dist"], "ratio_to_classical": res["physical_dist"] / d_class,
               "converged": res["converged"], "seconds": res["seconds"]}
        for key in ("physical_dist_lower", "physical_dist_upper", "active_sources", "active_sinks", "truncation_bound"):
            if key in res:
                rec[key] = res[key]
        records.append(rec)
        print(f"  L={L:3d} cells={L ** 4:8d}  W1={res['physical_dist']:.6e}  W1/classical={rec['ratio_to_classical']:.4f}  "
              f"({res['seconds']:.1f} s)")
    _export_outputs(args, {
        "mode": "bh-initial", "regime": args.regime, "solver": solver_mode, "n1_pair": [n1_a, n1_b], "theta1": th1,
        "theta2_pair": [th2_a, th2_b], "n2": n2, "theta2_zero": bool(args.theta2_zero), "classical_dist": d_class,
    }, records)


# ==============================================================================
# 5. Mode 5: Spin-1/2 XXZ Chain (exact W1 as a min-cost flow on a sparse graph)
# ==============================================================================

def build_spin_subspace(n_spins: int, n_up: int) -> list[Tuple[int, ...]]:
    """The (n_spins choose n_up) S^z basis states as sorted tuples of up-spin sites, in lexicographic order."""
    return list(itertools.combinations(range(n_spins), n_up))


def _spin_masks(states: list[Tuple[int, ...]]) -> np.ndarray:
    sites = np.array(states, dtype=np.int64).reshape(len(states), -1)
    return np.bitwise_or.reduce(np.left_shift(np.int64(1), sites), axis=1, initial=np.int64(0))


def _mask_index(masks: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Positions of the bit masks `query` in the array `masks` (all must be present)."""
    order = np.argsort(masks)
    pos = np.minimum(np.searchsorted(masks[order], query), masks.size - 1)
    if not np.array_equal(masks[order][pos], query):
        raise ValueError("configuration missing from the basis")
    return order[pos]


def spin_hop_edges(states: list[Tuple[int, ...]], n_spins: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Graph of the Eq. (23) metric: an up-spin hops to the empty neighbouring site on its right (cost 1).

    Spins cannot pass each other, so a hop changes exactly one sorted position by one unit: every path between x
    and y has at least sum_r |x_r - y_r| hops, and moving the spins in order achieves it. Returns (eu, ev, nodes).
    """
    masks = _spin_masks(states)
    eu, ev = [np.empty(0, np.int64)], [np.empty(0, np.int64)]
    for site in range(n_spins - 1):
        u = np.flatnonzero(((masks >> site) & 1) & (1 - ((masks >> (site + 1)) & 1)))
        eu.append(u)
        ev.append(_mask_index(masks, masks[u] ^ (np.int64(1) << site) ^ (np.int64(1) << (site + 1))))
    return np.concatenate(eu), np.concatenate(ev), len(states)


def spin_hamming_edges(states: list[Tuple[int, ...]], n_spins: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Two-layer graph whose shortest paths are the Hamming distance |x xor y| (the authors' Fig. 9 metric).

    Every k-spin configuration is joined, at cost 1, to the (k-1)-spin configurations obtained by removing one up
    spin. A step flips one site, so a path needs at least |x xor y| steps; removing a spin of x \\ y and adding
    one of y \\ x, repeatedly, achieves it. The (k-1) layer carries no mass. Returns (eu, ev, nodes).
    """
    k = len(states[0])
    if k == 0 or len(states) == 1:
        return np.empty(0, np.int64), np.empty(0, np.int64), len(states)
    masks = _spin_masks(states)
    low = _spin_masks(list(itertools.combinations(range(n_spins), k - 1)))
    eu, ev = [], []
    for site in range(n_spins):
        u = np.flatnonzero((masks >> site) & 1)
        eu.append(u)
        ev.append(len(states) + _mask_index(low, masks[u] ^ (np.int64(1) << site)))
    return np.concatenate(eu), np.concatenate(ev), len(states) + len(low)


def build_xxz_hamiltonian(
    states: list[Tuple[int, ...]],
    n_spins: int,
    eps_defect: float,
    defect_site: int = 1,
    J1: float = 1.0,
    J2: float = 0.5,
) -> csc_matrix:
    dim = len(states)
    state_to_idx = {s: i for i, s in enumerate(states)}
    rows, cols, vals = [], [], []

    for idx, s in enumerate(states):
        s_set = set(s)
        diag = 0.5 * eps_defect if defect_site in s_set else -0.5 * eps_defect
        for i in range(n_spins - 1):
            si = 0.5 if i in s_set else -0.5
            sj = 0.5 if (i + 1) in s_set else -0.5
            diag += J2 * si * sj
            if (i in s_set) != ((i + 1) in s_set):
                s_flip = tuple(sorted(s_set ^ {i, i + 1}))
                nbr_idx = state_to_idx[s_flip]
                rows.append(idx)
                cols.append(nbr_idx)
                vals.append(0.5 * J1)
        rows.append(idx)
        cols.append(idx)
        vals.append(diag)

    return csc_matrix((vals, (rows, cols)), shape=(dim, dim))


def _authors_spacing_distribution(eigs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Port of the authors' scSys.eSpacingGet behind Fig. 8: spacings from the middle 90% of the spectrum,
    each divided by the mean of a local group of 4 spacings, histogrammed in bins of 0.1 and sampled at 100
    points on [0, max spacing] exactly as their code does (including its one-bin offset)."""
    eigs = np.sort(eigs)
    grp = 4
    n = len(eigs)
    per = 0.1 * n
    half = int(per / 2)
    spc = []
    for j in range(int((n - per) / grp)):
        avg = (eigs[half + grp * j] - eigs[half + grp * (j - 1)]) / grp
        for i in range(grp * (j - 1), grp * j):
            spc.append((eigs[half + i] - eigs[half + i - 1]) / avg)
    spc = np.array(spc)
    spc_max = float(spc.max())
    bin_size = 0.1
    edges = bin_size * (np.arange(int(spc_max / bin_size)) - 1.0)
    counts = np.array([np.sum((spc >= edges[i]) & (spc <= edges[i + 1])) for i in range(len(edges) - 1)], dtype=float)
    density = counts / np.sum(counts * bin_size)
    x = np.linspace(0.0, spc_max, 100)
    return x, density[np.clip((x / bin_size).astype(int), 0, len(density) - 1)]


def _mean_r_ratio(eigs: np.ndarray, keep: float = 0.8) -> float:
    """Mean consecutive-spacing ratio <min(s_n, s_n+1) / max(s_n, s_n+1)> over the central `keep` fraction of
    the spectrum (needs no unfolding): about 0.386 for Poisson (integrable), about 0.53 for GOE (chaotic)."""
    e = np.sort(eigs)
    cut = int(len(e) * (1.0 - keep) / 2.0)
    s = np.diff(e[cut:len(e) - cut])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])
    return float(np.mean(r[np.isfinite(r)]))


def _basis_state_long_time(evals: np.ndarray, evecs: np.ndarray, eig_res: np.ndarray, H_norm: float,
                           rows: np.ndarray):
    """Infinite-time distributions over the basis of the basis states `rows`, from a complete dense real
    eigendecomposition of one Hermitian matrix (one sector), with a bound per state on the l1 error of its
    unnormalized distribution from the eigenvector errors (qpd.longtime docstring, one sector: the smaller of the
    population-weighted form (a) and the Cauchy-Schwarz form (b)). Levels closer than tau = max(1e-10 ||H||,
    numerical resolution) form one eigenspace. Returns (p_long (dim x states), bounds, bounds (a), bound (b),
    info)."""
    from qpd.longtime import orthonormal_basis_residuals, scan_state_bounds
    defect = orthonormality_defect(evecs)              # ||V^T V - I||_F >= the 2-norm the bound needs
    radius = pairing_radius(float(np.linalg.norm(eig_res)), defect, H_norm, float(np.abs(evals).max()))
    tau = max(1e-10 * H_norm, _eigen_resolution(radius))      # one sector: qpd.spectral, qpd.longtime
    groups = degenerate_groups(evals, tau)
    sin_t = sin_theta_bounds(evals, orthonormal_basis_residuals(evals, eig_res, groups, defect), groups,
                             r_global={0: radius})
    S = math.fsum(sin_t ** 2)
    gid = np.empty(evals.size, np.int64)
    for k, g in enumerate(groups):
        gid[g] = k
    pop = np.zeros((len(groups), rows.size))            # computed populations a_g^2 of every group
    np.add.at(pop, gid, np.abs(evecs[rows].T) ** 2)
    weighted, cauchy_schwarz = scan_state_bounds(sin_t @ np.sqrt(pop), pop.sum(axis=0), S, defect)
    p_long = np.zeros((evals.size, rows.size))
    singles = np.array([g[0] for g in groups if g.size == 1], dtype=np.int64)
    for st in range(0, singles.size, 1024):
        Vb = evecs[:, singles[st:st + 1024]]
        p_long += (Vb ** 2) @ (Vb[rows].T ** 2)
    for g in (g for g in groups if g.size > 1):
        p_long += (evecs[:, g] @ evecs[rows][:, g].T) ** 2
    info = {"tau": tau, "merged_groups": int(sum(g.size > 1 for g in groups)), "pairing_radius": radius,
            "orthonormality_defect": defect, "S": S}
    return p_long, np.minimum(weighted, cauchy_schwarz), weighted, cauchy_schwarz, info


def run_spin_chain(args: argparse.Namespace, backend: ArrayBackend | None = None) -> None:
    """Fig. 8 and Fig. 9: level-spacing statistics and the chaos measure of the localized block states.

    Default metric: Eq. (23), L1 distance between sorted up-spin positions; --paper-conventions: Hamming distance,
    which is what the authors' spinChainStatDir.py used for the published Fig. 9. Either way W1 is an exact
    min-cost flow on a sparse graph whose shortest paths are that metric (qpd.transport.graph_w1), with a
    certified interval. The long-time average is the exact infinite-time average (levels closer than tau =
    max(1e-10 ||H||, numerical resolution) treated as one eigenspace; a bound on the effect of the eigenvector errors
    is recorded); --finite-time-average replaces it by 80 snapshots.
    """
    from qpd.transport import graph_w1

    n_spins = args.n_spins
    n_up = args.n_up
    paper = getattr(args, "paper_conventions", False)
    device_name = backend.device if backend else "CPU"
    states = build_spin_subspace(n_spins, n_up)
    dim = len(states)
    state_to_idx = {s: i for i, s in enumerate(states)}
    eu, ev, n_nodes = (spin_hamming_edges if paper else spin_hop_edges)(states, n_spins)

    def spin_w1(p: np.ndarray, q: np.ndarray) -> dict[str, Any]:
        return graph_w1(p, q, eu, ev, n_nodes=n_nodes)

    metric = "Hamming (authors' code, published Fig. 9)" if paper else "L1 between sorted up-spin positions (Eq. 23)"
    print("=" * 90)
    print(f"  [MODE 5] XXZ SPIN CHAIN (N={n_spins}, k={n_up}, dim={dim}, metric: {metric}, device={device_name})")
    print("=" * 90)

    records = []
    p_uniform = np.full(dim, 1.0 / dim, dtype=np.float64)
    use_exact_diag = not getattr(args, "finite_time_average", False)
    lean = False
    if use_exact_diag:      # the dense H and its eigensolver: EIGH_PEAK n^2 reals at the peak (qpd.spectral)
        lean = _choose_lean(8.0 * EIGH_PEAK[eigh_driver(dim)] * dim * dim + 2 ** 28,
                            8.0 * EIGH_PEAK["evr"] * dim * dim + 2 ** 28,
                            f"exact long-time average of the XXZ chain (dimension {dim})")
    on_cpu = backend is None or backend.xp is np
    route = ("LAPACK " + EIGH_LABEL[eigh_driver(dim, np.float64, lean)]) if on_cpu else "cuSOLVER syevd"
    block_states = [tuple(range(pos, pos + n_up)) for pos in range(n_spins - n_up + 1)]
    # largest distance of the metric (Eq. 23: all k spins moved across the other N - k sites; Hamming: 2 min(k, N-k))
    diam = float(2 * min(n_up, n_spins - n_up)) if paper else float(n_up * (n_spins - n_up))
    eig_meta: dict[str, Any] = {}

    # Part A: level statistics (Fig. 8) and the chaos measure of all N - k + 1 localized block states (Fig. 9)
    for eps_defect in [float(x) for x in args.defect_eps.split(",")]:
        H_mat = build_xxz_hamiltonian(states, n_spins, eps_defect=eps_defect)
        if use_exact_diag:
            evals, evecs, eig_res = dense_hermitian_eig(H_mat.tocsr(), xp=backend.xp if backend else np, lean=lean)
            H_norm = float(np.max(np.asarray(abs(H_mat).sum(axis=1)).ravel()))
            rows = np.array([state_to_idx[s] for s in block_states])
            p_long, eps_states, eps_weighted, eps_cs, info = _basis_state_long_time(evals, evecs, eig_res, H_norm,
                                                                                    rows)
            del evecs
            # W1 moves by at most diameter / 2 times the l1 change of the normalized distribution, at most twice
            # the unnormalized one
            bound_by_pos = diam * eps_states
            eig_meta[f"eps{eps_defect}"] = {
                "tau": info["tau"], "merged_groups": info["merged_groups"], "max_eigen_residual": float(eig_res.max()),
                "eigvec_l1_error_bound": float(eps_states.max()), "eigvec_w1_error_bound": float(bound_by_pos.max()),
                "eigvec_w1_error_bound_cauchy_schwarz": float(diam * eps_cs),
                "eigvec_bound_terms": {"S": info["S"], "eta": info["orthonormality_defect"],
                                       "eps_scan_weighted_max": float(eps_weighted.max())},
                "pairing_radius": info["pairing_radius"], "orthonormality_defect": info["orthonormality_defect"],
                "eigensolver": route}
        else:
            try:
                require(24.0 * dim * dim, f"XXZ eigenvalues (dimension {dim})")
                evals = np.linalg.eigvalsh(H_mat.toarray())
            except MemoryError as err:
                print(f"  [!] level statistics skipped: {err}")
                evals = None
            p_long = []
            for s in block_states:
                psi0 = np.zeros(dim, dtype=np.complex128)
                psi0[state_to_idx[s]] = 1.0
                snaps = expm_multiply(-1j * H_mat, psi0, start=0.0, stop=200.0, num=80)
                p_long.append(np.mean(np.abs(snaps) ** 2, axis=0))
            p_long = np.array(p_long).T

        if evals is not None:
            x_s, y_s = _authors_spacing_distribution(evals)
            records.extend({"experiment": "level_spacing", "defect_epsilon": eps_defect, "s": float(x), "density": float(y)}
                           for x, y in zip(x_s, y_s))
            mean_r = _mean_r_ratio(evals)
            records.append({"experiment": "level_spacing_summary", "defect_epsilon": eps_defect, "mean_r": mean_r,
                            "n_levels": len(evals), "near_degenerate_pairs": int(np.sum(np.diff(np.sort(evals)) < 1e-8))})
            print(f"\n--- Defect amplitude epsilon = {eps_defect}: <r> = {mean_r:.4f} (Poisson 0.386, GOE 0.531) ---")

        print(f"{'Position':<10} {'Occupied Sites':<24} {'Chaos Measure (Exact W1)':<26} {'Sec':<10}")
        print("-" * 74)
        for pos_idx, occ_tuple in enumerate(block_states):
            p_long_time = p_long[:, pos_idx] / np.sum(p_long[:, pos_idx])
            res = spin_w1(p_long_time, p_uniform)
            print(f"{pos_idx + 1:<10} {str(occ_tuple):<24} {res['value']:<26.6f} {res['seconds']:<10.4f}")
            rec = {
                "experiment": "fig9_chaos_measure",
                "defect_epsilon": eps_defect,
                "position": pos_idx + 1,
                "occupied_sites": str(occ_tuple),
                "chaos_measure_w1": res["value"],
                "chaos_measure_w1_lower": res["lower"],
                "chaos_measure_w1_upper": res["upper"],
                "converged": res["converged"],
                "seconds": res["seconds"],
            }
            if use_exact_diag:
                rec["eigvec_w1_error_bound"] = float(bound_by_pos[pos_idx])
                rec["eigvec_w1_error_bound_cauchy_schwarz"] = float(diam * eps_cs)
            records.append(rec)

    # Part B: Krylov time evolution of the physical distance between two neighbouring orthogonal spin states
    print("\n--- Krylov Time Evolution Between Two Close Orthogonal Spin States (eps=0.5) ---")
    H_chaotic = build_xxz_hamiltonian(states, n_spins, eps_defect=0.5)
    psi1_0 = np.zeros(dim, dtype=np.complex128)
    psi2_0 = np.zeros(dim, dtype=np.complex128)
    psi1_0[state_to_idx[tuple(range(0, n_up))]] = 1.0
    psi2_0[state_to_idx[tuple(range(0, n_up - 1)) + (n_up,)]] = 1.0

    from qpd.propagation import ChebyshevPropagator

    prop = ChebyshevPropagator(H_chaotic.tocsr(), 1.0, tol=1e-14)
    psi1_t, psi2_t = [psi1_0], [psi2_0]
    for _ in range(10):
        psi1_t.append(prop.step(psi1_t[-1]))
        psi2_t.append(prop.step(psi2_t[-1]))
    state_error_bound = prop.error_bound                      # truncation, both states, all steps

    print(f"{'Time t':<10} {'Inner Product <1|2>':<22} {'Physical Distance W1(t)':<26} {'Sec':<10}")
    print("-" * 74)
    for idx_t, t_val in enumerate(np.linspace(0.0, 10.0, 11)):
        p1 = np.abs(psi1_t[idx_t]) ** 2
        p2 = np.abs(psi2_t[idx_t]) ** 2
        p1 /= np.sum(p1)
        p2 /= np.sum(p2)
        overlap = float(np.abs(np.vdot(psi1_t[idx_t], psi2_t[idx_t])))
        res = spin_w1(p1, p2)
        print(f"{t_val:<10.2f} {overlap:<22.2e} {res['value']:<26.6f} {res['seconds']:<10.4f}")
        records.append({
            "experiment": "krylov_trajectory",
            "time": float(t_val),
            "inner_product": overlap,
            "physical_dist_w1": res["value"],
            "physical_dist_w1_lower": res["lower"],
            "physical_dist_w1_upper": res["upper"],
            "converged": res["converged"],
            "seconds": res["seconds"],
        })

    _export_outputs(args, {
        "mode": "spin-chain", "n_spins": n_spins, "n_up": n_up, "defect_site_0based": 1, "paper_conventions": paper,
        "solver": "exact min-cost flow (qpd.netsimplex) on the " + ("two-layer Hamming graph" if paper else "hop graph")
                  + ", certified interval",
        "krylov_trajectory_propagation": "Chebyshev, dt = 1",
        "krylov_trajectory_state_error_bound": state_error_bound,     # W1 moves by <= graph diameter * this
        "metric": metric,
        "long_time_average": "exact infinite-time average" if use_exact_diag else "mean of 80 snapshots up to t=200",
        "eigen": eig_meta,
        "level_spacing": "authors' eSpacingGet procedure (local unfolding over groups of 4 levels)",
    }, records)


# ==============================================================================
# 6. Single-Pair Growth Rate, the 'all' Mode and the Command Line
# ==============================================================================

def fit_pair_growth_rate(records: list[dict[str, Any]], max_kick: int = 8) -> dict[str, float]:
    """Log-linear slope of one trajectory pair's quantum and classical distances over kicks 0..max_kick.
    This is a finite-time growth rate of a single pair, not a Lyapunov exponent; use kr-lyapunov for that.
    """
    window = [r for r in records if 0 <= r["kick"] <= max_kick and r["physical_dist"] > 0 and r["classical_dist"] > 0]
    if len(window) < 2:
        return {
            "pair_growth_q": 0.0, "pair_growth_c": 0.0,
            "pair_ftle_q": 0.0, "pair_ftle_c": 0.0,
            "r2_quantum": 0.0, "r2_classical": 0.0,
        }

    t = np.array([r["kick"] for r in window], dtype=np.float64)
    log_dq = np.log([r["physical_dist"] for r in window])
    log_dc = np.log([r["classical_dist"] for r in window])

    slope_q, intercept_q = np.polyfit(t, log_dq, 1)
    slope_c, intercept_c = np.polyfit(t, log_dc, 1)

    ss_tot_q = float(np.sum((log_dq - np.mean(log_dq)) ** 2))
    ss_res_q = float(np.sum((log_dq - (slope_q * t + intercept_q)) ** 2))
    r2_q = 1.0 - (ss_res_q / ss_tot_q) if ss_tot_q > 1e-15 else 1.0

    ss_tot_c = float(np.sum((log_dc - np.mean(log_dc)) ** 2))
    ss_res_c = float(np.sum((log_dc - (slope_c * t + intercept_c)) ** 2))
    r2_c = 1.0 - (ss_res_c / ss_tot_c) if ss_tot_c > 1e-15 else 1.0

    t_start = float(window[0]["kick"])
    t_end = float(window[-1]["kick"])
    delta_t = t_end - t_start

    gamma_q_ftle = float((log_dq[-1] - log_dq[0]) / delta_t) if delta_t > 0 else 0.0
    gamma_c_ftle = float((log_dc[-1] - log_dc[0]) / delta_t) if delta_t > 0 else 0.0

    return {
        "pair_growth_q": float(slope_q),
        "pair_growth_c": float(slope_c),
        "pair_ftle_q": gamma_q_ftle,
        "pair_ftle_c": gamma_c_ftle,
        "r2_quantum": float(r2_q),
        "r2_classical": float(r2_c),
    }


def run_all_benchmarks(args: argparse.Namespace, backend: ArrayBackend) -> None:
    """Mode 'all': the kicked-rotor and Bose-Hubbard scaling runs, at the sizes given on the command line."""
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"device": backend.device, "experiments": {}}

    m_list = [args.m] if args.m is not None else [96, 192]
    for m_val in m_list:
        default_steps = 20 if m_val <= 96 else 10
        steps = args.steps if args.steps is not None else default_steps
        configs = [
            ("regular_K0.3", 0.3 if args.k is None else args.k, math.pi if args.x0 is None else args.x0, 0.5 if args.p0 is None else args.p0, min(10, steps)),
            ("chaotic_K1.5", 1.5 if args.k is None else args.k, 4.7 if args.x0 is None else args.x0, 3.0 if args.p0 is None else args.p0, min(6, steps)),
        ]
        for label, k_val, x0_val, p0_val, fit_kicks in configs:
            sub_args = argparse.Namespace(**vars(args))
            sub_args.mode = "kr-trajectory"
            sub_args.m = m_val
            sub_args.k = k_val
            sub_args.x0 = x0_val
            sub_args.p0 = p0_val
            sub_args.steps = steps
            sub_args.output_csv = out_dir / f"kr_traj_m{m_val}_{label}.csv"
            sub_args.output_json = out_dir / f"kr_traj_m{m_val}_{label}.json"
            run_kr_trajectory(sub_args, backend)

            with open(sub_args.output_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            growth = fit_pair_growth_rate(data["records"], max_kick=fit_kicks)
            summary["experiments"][f"kr_m{m_val}_{label}_single_pair"] = growth
            print(
                f"  [Single-pair growth rate m={m_val} {label} (kicks 0..{fit_kicks}); not a Lyapunov exponent] "
                f"quantum={growth['pair_growth_q']:+.4f} | classical={growth['pair_growth_c']:+.4f}\n"
            )

        lyap_args = argparse.Namespace(**vars(args))
        lyap_args.mode = "kr-lyapunov"
        lyap_args.m = m_val
        lyap_args.k = 1.5 if args.k is None else args.k
        lyap_args.steps = min(steps, 12)
        lyap_args.output_csv = out_dir / f"kr_lyapunov_m{m_val}_K{lyap_args.k}.csv"
        lyap_args.output_json = out_dir / f"kr_lyapunov_m{m_val}_K{lyap_args.k}.json"
        summary["experiments"][f"kr_m{m_val}_lyapunov_ensemble"] = run_kr_lyapunov(lyap_args, backend)

    # 3. 3-Site Bose-Hubbard Multi-L Trajectories (L=6,7,8,9,12)
    for reg in ("regular", "chaotic"):
        sub_args = argparse.Namespace(**vars(args))
        sub_args.mode = "bh-trajectory"
        sub_args.regime = reg
        sub_args.L_list = args.L_list if args.L_list else "6,7,8,9,12"
        sub_args.steps = args.steps if args.steps is not None else 160
        sub_args.output_csv = out_dir / f"bh_traj_{reg}.csv"
        sub_args.output_json = out_dir / f"bh_traj_{reg}.json"
        run_bh_trajectory(sub_args, backend)

    summary_path = out_dir / "benchmark_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("=" * 96)
    print(f"  All runs finished. Outputs in: {out_dir.resolve()}")
    print("=" * 96)


def main() -> None:
    import faulthandler
    import signal
    if hasattr(signal, "SIGUSR1"):          # run_hpc.py asks a run stopped at its time cap where it is
        faulthandler.register(signal.SIGUSR1)
    parser = argparse.ArgumentParser(
        description="Physical distance between quantum states (PRE 103, 042209): reproduction and extensions."
    )
    parser.add_argument(
        "--mode",
        choices=["kr-trajectory", "kr-lyapunov", "kr-poincare", "bh-trajectory", "bh-initial", "bh-poincare",
                 "spin-chain", "all"],
        default="kr-trajectory",
        help="Experiment mode to run ('all' runs the kicked-rotor and Bose-Hubbard scaling suite).",
    )
    parser.add_argument("--backend", choices=["auto", "numpy", "cupy"], default="auto")
    parser.add_argument("--device-id", type=int, default=None)
    parser.add_argument(
        "--solver",
        choices=["exact", "exact-dense", "sinkhorn"],
        default="exact",
        help="Wasserstein-1 solver: 'exact' (default: sparse column generation with a certified interval, memory "
             "linear in the number of cells), 'exact-dense' (POT dense network simplex on the cells above "
             "--support-tol, the reference) or 'sinkhorn' (matrix-free FFT, approximate). All three report a "
             "certified interval, rounding included; for 'exact-dense' and 'sinkhorn' it costs O(sources x sinks). "
             "kr-lyapunov and bh-poincare use 'exact'.",
    )
    parser.add_argument("--epsilon", type=float, default=None,
                        help="Sinkhorn regularization epsilon (default: 0.1 x the grid spacing).")
    parser.add_argument("--no-certify", action="store_true",
                        help="Skip the certified Sinkhorn interval (faster, but the value then has no error guarantee).")
    parser.add_argument("--paper-conventions", action="store_true",
                        help="Reproduce the published figures with the authors' code conventions instead of the paper's "
                             "text: Fig. 4 packet width 2pi/m, free-then-kick quantum step, centroid 'expectation'; "
                             "kr-poincare: the eigenbasis indicator of their kickedRotorStat.py (Fig. 5 itself: "
                             "paper_reproduction/fig5_check); Fig. 6 absolute-phase classical distance and n2 = 0.24747; "
                             "Fig. 7 authors' grids and shell bounds; Fig. 9 Hamming metric.")
    parser.add_argument("--steps", type=int, default=None, help="Number of time steps or kicks.")
    parser.add_argument("--support-tol", type=float, default=1e-14,
                        help="Tail pruning tolerance of --solver exact-dense only (default 1e-14; its effect is bounded "
                             "and included in the certified interval). The default exact solver uses every cell.")

    # Kicked Rotor options
    parser.add_argument("--m", type=int, default=None, help="Kicked rotor phase-space resolution m (N = m^2). Defaults to 96 for trajectory, [96, 192] for 'all'.")
    parser.add_argument("--k", type=float, default=None, help="Kicked rotor kicking strength K (default: 1.5).")
    parser.add_argument("--x0", type=float, default=None, help="Initial position coordinate x0 (default: 4.7).")
    parser.add_argument("--p0", type=float, default=None, help="Initial momentum coordinate p0 (default: 3.0).")
    parser.add_argument("--dx", type=float, default=None)
    parser.add_argument("--dp", type=float, default=None)
    parser.add_argument("--scan-stride", type=int, default=1, help="Grid stride for kr-poincare scan.")
    parser.add_argument("--finite-time-average", action="store_true",
                        help="kr-poincare / spin-chain: replace the exact infinite-time average by an average over "
                             "a finite time (an approximation, recorded in the metadata). Default: exact, if it fits "
                             "in memory.")

    # Ensemble Lyapunov options (kr-lyapunov)
    parser.add_argument("--pairs", type=int, default=32, help="Number of chaotic-sea packet pairs for kr-lyapunov.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for choosing kr-lyapunov starting points.")
    parser.add_argument("--lam-min", type=float, default=0.1, help="Keep starts whose long-time classical Lyapunov exponent exceeds this.")
    parser.add_argument("--lam-kicks", type=int, default=2000, help="Kicks used for each start's long-time classical Lyapunov exponent.")
    parser.add_argument("--fit-tmin", type=int, default=1, help="First kick of the Lyapunov fit window.")
    parser.add_argument("--fit-tmax", type=int, default=None, help="Last kick of the fit window (default: automatic pre-saturation rule).")
    parser.add_argument("--sat-frac", type=float, default=0.2, help="Automatic window ends before <D_Q> exceeds sat_frac x mean torus distance.")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples over pairs for standard errors.")

    # Bose-Hubbard options
    parser.add_argument("--L", type=int, default=12, help="Bose-Hubbard resolution L (N_b = L^2 - 1 bosons).")
    parser.add_argument("--L-list", type=str, default=None, help="Comma-separated L list for bh-trajectory / bh-initial (e.g. '6,7,8,9,12').")
    parser.add_argument("--regime", choices=["regular", "chaotic"], default="regular")
    parser.add_argument("--bh-grid", type=int, default=30, help="Poincare section grid resolution for bh-poincare (ignored with --paper-conventions).")
    parser.add_argument("--c-ratio", type=float, default=2.0, help="Interaction ratio c/c0 for Bose-Hubbard (default: 2.0).")
    parser.add_argument("--energy-target", type=float, default=0.8, help="Target energy E/c0 on Poincare section (default: 0.8).")
    parser.add_argument("--n2-init", type=float, default=None,
                        help="Poincare section coordinate n2 (default: 0.2475, or 0.24747 with --paper-conventions).")
    parser.add_argument("--perturbation", type=float, default=0.001, help="Initial coordinate shift dn1 (default: 0.001).")
    parser.add_argument("--theta2-zero", action="store_true",
                        help="bh-initial: put both states at theta2 = 0 (pure n1 displacement, off the energy shell).")
    parser.add_argument("--eigensolver", choices=["auto", "dense", "sliced"], default="auto",
                        help="bh-poincare eigenpairs: dense per symmetry sector (fastest while it fits in memory), "
                             "spectrum slicing (shift-invert, memory O(nnz + n k), parallel over --workers), or auto "
                             "(dense if it fits, else sliced). Both give the same result (tests/test_longtime.py).")
    parser.add_argument("--slice-size", type=int, default=1500,
                        help="Levels per spectrum-slicing interval (memory per worker grows with it).")
    parser.add_argument("--erg-smooth", type=int, default=140,
                        help="bh-poincare: moving-average span (eigen-levels) for the ergodic envelope (paper: 140 at L=10).")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="JSON-lines file of finished exact W1 solves (trajectory modes): a restarted run with the "
                             "same arguments and code reuses them.")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel CPU worker processes (kr-lyapunov, kr-poincare, bh-poincare). Default: from the CPU count.",
    )
    parser.add_argument("--shard", type=str, default=None,
                        help="i/n: compute part i (0 <= i < n) of a run split over n jobs, e.g. on n nodes, and save it "
                             "in --shard-dir: kr-poincare splits its scan points, bh-poincare --eigensolver sliced its "
                             "slicing intervals. Then run the same command with --shard-dir and without --shard to "
                             "assemble the result (checked: same code, same settings, every part present).")
    parser.add_argument("--shard-dir", type=Path, default=None,
                        help="Directory for the parts of a split run (see --shard), reachable from every job.")

    # Spin-Chain options
    parser.add_argument("--n-spins", type=int, default=15, help="Number of spins N in XXZ chain.")
    parser.add_argument("--n-up", type=int, default=5, help="Number of up-spins k in XXZ chain.")
    parser.add_argument("--defect-eps", type=str, default="0.01,0.5", help="Comma-separated defect amplitudes for XXZ chain (default: '0.01,0.5').")

    # Export options
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional path to export CSV table.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to export JSON summary.")

    args = parser.parse_args()
    if args.shard or args.shard_dir:
        if args.mode not in _PART_ARGS:
            parser.error(f"--shard / --shard-dir: only {sorted(_PART_ARGS)} can be split over several jobs")
        if args.shard and not args.shard_dir:
            parser.error("--shard needs --shard-dir (where the parts are saved)")
        _parse_shard(args.shard)
    backend = ArrayBackend(args.backend, device_id=args.device_id)

    if args.mode == "kr-trajectory":
        run_kr_trajectory(args, backend)
    elif args.mode == "kr-lyapunov":
        run_kr_lyapunov(args, backend)
    elif args.mode == "kr-poincare":
        run_kr_poincare(args, backend)
    elif args.mode == "bh-trajectory":
        run_bh_trajectory(args, backend)
    elif args.mode == "bh-initial":
        run_bh_initial(args, backend)
    elif args.mode == "bh-poincare":
        run_bh_poincare(args, backend)
    elif args.mode == "spin-chain":
        run_spin_chain(args, backend)
    elif args.mode == "all":
        run_all_benchmarks(args, backend)


if __name__ == "__main__":
    main()
