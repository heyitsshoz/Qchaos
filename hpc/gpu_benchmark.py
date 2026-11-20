#!/usr/bin/env python3
"""GPU against CPU for the FP64 work of this code (needs CuPy and a GPU):

    python hpc/gpu_benchmark.py [n ...]          (default n = 4000 8000 16000 24000)

1. FP64 matrix multiply rate (8192 x 8192) on the CPU, with the threads it is given, and on the GPU: the ceiling
   of a dense eigensolver's speed on each.
2. Dense symmetric eigendecompositions of random matrices of each size by the routes the code uses
   (qpd.spectral._eigh on the CPU; cuSOLVER through CuPy, as --backend cupy, on the GPU, timed with the transfers
   in and out), the largest eigenvalue difference, and the GPU result's residual and orthogonality, checked in
   FP64 on the GPU. Sizes that do not fit in the GPU's memory are skipped.
Writes gpu_benchmark.json in the current directory.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qpd.spectral import _eigh, eigh_driver  # noqa: E402


def best_of(f, repeat: int = 3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best


def main() -> int:
    try:
        import cupy as cp
        cp.ones(4).sum()                         # the first kernel: CuPy looks for CUDA's headers here
    except Exception as err:
        print(f"no usable GPU: {err!r}")
        return 1
    sync = cp.cuda.Device().synchronize
    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
    out = {"gpu": name, "gpu_memory_gib": cp.cuda.Device().mem_info[1] / 2 ** 30}
    rng = np.random.default_rng(0)

    n = 8192
    A, B = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    t_cpu = best_of(lambda: A @ B)
    Ag, Bg = cp.asarray(A), cp.asarray(B)
    t_gpu = best_of(lambda: (Ag @ Bg, sync()))
    out["fp64_matmul_tflops"] = {"cpu": 2 * n ** 3 / t_cpu / 1e12, "gpu": 2 * n ** 3 / t_gpu / 1e12}
    print(f"{name}: FP64 matrix multiply {out['fp64_matmul_tflops']['gpu']:.2f} TFLOPS on the GPU, "
          f"{out['fp64_matmul_tflops']['cpu']:.2f} TFLOPS on the CPU")
    del A, B, Ag, Bg
    cp.get_default_memory_pool().free_all_blocks()

    out["eigh"] = []
    for n in [int(x) for x in sys.argv[1:]] or [4000, 8000, 16000, 24000]:
        free = cp.cuda.Device().mem_info[0]
        if 4 * 8 * n * n > free:                 # matrix, its copy, the workspace and the residual's products
            print(f"n = {n}: skipped, needs about {32 * n * n / 2 ** 30:.0f} GiB of GPU memory, "
                  f"{free / 2 ** 30:.0f} GiB free")
            continue
        M = rng.standard_normal((n, n))
        M = M + M.T
        t = time.perf_counter()
        w_cpu, _ = _eigh(M.copy(), overwrite=True)
        t_cpu = time.perf_counter() - t
        t = time.perf_counter()
        Mg = cp.asarray(M)
        wg, Vg = cp.linalg.eigh(Mg)
        w_gpu, _ = cp.asnumpy(wg), cp.asnumpy(Vg)
        t_gpu = time.perf_counter() - t
        scale = float(np.abs(w_cpu).max())
        res = float(cp.linalg.norm(Mg @ Vg - Vg * wg[None, :], axis=0).max()) / scale
        G = Vg.T @ Vg
        G[cp.arange(n), cp.arange(n)] -= 1.0
        orth = float(cp.abs(G).max())
        row = {"n": n, "cpu_route": eigh_driver(n), "cpu_seconds": t_cpu, "gpu_seconds": t_gpu,
               "max_eigenvalue_difference": float(np.abs(w_cpu - w_gpu).max()) / scale,
               "gpu_residual": res, "gpu_orthogonality": orth}
        out["eigh"].append(row)
        print(f"n = {n}: CPU ({row['cpu_route']}) {t_cpu:.1f} s, GPU {t_gpu:.1f} s (GPU {t_cpu / t_gpu:.2f}x as "
              f"fast); eigenvalues agree to {row['max_eigenvalue_difference']:.1e}; GPU residual {res:.1e}, "
              f"orthogonality {orth:.1e}")
        del M, Mg, wg, Vg, G
        cp.get_default_memory_pool().free_all_blocks()
    Path("gpu_benchmark.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
