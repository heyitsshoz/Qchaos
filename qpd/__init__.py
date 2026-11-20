"""qpd: exact engines behind quantum_physical_distance.py (each module docstring states why its result is exact).

    netsimplex    exact min-cost flow: network simplex, strongly feasible trees, warm starts
    transport     certified W1: grids (column generation + pruned dual check), graphs (min-cost flow on edges)
    propagation   Chebyshev time evolution with a rigorous truncation bound
    spectral      symmetry-reduced eigendecompositions, degeneracy rule, Davis-Kahan eigenvector bounds
    longtime      infinite-time averages streamed from sector eigenpairs, interval by interval
    slicing       eigenpairs inside energy intervals (shift-invert Lanczos), completeness certified by counting
    resources     cores and memory of the job; memory checks before large steps

Verification: python -m pytest -q tests/  (tests/test_gpu.py compares the GPU paths on a GPU node).
"""
