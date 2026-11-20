#!/usr/bin/env python3
"""Compare a new run of the paper figures with the archived cluster run (round 3, job main):

    python run_hpc.py --stages paper --out-dir runs/paper --workers 8
    python results/compare_paper_runs.py runs/paper/paper_results

For every JSON file of the new run that the archive also holds, prints the largest relative difference over all
computed values of its records (distances, chaos measures, level statistics). Timings, iteration counts, solver
diagnostics, error bounds and the certified interval ends are skipped: they describe the run, not the result.
`inner_product` (the overlap of two states that start orthogonal, zero in exact arithmetic) is reported separately
as an absolute value, since it is rounding noise of order 1e-15 and a relative difference of it means nothing.
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parent / "archive" / "round3_results.tar.gz"
BUNDLE = "QuantumChaos_main/results_bundle_20261104_125135.tar.gz"
SKIP = ("seconds", "iterations", "active_", "moving_mass", "effective_eps", "certified_gap", "truncation_bound",
        "converged", "dynamics_error_bound", "eigvec_", "_lower", "_upper")


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    new_dir = Path(sys.argv[1])
    with tarfile.open(ARCHIVE) as outer:
        inner = tarfile.open(fileobj=io.BytesIO(outer.extractfile(BUNDLE).read()))
        archived = {Path(m.name).name: m for m in inner.getmembers()
                    if m.name.startswith("paper_reproduction/results/") and m.name.endswith(".json")}
        worst_all, compared = 0.0, 0
        for f in sorted(new_dir.glob("*.json")):
            if f.name not in archived:
                print(f"{f.name:42s} not in the archive (skipped)")
                continue
            old = json.load(inner.extractfile(archived[f.name]))["records"]
            new = json.loads(f.read_text())["records"]
            if len(old) != len(new):
                print(f"{f.name:42s} DIFFERENT NUMBER OF RECORDS ({len(old)} vs {len(new)})")
                worst_all = float("inf")
                continue
            worst, key, n, overlap = 0.0, None, 0, 0.0
            for a, b in zip(old, new):
                for k, v in a.items():
                    if k == "inner_product":
                        overlap = max(overlap, abs(v - b[k]))
                        continue
                    if any(s in k for s in SKIP) or isinstance(v, bool) or not isinstance(v, (int, float)) or k not in b:
                        continue
                    d = abs(v - b[k]) / abs(v) if v else abs(b[k])
                    n += 1
                    if d > worst:
                        worst, key = d, k
            compared += 1
            worst_all = max(worst_all, worst)
            extra = f"; inner_product differs by {overlap:.1e} (absolute)" if overlap else ""
            print(f"{f.name:42s} {n:6d} values, largest relative difference {worst:.1e} ({key}){extra}")
    print(f"{compared} files compared; largest relative difference {worst_all:.1e}")
    return 0 if compared else 1


if __name__ == "__main__":
    sys.exit(main())
