#!/usr/bin/env python3
"""run_hpc.py: one command that regenerates every result, figure and check in this repository.

    python run_hpc.py --quick --workers 2      # first: environment check at tiny sizes (a few minutes; not results)
    python run_hpc.py --workers 64             # then: everything (default stages)
    python run_hpc.py --workers 64 --resume    # after an interruption: skips finished runs, reuses checkpoints
    python run_hpc.py --stages extended,plots,summary,bundle --workers 64    # the larger sizes (opt-in)
    python run_hpc.py --stages ceiling,bundle --ladders bh-poincare,spin-chain   # largest size per mode (opt-in)
    python run_hpc.py --backend cupy ...       # on a GPU node: dense eigendecompositions and FFTs on the GPU

Stages (default: all except extended and ceiling, in this order)
    tests     the verification suite (tests/); any failure stops the run before results are produced
    paper     every figure of PRE 103, 042209, following the text and with the authors' conventions
    kr        kicked-rotor single pairs at m = 96 and 192, plus an exact-vs-certified-Sinkhorn check at m = 96
    lyapunov  ensemble quantum Lyapunov estimate (exact W1, error bars) for m = 48, 64, 96, 128, 192
    bh        Bose-Hubbard trajectories for L = 6, 7, 8, 9, 12 (exact propagation, exact W1)
    bhinit    exact t = 0 Bose-Hubbard distance for L = 6 ... 30
    extended  larger sizes made possible by the sparse engines (opt-in; hours on a 64-core node)
    ceiling   for each mode a ladder of growing sizes (LADDERS below), each step capped at --ceiling-hours and
              its peak memory (whole process tree) recorded; a ladder stops at its first failure. Writes
              logs/ceiling.jsonl and logs/ceiling_summary.txt (largest size that ran, time, memory)
    plots     all figures
    summary   checks against the published figures and the key numbers -> logs/summary.txt and .json
    bundle    results_bundle_<time>.tar.gz with results, figures, ceiling outputs and logs

Each command's output goes to logs/<name>.log; logs/manifest.json records the command, timing and exit
status. A failing command is logged and the remaining stages still run.

Several nodes (hpc/README.md has complete PBS and SLURM examples)
    --out-dir DIR   every output of this job goes under DIR instead of the repository, so several jobs can run at
                    once from one checkout, e.g. one per node, each with a different --stages or --ladders. Then
                    python hpc/merge_runs.py DIR1 DIR2 ... --into ALL gathers them, and
                    python run_hpc.py --stages plots,summary,bundle --out-dir ALL draws and scores everything.
    --shard i/n --shard-dir SHARED
                    one ceiling step split over n jobs: kr-poincare splits its scan points (each part repeats the
                    eigendecomposition and solves 1/n of the W1 problems, which dominate at large m),
                    bh-poincare-sliced its slicing intervals (the eigenpairs, which dominate there). Run parts
                    0 .. n-1 (any nodes, at once), then the same command with --shard-dir and without --shard: it
                    checks the parts (same code, same settings, all present) and writes the step's result.
    A single dense eigendecomposition (kr-poincare, bh-poincare dense, spin-chain) needs one node's memory: it is
    not distributed (that would need ScaLAPACK or ELPA, which this code does not use).

Resources. Cores: QPD_CORES, else the scheduler's allocation (PBS NCPUS, SLURM SLURM_CPUS_PER_TASK), else the
affinity mask. Memory: steps check their own estimate first and stop with a message if it does not fit (sizes
are limited only by memory); set QPD_MEM_GB to the memory the job requested, since PBS exports none and MemAvailable on a
shared node counts other jobs' free memory. Worker pools divide the cores (numba and BLAS threads per worker,
via threadpoolctl). Trajectory runs write logs/checkpoints/<name>.jsonl, so --resume after a wall-time limit
loses only the solves in progress.

PBS (Torque / PBS Pro) job, CPU node; hpc/pbs_job.sh is a filled-in version:
    #!/bin/bash
    #PBS -N qchaos -l select=1:ncpus=16:mem=220gb -l walltime=48:00:00 -j oe
    cd $PBS_O_WORKDIR
    export QPD_CORES=16 QPD_MEM_GB=220
    python -m pytest -q tests/ && python run_hpc.py --workers 16 --resume

SLURM job, CPU node:
    #!/bin/bash
    #SBATCH --job-name=qchaos --cpus-per-task=64 --mem=240G --time=48:00:00
    export QPD_MEM_GB=240
    python -m pytest -q tests/ && python run_hpc.py --workers $SLURM_CPUS_PER_TASK --resume

Install: pip install -r requirements.txt (plus cupy-cuda12x for a GPU; check it with
python -m pytest -q tests/test_gpu.py on a GPU node).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
ALL_STAGES = ["tests", "paper", "kr", "lyapunov", "bh", "bhinit", "extended", "ceiling", "plots", "summary", "bundle"]
DEFAULT_STAGES = [s for s in ALL_STAGES if s not in ("extended", "ceiling")]

# ceiling stage: for each mode, sizes in increasing order; a ladder stops at its first failure (memory check,
# time cap or error), so its last "ok" step is the largest size this node handles within the cap.
LADDERS = {
    "kr-trajectory": [(f"m{m}", ["--mode", "kr-trajectory", "--m", str(m), "--k", "1.5", "--steps", "10"])
                      for m in (128, 256, 384, 512, 768, 1024, 1536)],
    "kr-lyapunov": [(f"m{m}", ["--mode", "kr-lyapunov", "--m", str(m), "--k", "1.5", "--pairs", "8", "--steps", "10",
                               "--bootstrap", "200", "--lam-kicks", "1000"]) for m in (128, 192, 256, 384, 512)],
    "kr-poincare": [(f"m{m}", ["--mode", "kr-poincare", "--m", str(m), "--k", "0.9", "--scan-stride", str(-(-m // 32))])
                    for m in (48, 64, 96, 128, 192, 256, 320, 384)],
    "bh-trajectory": [(f"L{L}", ["--mode", "bh-trajectory", "--regime", "chaotic", "--L", str(L), "--steps", "20"])
                      for L in (12, 16, 20, 24, 30, 36, 44)],
    "bh-initial": [(f"L{L}", ["--mode", "bh-initial", "--regime", "regular", "--L", str(L)])
                   for L in (16, 20, 24, 30, 40, 50, 60)],
    "bh-poincare": [(f"L{L}", ["--mode", "bh-poincare", "--L", str(L), "--bh-grid", "20", "--eigensolver", "auto"])
                    for L in (12, 14, 16, 18, 20, 22, 24, 26, 28)],
    "bh-poincare-sliced": [(f"L{L}", ["--mode", "bh-poincare", "--L", str(L), "--bh-grid", "20",
                                      "--eigensolver", "sliced"]) for L in (16, 20, 24, 26, 28, 30, 34, 40, 48)],
    "spin-chain": [(f"N{n}k{k}", ["--mode", "spin-chain", "--n-spins", str(n), "--n-up", str(k)])
                   for n, k in ((16, 6), (18, 6), (19, 7), (20, 7), (22, 6), (23, 6))],
}
# ladders whose steps can be split over several jobs (--shard): the scan points of kr-poincare, the slicing
# intervals of bh-poincare-sliced (quantum_physical_distance.py, "One run split over several jobs")
SPLITTABLE = ("kr-poincare", "bh-poincare-sliced")
# --quick: the same ladders at tiny sizes (checks the machinery, not the node)
LADDERS_QUICK = {
    "kr-trajectory": [("m16", ["--mode", "kr-trajectory", "--m", "16", "--k", "1.5", "--steps", "3"])],
    "kr-poincare": [(f"m{m}", ["--mode", "kr-poincare", "--m", str(m), "--k", "0.9"]) for m in (8, 12)],
    "bh-poincare": [(f"L{L}", ["--mode", "bh-poincare", "--L", str(L), "--bh-grid", "5", "--erg-smooth", "14"])
                    for L in (4, 5)],
    "bh-poincare-sliced": [(f"L{L}", ["--mode", "bh-poincare", "--L", str(L), "--bh-grid", "5", "--erg-smooth", "14",
                                      "--eigensolver", "sliced", "--slice-size", "300"]) for L in (7, 8)],
    "spin-chain": [(f"N{n}k{k}", ["--mode", "spin-chain", "--n-spins", str(n), "--n-up", str(k)])
                   for n, k in ((8, 3), (10, 3))],
}


def _load_reproduce_module() -> Any:
    spec = importlib.util.spec_from_file_location("reproduce_paper", REPO_ROOT / "paper_reproduction" / "reproduce_paper.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def environment_report() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count()}
    try:
        info["cpus_available"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    for mod in ("numpy", "scipy", "matplotlib", "ot", "numba", "pytest", "cupy"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            info[mod] = "MISSING"
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith(("MemTotal", "MemAvailable")):
                key, value = line.split(":")
                info[key] = value.strip()
    return info


class Runner:
    """Runs commands with per-command logs, a manifest, optional resume, and no stop on failure."""

    def __init__(self, logs: Path, resume: bool, threads: int):
        self.logs = logs
        self.resume = resume
        self.manifest: list[dict[str, Any]] = []
        self.env = dict(os.environ)
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            self.env[var] = str(threads)
        # Unbuffered output, so that a run stopped by the time cap or a signal keeps its progress lines in its log,
        # and Python's fault handler, so that a crash in native code leaves the Python traceback of where it was
        # (without them a segmentation fault can leave a log with nothing but the command line).
        self.env.update(PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1")

    def run(self, name: str, cmd: list[str], outputs: list[Path] | None = None, threads: int | None = None) -> bool:
        entry: dict[str, Any] = {"name": name, "command": cmd, "outputs": [str(o) for o in outputs or []]}
        if self.resume and outputs and all(o.exists() for o in outputs):
            entry["status"] = "skipped (outputs exist)"
            self._record(entry)
            print(f"  [skip] {name}")
            return True
        print(f"  [run ] {name} ...", flush=True)
        start = time.time()
        with open(self.logs / f"{name}.log", "w", encoding="utf-8") as log:
            log.write("$ " + " ".join(cmd) + "\n\n")
            log.flush()
            env = dict(self.env)
            if threads:                           # dense linear algebra in one process: give BLAS all cores
                for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                    env[var] = str(threads)
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO_ROOT)
        entry.update(status="ok" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})",
                     seconds=round(time.time() - start, 1))
        self._record(entry)
        print(f"         {entry['status']} in {entry['seconds']} s")
        return proc.returncode == 0

    def _record(self, entry: dict[str, Any]) -> None:
        self.manifest.append(entry)
        with open(self.logs / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=1)


def _tree_pss(root: int) -> int:
    """Proportional set size (bytes) of a process and all its descendants, from /proc (shared pages counted once,
    so forked workers that share arrays are not double counted). 0 where /proc is unavailable."""
    children: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
                children.setdefault(ppid, []).append(int(d.name))
            except (OSError, ValueError, IndexError):
                pass
    total, stack = 0, [root]
    while stack:
        pid = stack.pop()
        stack += children.get(pid, [])
        try:
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    total += int(line.split()[1]) * 1024
                    break
        except OSError:
            pass
    return total


def run_measured(cmd: list[str], log_path: Path, timeout_s: float, env: dict[str, str]) -> dict[str, Any]:
    """Runs cmd with a wall-time cap, sampling the peak memory of its whole process tree every 2 s."""
    import signal
    import threading
    start = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO_ROOT,
                                start_new_session=True)
        peak = [0]
        stop = threading.Event()

        def sample() -> None:
            while not stop.is_set():
                peak[0] = max(peak[0], _tree_pss(proc.pid))
                stop.wait(2.0)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        try:
            rc = proc.wait(timeout=timeout_s)
            status = "ok" if rc == 0 else f"FAILED (exit {rc})"
        except subprocess.TimeoutExpired:
            try:                            # the run prints where it is on SIGUSR1 (faulthandler) and goes on
                os.kill(proc.pid, signal.SIGUSR1)
                proc.wait(timeout=10)
            except (subprocess.TimeoutExpired, OSError):
                pass
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:      # the whole group is already gone
                proc.wait()
            status = "TIMEOUT"
        stop.set()
        thread.join()
    if status.startswith("FAILED") and "MemoryError" in log_path.read_text(encoding="utf-8", errors="ignore")[-4000:]:
        status = "FAILED (memory check: does not fit)"
    return {"status": status, "seconds": round(time.time() - start, 1), "peak_gb": round(peak[0] / 2 ** 30, 2)}


def _ceiling_metrics(path: Path) -> dict[str, Any]:
    """A few numbers from a ladder step's output: what solved it and how well it is certified."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    meta, recs = data.get("metadata", {}), data.get("records", [])
    out: dict[str, Any] = {}
    for key in ("eigensolver", "dim", "shell_cells", "max_eigen_residual", "eigen_seconds", "eigvec_w1_error_bound",
                "tau", "merged_groups", "merged_within_block_groups", "cross_sector_splittings", "cross_parity_splittings"):
        if key in meta:
            out[key] = meta[key]
    if "eigen" in meta:
        out["eigen"] = meta["eigen"]
    gaps = [r["physical_dist_upper"] - r["physical_dist_lower"] for r in recs
            if isinstance(r, dict) and r.get("physical_dist_upper") is not None and r.get("physical_dist_lower") is not None]
    if gaps:
        out["max_certified_gap"] = max(gaps)
    bounds = [r["eigvec_w1_error_bound"] for r in recs if isinstance(r, dict) and r.get("eigvec_w1_error_bound")]
    if bounds:
        out["max_eigvec_w1_error_bound"] = max(bounds)
    out["records"] = len(recs)
    return out


def _out(stem: Path, ext: str) -> Path:
    """stem + ext; stems contain dots (K1.5), so Path.with_suffix would cut them."""
    return stem.parent / f"{stem.name}{ext}"


def _load(stem: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = _out(stem, ".json")
    if not path.exists():
        return {}, []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("metadata", {}), data.get("records", [])


def _rms(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a[:n], b[:n])) / n) if n else float("nan")


def summarize(dirs: dict[str, Path], quick: bool) -> dict[str, Any]:
    """Scores the reproduction against the published figures and collects the key numbers."""
    ref_path = REPO_ROOT / "paper_reproduction" / "paper_figure_data.json"
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}
    pr, res = dirs["paper_results"], dirs["results"]
    S: dict[str, Any] = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "quick_mode": quick}
    if quick:
        S["note"] = "quick mode uses tiny sizes: comparisons with the paper are NOT meaningful"

    fig4: dict[str, Any] = {}
    for panel, stem in (("a", "kr_traj_m30_K0.3"), ("b", "kr_traj_m30_K0.9"), ("c", "kr_traj_m30_K1.5"), ("d", "kr_traj_m30_K1.5_T50")):
        for label, suffix in (("authors_conventions", "_paperconv"), ("paper_text", "")):
            _, recs = _load(pr / (stem + suffix))
            if recs and panel in ref.get("fig4", {}):
                fig4[f"{panel}_{label}"] = {q: _rms([r[c] for r in recs], ref["fig4"][panel][q]) for q, c in
                                           (("classical", "classical_dist"), ("physical", "physical_dist"),
                                            ("expectation", "expectation_dist"))}
    S["fig4_rms_vs_published"] = fig4

    fig9: dict[str, Any] = {}
    for label, suffix in (("authors_conventions_hamming", "_paperconv"), ("paper_text_L1", "")):
        _, recs = _load(pr / ("xxz_spin_chain_N15_k5" + suffix))
        for eps in ("0.01", "0.5"):
            rows = sorted((r for r in recs if r.get("experiment") == "fig9_chaos_measure" and str(r["defect_epsilon"]) == eps),
                          key=lambda r: r["position"])
            if rows and f"eps{eps}" in ref.get("fig9", {}):
                fig9[f"{label}_eps{eps}"] = _rms([r["chaos_measure_w1"] for r in rows], ref["fig9"][f"eps{eps}"])
        S.setdefault("fig8_mean_r", {}).update({f"{label}_eps{r['defect_epsilon']}": r["mean_r"] for r in recs
                                                if r.get("experiment") == "level_spacing_summary"})
    S["fig9_rms_vs_published"] = fig9

    fig6: dict[str, Any] = {}
    for label, suffix in (("authors_conventions", "_paperconv"), ("paper_text", "")):
        for regime in ("regular", "chaotic"):
            _, recs = _load(pr / f"bh_traj_{regime}{suffix}")
            r6 = ref.get("fig6_L9", {}).get(regime)
            if recs and r6 and "physical_dist_L9" in recs[0]:
                by_t = {round(r["c0_t"], 2): r["physical_dist_L9"] * 1e3 for r in recs}
                pairs = [(by_t[t], v) for t, v in zip(r6["t"], r6["physical_L9_x1e-3"]) if t in by_t]
                fig6[f"{regime}_{label}_L9_rms_x1e-3"] = _rms([p[0] for p in pairs], [p[1] for p in pairs])
    S["fig6_rms_vs_published"] = fig6

    r7, r5 = ref.get("fig7", {}), ref.get("fig5", {})            # published values (paper_figure_data.json)
    for label, suffix in (("authors_conventions", "_paperconv"), ("paper_text", "")):
        md, recs = _load(pr / ("bh_poincare_L10" + suffix))
        if md:
            vals = [r["chaos_measure"] for r in recs if r.get("allowed")]
            paper_cf = (f" (paper: {100 * r7['captured_fraction_mean']:.0f}% +/- {100 * r7['captured_fraction_std']:.0f}%)"
                        if "captured_fraction_mean" in r7 else "")
            S.setdefault("fig7", {})[label] = {
                "captured_fraction": f"{100 * md['captured_fraction_mean']:.1f}% +/- {100 * md['captured_fraction_std']:.1f}%"
                                     + paper_cf,
                "chaos_measure_range": [min(vals), max(vals)] if vals else None, "paper_colorbar": r7.get("colorbar"),
                "shell_cells": md.get("shell_cells"), "shell_bounds": md.get("shell_bounds")}
    for K, paper_range in (("0.9", r5.get("K0.9_range")), ("1.5", r5.get("K1.5_range"))):
        for label, suffix in (("authors_conventions", "_paperconv"), ("paper_text", "")):
            _, recs = _load(pr / f"kr_poincare_m30_K{K}{suffix}")
            if recs:
                vals = [r["chaos_measure"] for r in recs]
                entry = {"range": [min(vals), max(vals)], "published_range": paper_range}
                if "eff_dim" in recs[0]:
                    entry["eff_dim_range"] = [min(r["eff_dim"] for r in recs), max(r["eff_dim"] for r in recs)]
                S.setdefault("fig5", {})[f"K{K}_{label}"] = entry

    lyap = {}
    for path in sorted(res.glob("kr_lyapunov_m*_K*.json"), key=lambda p: int(p.name.split("_m")[1].split("_")[0])):
        md, _ = _load(path.parent / path.name[:-len(".json")])
        fit = md.get("fit", {})
        lyap[f"m{md.get('m')}"] = {
            "window": [fit.get("t_min"), fit.get("t_max")],
            "gamma_Q": fit.get("quantum"), "gamma_C_same_pairs": fit.get("classical_same_separation"),
            "lambda_C_tangent_same_window": fit.get("classical_tangent"),
            "gamma_Q_minus_gamma_C": fit.get("quantum_minus_classical"),
            "classical_long_time_lambda": fit.get("classical_long_time"), "pairs": fit.get("pairs"),
            "all_exact_w1_converged": fit.get("all_exact_w1_converged")}
    S["lyapunov"] = lyap

    for name in ("bh_initial_regular", "bh_initial_regular_theta2zero"):
        _, recs = _load(res / name)
        if recs:
            S.setdefault("bh_initial_ratio_to_classical", {})[name] = {f"L{int(r['L'])}": round(r["ratio_to_classical"], 4) for r in recs}

    _, ex = _load(res / "kr_traj_m96_chaotic_K1.5")
    _, sk = _load(res / "kr_traj_m96_chaotic_K1.5_sinkhorn")
    if ex and sk and "physical_dist_lower" in sk[0]:
        exact = {r["kick"]: r for r in ex}
        rows = [r for r in sk if r["kick"] in exact]
        S["sinkhorn_check_m96"] = {
            "max_midpoint_error_percent": max(100 * abs(r["physical_dist"] - exact[r["kick"]]["physical_dist"])
                                              / exact[r["kick"]]["physical_dist"] for r in rows),
            # both intervals are certified for the same W1, so they must overlap at every kick
            "certified_intervals_overlap_every_kick": all(
                r["physical_dist_lower"] <= exact[r["kick"]]["physical_dist_upper"]
                and exact[r["kick"]]["physical_dist_lower"] <= r["physical_dist_upper"] for r in rows)}

    not_converged = []
    for folder in (pr, res):
        for path in sorted(folder.glob("*.json")):
            _, recs = _load(path.parent / path.name[:-len(".json")])
            bad = sum(1 for r in recs for k, v in r.items() if k.startswith("converged") and v is False)
            if bad:
                not_converged.append(f"{path.name}: {bad} values not proven optimal")
    S["solver_convergence_warnings"] = not_converged or "none"
    return S


def write_summary(S: dict[str, Any], logs: Path) -> None:
    with open(logs / "summary.json", "w", encoding="utf-8") as f:
        json.dump(S, f, indent=1)
    lines = [f"Summary generated {S['generated_utc']}" + ("  [QUICK MODE: tiny sizes, not results]" if S["quick_mode"] else "")]
    lines.append("\nFig. 4 RMS vs published (authors' conventions should be ~0.001):")
    lines += [f"  {k}: " + ", ".join(f"{q} {v:.4f}" for q, v in d.items()) for k, d in S["fig4_rms_vs_published"].items()]
    lines.append("\nFig. 6 L=9 RMS vs published (x1e-3, digitized reference ~0.03):")
    lines += [f"  {k}: {v:.4f}" for k, v in S["fig6_rms_vs_published"].items()]
    lines.append("\nFig. 9 RMS vs published (Hamming should be ~0.001):")
    lines += [f"  {k}: {v:.4f}" for k, v in S["fig9_rms_vs_published"].items()]
    for key in ("fig5", "fig7", "fig8_mean_r", "lyapunov", "bh_initial_ratio_to_classical", "sinkhorn_check_m96",
                "solver_convergence_warnings"):
        if key in S:
            lines.append(f"\n{key}:\n" + json.dumps(S[key], indent=1))
    (logs / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate every result, figure and check (see module docstring).")
    parser.add_argument("--stages", default=",".join(DEFAULT_STAGES), help=f"Comma-separated subset of {ALL_STAGES}.")
    parser.add_argument("--backend", choices=["numpy", "cupy"], default="numpy",
                        help="cupy: dense eigendecompositions and FFTs on the GPU (verify first: pytest tests/test_gpu.py).")
    parser.add_argument("--workers", type=int, default=None, help="Worker processes (default: available CPUs).")
    parser.add_argument("--heavy-workers", type=int, default=8, help="Max workers for the memory-heavy m >= 128 Lyapunov runs.")
    parser.add_argument("--threads", type=int, default=1, help="BLAS threads per process (keep 1 when using many workers).")
    parser.add_argument("--quick", action="store_true", help="Tiny sizes into quick_check/ to test the environment.")
    parser.add_argument("--resume", action="store_true", help="Skip runs whose output files already exist.")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for the runs.")
    parser.add_argument("--ladders", default=None, help=f"ceiling stage: comma-separated subset of {sorted(LADDERS)}; "
                        "ladder@step starts that ladder at the named step (e.g. kr-poincare@m384), "
                        "ladder@first:last runs only the steps from first to last (e.g. bh-poincare@L26:L26).")
    parser.add_argument("--ceiling-hours", type=float, default=4.0, help="ceiling stage: wall-time cap per step (hours).")
    parser.add_argument("--out-dir", default=None,
                        help="Write every output (results, figures, paper results and plots, logs, checkpoints, ceiling "
                             "outputs, the bundle) under this directory instead of the repository, so that several "
                             "jobs can run at once from one checkout (e.g. one per node).")
    parser.add_argument("--shard", default=None,
                        help=f"ceiling stage: i/n runs part i of n of every chosen step of the ladders {SPLITTABLE} "
                             "(module docstring); needs --shard-dir.")
    parser.add_argument("--shard-dir", default=None,
                        help="ceiling stage: directory reachable by all jobs for the parts of split steps (one "
                             "subdirectory per step). Without --shard: assemble each step from its parts.")
    args = parser.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(ALL_STAGES)
    if unknown:
        parser.error(f"unknown stages {sorted(unknown)}; choose from {ALL_STAGES}")
    if args.shard or args.shard_dir:
        if "ceiling" not in stages:
            parser.error("--shard / --shard-dir split ceiling steps: add the ceiling stage")
        if args.shard and not args.shard_dir:
            parser.error("--shard needs --shard-dir")
        if not args.ladders or any(x.strip().partition("@")[0] not in SPLITTABLE for x in args.ladders.split(",")):
            parser.error(f"--shard / --shard-dir: choose --ladders among {sorted(SPLITTABLE)} (others cannot be split)")
    sys.path.insert(0, str(REPO_ROOT))
    from qpd.resources import available_bytes, available_cores
    cpus = available_cores()                                      # PBS / SLURM allocation first (qpd.resources)
    workers = max(1, args.workers or cpus)
    q = args.quick

    base = Path(args.out_dir).resolve() if args.out_dir else (REPO_ROOT / "quick_check" if q else REPO_ROOT)
    separate = q or args.out_dir is not None
    dirs = {
        "results": base / "results",
        "figures": base / "figures",
        "paper_results": (base / "paper_results") if separate else REPO_ROOT / "paper_reproduction" / "results",
        "paper_plots": (base / "paper_plots") if separate else REPO_ROOT / "paper_reproduction" / "plots",
        "logs": base / "logs",
        "ceiling": base / "ceiling",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    env = environment_report()
    (dirs["logs"] / "environment.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    print("Environment:", json.dumps(env))
    for mod, why in (("numba", "the exact W1 engines"), ("ot", "the dense reference solver"), ("pytest", "the tests stage")):
        if env.get(mod) == "MISSING":
            sys.exit(f"{mod} is required for {why}: pip install numba POT pytest")

    runner = Runner(dirs["logs"], args.resume, args.threads)
    run_py = str(REPO_ROOT / "quantum_physical_distance.py")
    py = args.python
    res = dirs["results"]

    checkpoints = dirs["logs"] / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    def main_run(name: str, extra: list[str], dense: bool = False) -> None:
        stem = res / name
        cmd = [py, run_py, *extra, "--backend", args.backend, "--output-csv", str(_out(stem, ".csv")),
               "--output-json", str(_out(stem, ".json"))]
        if "trajectory" in " ".join(extra):
            cmd += ["--checkpoint", str(checkpoints / f"{name}.jsonl")]
        runner.run(name, cmd, [_out(stem, ".json")], threads=cpus if dense else None)

    if "tests" in stages:
        print("\n=== Stage: tests (verification suite) ===")
        if not runner.run("tests", [py, "-m", "pytest", "-q", str(REPO_ROOT / "tests")]):
            sys.exit("Verification tests failed (see logs/tests.log); no results were produced.")

    if "paper" in stages:
        print("\n=== Stage: paper (every figure, text and authors' conventions) ===")
        repro = _load_reproduce_module()
        for name, extra in repro.paper_runs(q, workers):
            for paper in (False, True):
                stem = dirs["paper_results"] / (name + ("_paperconv" if paper else ""))
                cmd = repro.run_command(py, stem, extra, paper)
                cmd[cmd.index("--backend") + 1] = args.backend
                dense = any(mode in extra for mode in ("kr-poincare", "bh-poincare", "spin-chain"))
                runner.run(f"paper_{stem.name}", cmd, [_out(stem, ".json")], threads=cpus if dense else None)

    if "kr" in stages:
        print("\n=== Stage: kr (single kicked-rotor pairs) ===")
        for m in ([16] if q else [96, 192]):
            steps = "4" if q else ("20" if m <= 96 else "12")
            main_run(f"kr_traj_m{m}_chaotic_K1.5", ["--mode", "kr-trajectory", "--m", str(m), "--k", "1.5",
                                                    "--x0", "4.7", "--p0", "3.0", "--steps", steps])
            main_run(f"kr_traj_m{m}_regular_K0.3", ["--mode", "kr-trajectory", "--m", str(m), "--k", "0.3",
                                                    "--x0", str(math.pi), "--p0", "0.5", "--steps", steps])
            main_run(f"kr_traj_m{m}_regular_K0.3_paperIC", ["--mode", "kr-trajectory", "--m", str(m), "--k", "0.3",
                                                            "--x0", "4.7", "--p0", "3.0", "--steps", steps])
        m_check = "16" if q else "96"
        main_run(f"kr_traj_m{m_check}_chaotic_K1.5_sinkhorn", ["--mode", "kr-trajectory", "--m", m_check, "--k", "1.5",
                                                               "--steps", "4" if q else "12", "--solver", "sinkhorn"])

    if "lyapunov" in stages:
        print("\n=== Stage: lyapunov (ensemble, exact W1) ===")
        for m in ([16, 24] if q else [48, 64, 96, 128, 192]):
            w = min(workers, args.heavy_workers) if m >= 128 else workers
            main_run(f"kr_lyapunov_m{m}_K1.5", ["--mode", "kr-lyapunov", "--m", str(m), "--k", "1.5",
                                                "--pairs", "4" if q else "64", "--steps", "4" if q else "10",
                                                "--bootstrap", "100" if q else "1000", "--lam-kicks", "300" if q else "2000",
                                                "--workers", str(w)])

    if "bh" in stages:
        print("\n=== Stage: bh (Bose-Hubbard trajectories) ===")
        for regime in ("regular", "chaotic"):
            main_run(f"bh_traj_{regime}", ["--mode", "bh-trajectory", "--regime", regime,
                                           "--L-list", "3,4" if q else "6,7,8,9,12", "--steps", "10" if q else "160"])

    if "bhinit" in stages:
        print("\n=== Stage: bhinit (exact t = 0 distance up to L = 30) ===")
        L_list = "3,4,5" if q else "6,8,10,12,14,16,20,24,30"
        main_run("bh_initial_regular", ["--mode", "bh-initial", "--regime", "regular", "--L-list", L_list])
        main_run("bh_initial_regular_theta2zero", ["--mode", "bh-initial", "--regime", "regular", "--L-list", L_list,
                                                   "--theta2-zero"])

    if "extended" in stages:
        print("\n=== Stage: extended (larger sizes; memory-checked, no fixed limits) ===")
        for m in (256, 384, 512):
            w = min(workers, args.heavy_workers)
            main_run(f"kr_lyapunov_m{m}_K1.5", ["--mode", "kr-lyapunov", "--m", str(m), "--k", "1.5", "--pairs", "64",
                                                "--steps", "12", "--bootstrap", "1000", "--lam-kicks", "2000",
                                                "--workers", str(w)])
        for m in (512, 1024):
            main_run(f"kr_traj_m{m}_chaotic_K1.5", ["--mode", "kr-trajectory", "--m", str(m), "--k", "1.5",
                                                    "--x0", "4.7", "--p0", "3.0", "--steps", "20", "--workers", str(workers)])
        for regime in ("regular", "chaotic"):
            main_run(f"bh_traj_{regime}_large", ["--mode", "bh-trajectory", "--regime", regime, "--L-list", "16,20,30",
                                                 "--steps", "160", "--workers", str(workers)])
        for L in (20, 24):                    # dense sectors (auto); L = 24 peaks near 90 GB
            main_run(f"bh_poincare_L{L}", ["--mode", "bh-poincare", "--L", str(L), "--bh-grid", "30",
                                          "--workers", str(workers)], dense=True)
        main_run("bh_initial_regular_large", ["--mode", "bh-initial", "--regime", "regular", "--L-list", "40,50,60"])
        for n, k in ((18, 6), (20, 7)):
            main_run(f"xxz_spin_chain_N{n}_k{k}", ["--mode", "spin-chain", "--n-spins", str(n), "--n-up", str(k)], dense=True)

    if "ceiling" in stages:
        print("\n=== Stage: ceiling (largest size per mode on this node, within the time cap) ===")
        cdir = dirs["ceiling"]
        ladders = LADDERS_QUICK if q else LADDERS
        picks = [x.strip().partition("@") for x in args.ladders.split(",")] if args.ladders else [(l, "", "") for l in ladders]
        chosen = [name for name, _, _ in picks]
        unknown = set(chosen) - set(ladders)
        if unknown:
            sys.exit(f"unknown ladders {sorted(unknown)}; choose from {sorted(ladders)}")
        first, last = {}, {}                                      # ladder@first[:last]
        for name, _, rng in picks:
            a, _, b = rng.partition(":")
            if a:
                first[name] = a
            if b:
                last[name] = b
        for name in set(first) | set(last):
            names = [st for st, _ in ladders[name]]
            for step in (s for s in (first.get(name), last.get(name)) if s):
                if step not in names:
                    sys.exit(f"ladder {name} has no step {step}; its steps are {names}")
            if name in first and name in last and names.index(last[name]) < names.index(first[name]):
                sys.exit(f"ladder {name}: step {last[name]} comes before {first[name]}")
        env_c = dict(runner.env)
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env_c[var] = str(cpus)                               # dense steps; worker pools divide the cores
        table = dirs["logs"] / "ceiling.jsonl"
        done = {}
        if args.resume and table.exists():
            for line in table.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    done[(row["ladder"], row["step"])] = row
        print(f"  cores {cpus}, memory available {available_bytes() / 2 ** 30:.0f} GiB, cap {args.ceiling_hours} h per step")
        for ladder in chosen:
            steps = ladders[ladder]
            names = [st for st, _ in steps]
            lo = names.index(first[ladder]) if ladder in first else 0
            hi = names.index(last[ladder]) + 1 if ladder in last else len(steps)
            steps = steps[lo:hi]
            for step, extra in steps:
                name = f"{ladder}_{step}"
                if (ladder, step) in done:
                    row = done[(ladder, step)]
                    print(f"  [skip] {name}: {row['status']}")
                    if row["status"] != "ok":
                        break
                    continue
                out = cdir / f"{name}.json"
                cmd = [py, run_py, *extra, "--workers", str(workers), "--backend", args.backend, "--output-json", str(out)]
                if args.shard_dir:                       # one subdirectory per step for its parts
                    cmd += ["--shard-dir", str(Path(args.shard_dir).resolve() / name)]
                    cmd += ["--shard", args.shard] if args.shard else []
                print(f"  [run ] {name}{f' part {args.shard}' if args.shard else ''} ...", flush=True)
                r = run_measured(cmd, dirs["logs"] / f"ceiling_{name}.log", args.ceiling_hours * 3600, env_c)
                row = {"ladder": ladder, "step": step, "cores": cpus, **r, **_ceiling_metrics(out)}
                if args.shard_dir:
                    row["shard"] = args.shard or "assembled"
                with open(table, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                print(f"         {r['status']} in {r['seconds']} s, peak {r['peak_gb']} GiB")
                if r["status"] != "ok":
                    break
        rows = [json.loads(l) for l in table.read_text().splitlines() if l.strip()]
        lines = [f"{'ladder':20s} {'largest ok':>12s} {'seconds':>9s} {'peak GiB':>9s}   first failure"]
        for ladder in chosen:
            mine = [r for r in rows if r["ladder"] == ladder]
            ok = [r for r in mine if r["status"] == "ok"]
            bad = [r for r in mine if r["status"] != "ok"]
            best = ok[-1] if ok else None
            lines.append(f"{ladder:20s} {best['step'] if best else '-':>12s} {best['seconds'] if best else '-':>9} "
                         f"{best['peak_gb'] if best else '-':>9}   {bad[0]['step'] + ': ' + bad[0]['status'] if bad else 'none'}")
        (dirs["logs"] / "ceiling_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))

    if "plots" in stages:
        print("\n=== Stage: plots ===")
        plot_py = str(REPO_ROOT / "plot_figures.py")
        runner.run("plots_main", [py, plot_py, "--mode", "main", "--results-dir", str(res), "--output-dir", str(dirs["figures"])])
        runner.run("plots_paper", [py, plot_py, "--mode", "paper", "--results-dir", str(dirs["paper_results"]),
                                   "--output-dir", str(dirs["paper_plots"])])

    if "summary" in stages:
        print("\n=== Stage: summary ===")
        write_summary(summarize(dirs, q), dirs["logs"])

    if "bundle" in stages:
        print("\n=== Stage: bundle ===")
        bundle = base / f"results_bundle_{time.strftime('%Y%m%d_%H%M%S')}.tar.gz"
        with tarfile.open(bundle, "w:gz") as tar:
            for key in ("results", "figures", "paper_results", "paper_plots", "logs", "ceiling"):
                if dirs[key].exists():
                    arc = dirs[key].relative_to(REPO_ROOT) if dirs[key].is_relative_to(REPO_ROOT) \
                        else Path(base.name) / dirs[key].relative_to(base)
                    tar.add(dirs[key], arcname=str(arc))
        print(f"Bundle written: {bundle}  ({bundle.stat().st_size / 1e6:.1f} MB)")

    failed = [e["name"] for e in runner.manifest if e["status"].startswith("FAILED")]
    print("\nAll requested stages finished." + (f" FAILED runs (see logs/<name>.log): {failed}" if failed else " No failures."))


if __name__ == "__main__":
    main()
