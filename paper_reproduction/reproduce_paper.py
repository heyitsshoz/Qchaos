"""reproduce_paper.py
===================
Runs every figure of Wang, Wang and Wu, "Quantum chaos and physical distance between quantum states",
Phys. Rev. E 103, 042209 (2021) twice:

  * following the paper's text (default code path), and
  * with --paper-conventions, i.e. the conventions of the authors' own code, which is what produced the
    published figures (packet width, step order and centroid in Fig. 4, absolute phases in Fig. 6,
    grids/shell bounds in Fig. 7, Hamming metric in Fig. 9). For the Fig. 5 runs it computes the eigenbasis
    indicator of the authors' kickedRotorStat.py; Fig. 5 itself was made with their kickedRotorStatXP.py, which
    paper_reproduction/fig5_check/ reproduces.

All distances use the exact W1 solver. Results go to results/ and figures to plots/ (or the directories given).
Use --quick for a tiny smoke test of the environment (seconds; not a result). run_hpc.py at the repository
root calls paper_runs() from here, so this list is the single definition of the paper reproduction.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPRO_DIR = Path(__file__).resolve().parent


def paper_runs(quick: bool = False, workers: int | None = None) -> list[tuple[str, list[str]]]:
    """(output stem, arguments of quantum_physical_distance.py) for every paper figure; each runs with and without --paper-conventions."""
    w = ["--workers", str(workers)] if workers else []
    m_kr = "12" if quick else "30"
    runs: list[tuple[str, list[str]]] = []
    for K, steps, tag in (("0.3", "20", ""), ("0.9", "20", ""), ("1.5", "20", ""), ("1.5", "50", "_T50")):
        runs.append((f"kr_traj_m30_K{K}{tag}", ["--mode", "kr-trajectory", "--m", m_kr, "--k", K,
                                                "--steps", "6" if quick else steps]))
    for K in ("0.9", "1.5"):
        runs.append((f"kr_poincare_m30_K{K}", ["--mode", "kr-poincare", "--m", "8" if quick else "30", "--k", K] + w))
    for regime in ("regular", "chaotic"):
        runs.append((f"bh_traj_{regime}", ["--mode", "bh-trajectory", "--regime", regime,
                                           "--L-list", "3,4" if quick else "6,7,8,9", "--steps", "10" if quick else "160"]))
    runs.append(("bh_poincare_L10", ["--mode", "bh-poincare", "--L", "4" if quick else "10",
                                     "--bh-grid", "5" if quick else "30"] + w))
    runs.append(("xxz_spin_chain_N15_k5", ["--mode", "spin-chain", "--n-spins", "8" if quick else "15",
                                           "--n-up", "3" if quick else "5"]))
    return runs


def run_command(python: str, stem: Path, extra: list[str], paper: bool) -> list[str]:
    """Full command line for one run, writing stem.csv and stem.json."""
    run_py = REPO_ROOT / "quantum_physical_distance.py"
    # stems contain dots (K1.5), so append extensions instead of using Path.with_suffix
    cmd = [python, str(run_py), *extra, "--backend", "numpy",
           "--output-csv", f"{stem}.csv", "--output-json", f"{stem}.json"]
    return cmd + (["--paper-conventions"] if paper else [])


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce every figure of PRE 103, 042209 (text and authors' conventions).")
    parser.add_argument("--only-plots", action="store_true", help="Skip the simulations and only redraw the figures.")
    parser.add_argument("--quick", action="store_true", help="Tiny sizes to check the environment (not results).")
    parser.add_argument("--workers", type=int, default=None, help="Worker processes for the Poincare scans.")
    parser.add_argument("--results-dir", type=Path, default=REPRO_DIR / "results")
    parser.add_argument("--plots-dir", type=Path, default=REPRO_DIR / "plots")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter to use.")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    if not args.only_plots:
        for name, extra in paper_runs(args.quick, args.workers):
            for paper in (False, True):
                cmd = run_command(args.python, args.results_dir / (name + ("_paperconv" if paper else "")), extra, paper)
                print(f"\n[Executing] {' '.join(cmd)}", flush=True)
                subprocess.run(cmd, check=True)

    cmd = [args.python, str(REPO_ROOT / "plot_figures.py"), "--mode", "paper",
           "--results-dir", str(args.results_dir), "--output-dir", str(args.plots_dir)]
    print(f"\n[Executing] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    print("\nPaper reproduction complete. Results:", args.results_dir, "| Figures:", args.plots_dir)


if __name__ == "__main__":
    main()
