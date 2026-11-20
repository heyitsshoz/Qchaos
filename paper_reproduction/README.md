# Paper reproduction: Phys. Rev. E 103, 042209 (2021)

`reproduce_paper.py` defines every run behind the figures of the paper (`paper_runs()`) and runs each twice:

* `<name>.json`: following the paper's text;
* `<name>_paperconv.json`: with the conventions of the authors' code (`--paper-conventions`), which is what
  produced the published figures.

```bash
python run_hpc.py --stages paper,plots,summary --workers 8 --out-dir runs/paper    # recommended: logs, scores
python paper_reproduction/reproduce_paper.py --workers 8 --results-dir R --plots-dir P   # the same runs directly
python paper_reproduction/reproduce_paper.py --quick                                 # tiny sizes, environment check only
```

`run_hpc.py --stages summary` scores the runs against `paper_figure_data.json` and writes `logs/summary.txt`;
`python results/compare_paper_runs.py runs/paper/paper_results` compares them with the archived cluster run.

| Figure | Runs | System |
|---|---|---|
| 4 (a-d) | `kr_traj_m30_K{0.3,0.9,1.5}`, `kr_traj_m30_K1.5_T50` | kicked rotor, m = 30, packets at (4.7, 3.0) and one cell away |
| 5 (b, d) | `kr_poincare_m30_K{0.9,1.5}` | chaos measure for packets on every Planck cell (m = 30; the paper does not state its size) |
| 6 (a, b) | `bh_traj_{regular,chaotic}` | Bose-Hubbard, L = 6..9, (n1, theta1) = (0.220 / 0.420, 0.8 pi), dn1 = 0.001 |
| 7 (b) | `bh_poincare_L10` | Bose-Hubbard Poincaré section, L = 10, exact infinite-time average |
| 8, 9 | `xxz_spin_chain_N15_k5` | XXZ chain, 15 spins, 5 up, defect on the second site, J1 = 1, J2 = 0.5 |

All distances are exact W1 with a certified interval. The kicked-rotor x-axis is the kick number; the paper's axis
starts at 1 for the initial state.

`paper_figure_data.json` holds the published values used for the comparison, with how each was obtained: Fig. 4
and Fig. 9 from the vector paths of the PDF (precision about 1e-3), Fig. 6 (L = 9) digitized from the embedded
image (about 0.03e-3), the Fig. 5 value ranges from its caption, and the Fig. 7 colour bar and captured fraction
from the figure and the text.

Agreement of the archived cluster run (round 3) with the published figures, using the authors' conventions:
Fig. 4 RMS 0.0003-0.0006, Fig. 6 (L = 9) 0.035e-3 and 0.047e-3, Fig. 9 0.0010 and 0.0001; Fig. 7 captured
fraction 72.0 % +/- 3.6 % (paper 70 % +/- 7 %); Fig. 8 <r> 0.393 and 0.513. Fig. 5 is not reproduced.
docs/PAPER_COMPARISON.md explains every difference between the paper's text and the authors' code, and the open
point of Fig. 5.
