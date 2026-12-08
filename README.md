# Certified physical distance between quantum states

An independent reproduction and extension of

> Z. Wang, Y. Wang and B. Wu, "Quantum chaos and physical distance between quantum states",
> *Phys. Rev. E* **103**, 042209 (2021), doi:[10.1103/PhysRevE.103.042209](https://doi.org/10.1103/PhysRevE.103.042209)

The paper defines the distance between two quantum states as the Wasserstein-1 (earth mover's) distance between
their probability distributions over Planck cells of phase space. It reduces to the classical phase-space
distance as hbar -> 0, which gives quantum analogues of the Lyapunov exponent and of a chaos map on a Poincaré
section. The paper applies it to a kicked rotor, a three-site Bose-Hubbard ring and an XXZ spin chain.

This repository computes every quantity of the paper exactly, attaches a mathematical certificate to every
number, and extends the computations to systems up to 655 times larger in Hilbert-space dimension.

## At a glance

* **Exact distances with certificates.** Every distance is an exact solution of the transport linear program,
  stored with a proven interval lower <= W1 <= upper (relative width 1e-12 to 1e-9). Infinite-time averages are
  computed exactly from symmetry-resolved eigenpairs, with a rigorous bound on the effect of eigenvector errors.
* **The published figures are reproduced** with the conventions of the authors' code: Fig. 4 to RMS 0.0003-0.0006,
  Fig. 6 to 0.035-0.047 x 1e-3, Fig. 9 to 0.0001-0.0010, all within the precision of the published plots; Figs. 7
  and 8 in their ranges and statistics; Fig. 5(d) to its published range. The published range of Fig. 5(b) is an
  artefact of the published scripts, and its corrected value depends on the averaging convention (explained below).
* **Larger systems**, each run on one cluster node:

| Quantity (figure of the paper) | Paper | This work | Factor |
|---|---|---|---|
| Kicked rotor, distance in time (Fig. 4) | 900 | 589,824 | 655x |
| Kicked rotor, infinite-time chaos map (Fig. 5) | not stated (900 at m = 30, where Fig. 5(d) is reproduced) | 147,456 | 164x |
| Bose-Hubbard, distance in time (Fig. 6) | 3,321 | 1,875,016 | 565x |
| Bose-Hubbard, infinite-time chaos map (Fig. 7) | 5,050 | 228,826 | 45x |
| XXZ chain (Figs. 8-9) | 3,003 | 77,520 | 26x |

* **Everything is checkable.** The files returned by the cluster jobs are archived unchanged in
  `results/archive/`; every table in the documentation is regenerated from them by `results/make_tables.py`.
  382 automated tests check every engine against independent references.

## What the results show

* **Kicked rotor, distance in time.** At m = 768 (dimension 589,824) the exact W1 between two packets one cell
  apart equals the classical distance of the same pair to within 1 % for 8 kicks, then grows faster as the
  packets spread.
* **Growth rates.** In every ensemble run (m = 64 to 512) the quantum distance grows at the rate of the classical
  distance of the same pairs to within 0.016 per kick (at most 1.6 standard errors; +0.0002 +/- 0.0053 at m = 512).
  These are rates over the 1-5 kicks before saturation, not the Lyapunov exponent itself, which this project does
  not resolve: the window before saturation grows only like ln(1/hbar).
* **Chaos maps.** The kicked-rotor map has converged in m (m = 320 against m = 384: correlation 0.99983). The
  Bose-Hubbard map at L = 26 carries an eigenvector bound of at most 0.0099 % of a value, and two independent
  eigensolvers (dense and spectrum slicing) agree to 1.2e-11 at L = 24.
* **Distances below one Planck cell** are not close to the classical distance in general: for the Bose-Hubbard
  pair of Fig. 6 the ratio is 0.96-1.77 for L = 16-50, set by where the states sit inside the cells. This is a
  property of the coarse-grained definition, not a numerical effect.

Details, error bars, cross-checks and what did not finish: [docs/RESULTS.md](docs/RESULTS.md).

## How this differs from the paper

* **Certified transport at scale.** At the paper's sizes the transport problems are small enough for dense exact
  solvers (the paper used the PyEMD package, and notes that its code could not handle larger systems). Here W1 is
  solved exactly by column generation, with memory linear in the number of cells, and every value carries a proven
  interval that includes rounding.
* **The paper's text and the authors' code differ** in several choices: packet width, step order and the
  "expectation" distance in Fig. 4, the basis in Fig. 5 (momentum states in the code, Planck cells in the text),
  the phase convention in Fig. 6, grids and energy shell in Fig. 7, and the metric in Fig. 9 (Hamming in the code,
  the L1 metric of Eq. 23 in the text). The default follows the text; `--paper-conventions` follows the authors'
  code, which is what reproduces the published curves. For `kr-poincare` it computes the indicator of another of
  their scripts, `kickedRotorStat.py`; the script behind Fig. 5 is reproduced separately, in
  `paper_reproduction/fig5_check/`.
* **Degenerate levels.** Levels of different symmetry sectors are never merged. Merging levels closer than a fixed
  tolerance (the authors' code uses 1e-6 for Figs. 5 and 7) replaces the infinite-time average by an average over
  times shorter than 1/tolerance, because of tunnelling splittings far below any tolerance: with a tolerance of
  1e-9, kicked-rotor values at K = 0.9, m = 30 change by up to 94 % (`results/degeneracy_check_2026-11-21.txt`).
* **Fig. 5.** The figure was made with the authors' `kickedRotorStatXP.py`, which `paper_reproduction/fig5_check/`
  re-implements at m = 30 with certified W1. Panel (d) gives [0.0334, 1.4102] against the published [0.03, 1.41].
  The published range of panel (b), [1.07, 82.3], is an artefact of the published scripts (for K < pi/3 the kick
  operator was incomplete and not unitary; the authors have since corrected it). With the corrected operator the
  value depends on which near-degenerate levels are merged: [0.37, 1.47], median 0.71, for the strict
  infinite-time average, and [0.52, 1.47], median 1.15, when the levels closer than 1e-6 are merged.

Full comparison and the agreement scores: [docs/PAPER_COMPARISON.md](docs/PAPER_COMPARISON.md).

## What is computed, and how

| Mode | Quantity | Method | Guarantee |
|---|---|---|---|
| `kr-trajectory` | kicked rotor: classical, expectation and physical distance per kick (Fig. 4) | exact Floquet map by FFT; exact W1 | certified W1; propagation rounding measured |
| `kr-lyapunov` | ensemble growth rate of the distance vs the classical rate of the same pairs (Eq. 11) | as above, pairs in the chaotic sea, fit window before saturation | certified W1; bootstrap errors |
| `kr-poincare` | chaos measure Upsilon = W1(P_inf, uniform) for packets on every cell (Fig. 5, Eq. 13) | exact infinite-time average from parity-resolved Floquet eigenpairs | certified W1; eigenvector bound per value |
| `bh-trajectory` | Bose-Hubbard: distance vs time for several L (Fig. 6) | Chebyshev propagation; exact W1 on the L^4 cells | certified W1; rigorous truncation bound |
| `bh-initial` | exact t = 0 distance of the Fig. 6 pair for many L | exact W1 | certified W1 |
| `bh-poincare` | chaos measure on the Poincaré section (Fig. 7) | S3-sector eigenpairs, dense or by spectrum slicing; energy-shell ergodic reference | certified W1; eigenvector bound per value |
| `spin-chain` | XXZ level statistics (Fig. 8) and chaos measure of localized states (Fig. 9) | dense eigenpairs; W1 as a min-cost flow on a graph | certified W1; eigenvector bound per value |

How each step is computed, why it is done that way, and the references: [docs/METHODS.md](docs/METHODS.md).

## Quick start

Tested with Python 3.12 (workstation) and 3.13 (cluster); `requirements.txt` pins the versions that produced
the archived results. On a workstation use small sizes only; the large runs are for cluster nodes.

```bash
pip install -r requirements.txt
python -m pytest -q tests/                      # 382 tests, about 3 minutes
python run_hpc.py --quick --workers 2 --out-dir runs/quick      # environment check at tiny sizes (not results)
```

Reproduce the paper's figures (text conventions and the authors' conventions), score them against the
published values, and compare with the archived cluster run:

```bash
python run_hpc.py --stages paper,plots,summary --workers 8 --out-dir runs/paper
cat runs/paper/logs/summary.txt                  # agreement with the published figures
python results/compare_paper_runs.py runs/paper/paper_results
```

On 4 cores of a workstation every paper run except the two `kr-poincare` runs with `--paper-conventions` took about
7 minutes in total; those two took about 2 minutes each on a 16-core node.

Fig. 5 with the conventions of the script behind it (m = 30; about 12 minutes on a workstation; the scripts and what
each shows: [paper_reproduction/fig5_check/README.md](paper_reproduction/fig5_check/README.md)):

```bash
PYTHONPATH=. python paper_reproduction/fig5_check/run_variants.py
```

Single runs:

```bash
python quantum_physical_distance.py --mode kr-trajectory --m 30 --k 1.5 --steps 20 --paper-conventions --output-json fig4c.json
python quantum_physical_distance.py --mode kr-poincare --m 30 --k 0.9 --output-json fig5b.json
python quantum_physical_distance.py --mode bh-trajectory --regime regular --L-list 6,7,8,9 --steps 160 --output-json fig6a.json
python quantum_physical_distance.py --mode bh-poincare --L 10 --bh-grid 30 --output-json fig7b.json
python quantum_physical_distance.py --mode spin-chain --n-spins 15 --n-up 5 --paper-conventions --output-json fig9.json
python quantum_physical_distance.py --mode kr-lyapunov --m 96 --pairs 64 --steps 10 --workers 8 --output-json lyap_m96.json
python plot_figures.py --mode paper --results-dir <folder of the JSON files> --output-dir plots
```

`python quantum_physical_distance.py --help` lists every option. Every JSON output stores its arguments and the
SHA-256 of the code that made it.

## On a cluster, on one node or several

```bash
qsub -v STAGES=ceiling+bundle,LADDERS=bh-poincare@L24:L24,CEILING_HOURS=20,QPD_MEM_GB=220 hpc/pbs_job.sh     # PBS
sbatch --export=ALL,STAGES=ceiling+bundle,LADDERS=bh-poincare@L24:L24,CEILING_HOURS=20 hpc/slurm_job.sh      # SLURM
```

Several nodes: give each job its own output folder (`OUT_DIR`) and gather them with `hpc/merge_runs.py`; or split
one large kicked-rotor map or Bose-Hubbard slicing run over several nodes (`SHARD=i/n`, `SHARD_DIR`), after which
one job assembles and checks the parts. Measured memory and time of the large runs, and complete PBS and SLURM
examples: [hpc/README.md](hpc/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `quantum_physical_distance.py` | the models, modes and command line |
| `qpd/` | engines: `netsimplex` (min-cost flow), `transport` (certified W1), `spectral` (eigensolvers, symmetry sectors, certificates), `longtime` (infinite-time averages and their bounds), `slicing` (spectrum slicing), `propagation` (Chebyshev), `resources` (memory and core checks) |
| `run_hpc.py` | runs the stages (tests, paper figures, main runs, size ladders, plots, summary) with logs and a manifest |
| `plot_figures.py` | every figure, drawn from result files only |
| `paper_reproduction/` | the list of paper runs, the values extracted from the published figures, and `fig5_check/` (the script behind Fig. 5, re-implemented) |
| `hpc/` | PBS and SLURM jobs, merging of several jobs, the output checker, code hashes |
| `tests/` | the verification suite |
| `results/` | the cluster archives, the scripts that turn them into tables, and the generated tables |
| `docs/` | methods, results, comparison with the paper |
| `LICENSE` | the MIT licence |

## Verifying

This version's code fingerprint (first 16 hex digits of the SHA-256 of `hpc/SHA256SUMS.txt`): `6efde2dbaf1e1f08`.

```bash
sha256sum -c hpc/SHA256SUMS.txt                       # this version of the code
(cd results/archive && sha256sum -c SHA256SUMS)       # the archives
python results/make_tables.py --check                 # the tables match the archives
python -m pytest -q tests/
```

[results/README.md](results/README.md) explains how to re-check every archived run with `hpc/check_ceiling.py`.

## Limitations

* Dense eigendecompositions must fit in one node's memory (about n = 88,000 in 220 GB). Beyond that the
  Bose-Hubbard map uses spectrum slicing; the kicked-rotor map and the spin chain have no such path yet.
* The bounds hold rigorously but are worst-case. Rounding in the time evolution and in forming the distributions
  is measured, not bounded (docs/METHODS.md, Section 10).
* The Lyapunov exponent itself is not reproduced.
* Fig. 5(b) has no unique corrected value: it depends on the averaging convention (docs/PAPER_COMPARISON.md,
  Section 3).
* The archived kicked-rotor map at m = 384 records only the Cauchy-Schwarz form of the eigenvector bound (at most
  0.31 % of a value); the code also computes the tighter population-weighted form, which was not run at that size.

## Found a bug?

If you find a bug, or any number that does not check out, please contact me:
**yusuf_tahir.sias25@krea.ac.in**. It helps to include the command you ran and the `provenance` block of the
JSON output (it records every argument and the hash of the code that made the file).

## Citation and contact

If you use this code, please cite the paper above. Author of this repository: Yusuf Tahir, School of Interwoven
Arts and Sciences, Krea University (yusuf_tahir.sias25@krea.ac.in), in collaboration with Prof. Biao Wu, Peking
University.

```bibtex
@article{Wang2021QuantumChaos,
  title   = {Quantum chaos and physical distance between quantum states},
  author  = {Wang, Zhenduo and Wang, Yijie and Wu, Biao},
  journal = {Physical Review E}, volume = {103}, number = {4}, pages = {042209}, year = {2021},
  doi     = {10.1103/PhysRevE.103.042209}
}
```

## Licence

MIT (see `LICENSE`). The code may be reused and modified, including in other projects, provided the copyright
notice and the licence text are kept with it.
