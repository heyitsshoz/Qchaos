# Results: the cluster archives and how to check them

`archive/` holds the four files the cluster jobs returned (rounds 3-6), unchanged; their SHA-256 sums are in
`archive/SHA256SUMS`. Nothing in them was edited, rounded or selected. Everything quoted in docs/RESULTS.md and
docs/PAPER_COMPARISON.md comes from these files, through the scripts below.

| File | Made by the code version (fingerprint*) | Contents |
|---|---|---|
| `round3_results.tar.gz` | 5a15021373d9c295 (3 Nov 2026) | job `main`: every paper figure, in both conventions, with the comparison against the published values (`QuantumChaos_main/logs/summary.txt`), the kicked-rotor and Bose-Hubbard main stages and their figures; ceiling jobs `ceilA` (Bose-Hubbard maps), `ceilB` (spin chain, kicked-rotor map), `ceilC` (trajectories, growth rates, bh-initial) |
| `round4_results.tar.gz` | 62d6dd8b6a1923db (6 Nov 2026) | ceiling jobs `bhdense`, `bhsliced`, `kr`, `spin` |
| `round5_results.tar.gz` | 438aabf0dcc80790 (9 Nov 2026) | ceiling jobs `bhdense`, `bhsliced`, `kr`, `spin` |
| `round6_results.tar.gz` | a338c1326aebb673 (15 Nov 2026) | ceiling jobs `kr`, `bhdense`, `bhsliced`, `bhtraj`, `krtraj`, `krlyap`, `spin` |

\* the first 16 hex digits of the SHA-256 of that version's `hpc/SHA256SUMS.txt`. Each JSON output also records
the full SHA-256 of the main script and of every `qpd` engine that produced it (`metadata.provenance`). The
cluster jobs ran `quantum_physical_distance.py` from a copy named `run.py`, which is the name their logs and the
`code_file` field show; the recorded hash identifies the code.

Each archive also holds the cluster's test-suite log and quick-check log of that round (every round passed
both), the memory probes of the nodes, `logs/` of every job (one log per ladder step, `ceiling.jsonl` with the
status, time and peak memory of every step, `node_memory.txt`), the `check_ceiling_*.txt` outputs, and each job's
results bundle. The files are as returned, so they contain the cluster's absolute paths and host names, and the
dates of the nodes' clocks, some of which were wrong (2021, 2023).

The W1 intervals in the archives were computed by the code versions listed above. The released
`qpd/transport.py` prices the rounding of the input distributions in the lower bound after centring the dual
pair (docs/METHODS.md, Section 3, item 5), which those versions did not do; for the same solve, its lower bound
differs from the archived one by less than 1e-14 times the grid diameter, and its upper bound is the same up to
rounding. No number quoted in the documentation depends on that difference.

## Scripts

| Command (from the repository root) | What it does |
|---|---|
| `python results/make_tables.py` | builds `results/TABLES.md` (every ladder step, every chaos map with its certificates, the spin chain, the trajectories, the growth rates, bh-initial, the cross-checks between runs, the agreement with the published figures) directly from the archives; `--check` verifies that the committed file matches |
| `python results/compare_paper_runs.py DIR` | compares a new run of the paper figures (`run_hpc.py --stages paper --out-dir X`, then `DIR = X/paper_results`) with the archived round-3 run |
| `python results/kr_bound_gain.py 16 24 32 48` | the population-weighted against the Cauchy-Schwarz eigenvector bound of the kicked-rotor map at small m |
| `python results/degeneracy_check.py 1e-9` | the kicked-rotor chaos measure at K = 0.9, m = 30 with the code's degeneracy rule and with every pair of levels closer than a fixed tolerance merged |
| `python results/kick0_check.py 32 64 128` | two kicked-rotor packets one cell apart at kick 0: exact one-cell translates, W1 slightly below the shift, mass in the far tails |

To check the ladder outputs of an archive with the current checker:

```bash
mkdir -p /tmp/r6 && tar xzf results/archive/round6_results.tar.gz -C /tmp/r6
for d in /tmp/r6/QuantumChaos_*/; do python hpc/check_ceiling.py "$d"; done
python hpc/check_ceiling.py /tmp/r6/QuantumChaos_bhdense /tmp/r6/QuantumChaos_bhsliced
```

## Records made on a workstation (21 Nov 2026)

* `regression_2026-11-21.txt`: the released code run on every paper figure except the two `kr-poincare` runs with
  `--paper-conventions`, compared with the round-3 cluster run: 18 files, largest relative difference 3.5e-12.
* `kr_bound_gain_2026-11-21.txt`: output of `kr_bound_gain.py` for m = 16-48.
* `degeneracy_check_2026-11-21.txt`: output of `degeneracy_check.py` with tolerance 1e-9.
* `kick0_check_2026-11-21.txt`: output of `kick0_check.py` for m = 32, 64, 128.
