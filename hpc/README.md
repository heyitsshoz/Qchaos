# Running on a cluster: one node or several

Everything here runs from one checkout of the repository on a filesystem that the compute nodes share (e.g. a
home or project directory). Run nothing heavy on a login node.

| File | Purpose |
|---|---|
| `pbs_job.sh` | PBS (PBS Pro or Torque) job: runs the test suite, then `run_hpc.py` |
| `slurm_job.sh` | the same for SLURM |
| `merge_runs.py` | gathers the output folders of several jobs into one |
| `check_ceiling.py` | checks every certified interval and eigenvector bound of ladder outputs, and dense against sliced |
| `gpu_benchmark.py` | optional: measures a GPU against the CPU for this code's FP64 work |
| `SHA256SUMS.txt` | hashes of every code file of this version (`sha256sum -c hpc/SHA256SUMS.txt`) |

## 1. What the large runs need (measured)

From the cluster runs (results/TABLES.md, table 1); nodes with 64 cores and 251 GB, one job per node.

| Run | Peak memory | Wall time | Cores | Notes |
|---|---|---|---|---|
| kr-poincare m = 384 | 162 GiB | 31.8 h | 32 | eigendecomposition 7.8 h (does not use more cores well), then the W1 problems about 24 h (parallel) |
| bh-poincare dense L = 26 | 133 GiB | 8.2 h | 16 | mostly the three sector eigendecompositions |
| bh-poincare sliced L = 24 | 182 GiB | 29.8 h | 14 workers | about 13 GiB per worker |
| bh-poincare sliced L = 26 | 243 GiB at 41 % done | about 87 h (estimate) | 14 workers | did not finish in 36 h; split it over nodes (Section 3.2) |
| spin-chain N = 20, k = 7 | 135 GiB | 11.9 h | 6 | two dense eigendecompositions (eps = 0.01 and 0.5) |
| spin-chain N = 23, k = 6 | over 180 GiB | over 40 h | 16 | did not finish (MRRR forced by memory) |
| bh-trajectory L = 44 | 100 GiB | 21.4 h | 22 | one core per time point |
| kr-trajectory m = 768 | 14 GiB | 18.7 h | 12 | one core per kick |
| kr-lyapunov m = 512 | 7 GiB | 14.6 h | 8 | one core per pair |

Large dense eigendecompositions gain little from more cores: at bh-poincare L = 26 the eigenpairs took 8.6 h on
6 cores and 7.3 h on 16 (rounds 5 and 6, same LAPACK routine). Cores speed up the parallel parts (W1 problems,
slicing intervals, time points, pairs).

## 2. One node

```bash
# PBS: separate the items of STAGES and LADDERS with + (qsub -v splits on commas)
qsub -l select=1:ncpus=16:mem=220gb -l walltime=24:00:00 \
     -v STAGES=ceiling+bundle,LADDERS=bh-poincare@L26:L26,CEILING_HOURS=20,QPD_MEM_GB=220 hpc/pbs_job.sh
# SLURM
sbatch --cpus-per-task=16 --mem=220G --time=24:00:00 \
       --export=ALL,STAGES=ceiling+bundle,LADDERS=bh-poincare@L26:L26,CEILING_HOURS=20 hpc/slurm_job.sh
```

Variables of both job scripts:

| Variable | Meaning |
|---|---|
| `STAGES` | stages of `run_hpc.py` (default: everything except `extended` and `ceiling`) |
| `LADDERS` | ladders of the ceiling stage; `ladder@first:last` runs only those steps (e.g. `kr-poincare@m384:m384`) |
| `CEILING_HOURS` | wall-time cap per ladder step |
| `QPD_MEM_GB` | (PBS) the memory the job requested: PBS exports none, and a shared node's `MemAvailable` includes other jobs' memory. SLURM exports its own (`SLURM_MEM_PER_NODE`) |
| `OUT_DIR` | write all outputs there instead of into the repository (needed for several jobs at once) |
| `SHARD`, `SHARD_DIR` | split one step over several jobs (Section 3.2) |
| `PY` | the Python interpreter (default `python`) |
| `GPU=1` | keep the node's GPU visible (by default CPU jobs hide it) |

Every job writes `logs/node_memory.txt` at its start: the node's actually free memory. If it is far below the
request, other users' processes hold memory that the scheduler does not count; move the job. A job that reaches
its wall time can be resubmitted with the same command: `--resume` skips finished steps and reuses finished
distance computations.

## 3. Several nodes

### 3.1 Different work on different nodes

Each job gets its own `OUT_DIR`; any number can run at once from one checkout.

```bash
cd /path/to/repository
for spec in "paper:paper" "kr:kr+lyapunov" "bh:bh+bhinit"; do
    name=${spec%%:*}; stages=${spec#*:}
    qsub -N $name -l select=1:ncpus=16:mem=64gb -l walltime=12:00:00 \
         -v STAGES=$stages,OUT_DIR=runs/$name,QPD_MEM_GB=64 hpc/pbs_job.sh
done
qsub -N ceil -l select=1:ncpus=16:mem=220gb -l walltime=48:00:00 \
     -v STAGES=ceiling,LADDERS=kr-poincare@m192:m320,CEILING_HOURS=24,OUT_DIR=runs/ceil,QPD_MEM_GB=220 hpc/pbs_job.sh
# when all have finished: gather, then draw, score and check everything
python hpc/merge_runs.py runs/paper runs/kr runs/bh runs/ceil --into runs/all
python run_hpc.py --stages plots,summary,bundle --out-dir runs/all
python hpc/check_ceiling.py runs/all
```

`merge_runs.py` refuses to merge two different versions of the same result file, so runs of one step on two nodes
cannot be mixed by accident.

### 3.2 One large step split over several nodes

Two steps can be split; the parts can run on any nodes at the same time:

* **kr-poincare** (scan points). Each part repeats the eigendecomposition and solves its share of the W1
  problems, which dominate at large m. For m = 384 on 4 nodes: about 7.8 h + 24 h / 4, so about 14 h per part
  instead of 32 h on one node, for about 1.7 times the node-hours.
* **bh-poincare-sliced** (slicing intervals). Each part solves every n-th interval; nothing is repeated. Memory
  is set by the workers per part: 182 GiB with 14 workers at L = 24, and 243 GiB with 14 workers when L = 26 was
  stopped, so plan at least 17 GiB per worker plus about 10 GiB at L = 26. The number of workers is the number of
  cores requested.

The parts write to `SHARD_DIR` (a directory every node can reach) and no result file. Afterwards one job with the
same `LADDERS`, `SHARD_DIR` and no `SHARD` assembles each step: it checks that every part was made by the same
code with the same settings, that each scan point or interval occurs exactly once, and then writes the result
(for bh-poincare it also runs the certificate checks and the W1 problems, about 1 h at L = 26 on 16 cores).

PBS, with the assembly held until all parts have succeeded:

```bash
cd /path/to/repository
SD=$PWD/shards; ids=""
for i in 0 1 2 3; do       # 10 cores = 10 slicing workers: about 10 x 17 GiB + 10 GiB at L = 26
    id=$(qsub -l select=1:ncpus=10:mem=220gb -l walltime=40:00:00 \
         -v STAGES=ceiling,LADDERS=bh-poincare-sliced@L26:L26,CEILING_HOURS=36,QPD_MEM_GB=220,OUT_DIR=runs/bh26_part$i,SHARD=$i/4,SHARD_DIR=$SD \
         hpc/pbs_job.sh)
    ids="$ids:$id"
done
qsub -W depend=afterok$ids -l select=1:ncpus=16:mem=128gb -l walltime=06:00:00 \
     -v STAGES=ceiling+bundle,LADDERS=bh-poincare-sliced@L26:L26,CEILING_HOURS=5,QPD_MEM_GB=128,OUT_DIR=runs/bh26,SHARD_DIR=$SD \
     hpc/pbs_job.sh
```

SLURM:

```bash
SD=$PWD/shards; ids=""
for i in 0 1 2 3; do
    id=$(sbatch --parsable --cpus-per-task=32 --mem=220G --time=24:00:00 \
         --export=ALL,STAGES=ceiling,LADDERS=kr-poincare@m384:m384,CEILING_HOURS=22,OUT_DIR=runs/kr_part$i,SHARD=$i/4,SHARD_DIR=$SD \
         hpc/slurm_job.sh)
    ids="$ids:$id"
done
sbatch --dependency=afterok$ids --cpus-per-task=4 --mem=16G --time=01:00:00 \
       --export=ALL,STAGES=ceiling+bundle,LADDERS=kr-poincare@m384:m384,CEILING_HOURS=1,OUT_DIR=runs/kr384,SHARD_DIR=$SD \
       hpc/slurm_job.sh
```

The same works without a scheduler (`python quantum_physical_distance.py --mode ... --shard i/n --shard-dir DIR`, then the same
command with `--shard-dir DIR` only). A step cannot be split further than this: a single dense eigendecomposition
(kr-poincare, bh-poincare dense, spin-chain) needs the memory of one node, since the code does not use a
distributed eigensolver (ScaLAPACK, ELPA).

The split runs were checked against single runs: tests/test_multinode.py (kicked rotor m = 10, Bose-Hubbard
L = 8 sliced, and the whole `run_hpc.py` workflow at the `--quick` sizes). They have not yet been used on the
cluster at the large sizes.

## 4. After the jobs

```bash
python hpc/check_ceiling.py runs/<job>            # every interval, bound and dense-vs-sliced pair; exit 1 on failure
python hpc/check_ceiling.py runs/dense runs/sliced  # also compares dense and sliced runs made in different folders
```

`check_ceiling.py` prints, per step, the number of certified intervals and the widest, the eigenvector bound as a
fraction of the values, the eigensolver route, tau and merged groups, the split angles of the kicked rotor, and
for trajectory runs the measured effect of the time evolution on W1.

## 5. Lessons from a shared cluster

* Request memory explicitly and set `QPD_MEM_GB` to it on PBS; check `logs/node_memory.txt`.
* A node's clock can be wrong (some showed 2021 or 2023): file names and timestamps then carry those dates;
  measured durations are unaffected.
* GPUs: `--backend cupy` runs the dense eigendecompositions and FFTs on a GPU and agrees with the CPU (1e-11), but
  consumer GPUs have weak FP64, 24 GB limits a dense block to about n = 28,000, and no result here used a GPU.
* SciPy's LAPACK uses 32-bit integers: dense eigendecompositions beyond n = 32,766 go through the 64-bit LAPACK
  bundled with NumPy (checked by `tests/test_spectral.py`; set `QPD_LARGE_EIGH=40000` on a node with enough memory
  to run the large-n tests).
