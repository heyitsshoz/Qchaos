#!/bin/bash
# SLURM job for run_hpc.py, with the same variables as hpc/pbs_job.sh. Submit from the repository directory
# (separate the items of STAGES and LADDERS with +, since --export splits on commas):
#     sbatch --export=ALL,STAGES=ceiling+bundle,LADDERS=bh-poincare@L24:L24,CEILING_HOURS=20,OUT_DIR=runs/bh24 hpc/slurm_job.sh
# Several jobs at once from one checkout (e.g. one per node): give each its own OUT_DIR. One ceiling step split
# over n jobs: SHARD=i/n and a SHARD_DIR all jobs can reach, then one job with SHARD_DIR and no SHARD assembles it.
# hpc/README.md has complete examples. Edit the resource lines (or override them on the sbatch command line).
#SBATCH --job-name=qchaos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH --time=48:00:00
#SBATCH --output=qchaos_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export QPD_CORES="${SLURM_CPUS_PER_TASK:-16}"
# SLURM exports the memory it granted (SLURM_MEM_PER_NODE, MB), which qpd.resources reads; QPD_MEM_GB, if set, is
# used as well (the smaller wins)
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID:-$$}"
[ "${GPU:-0}" = 1 ] || export CUDA_VISIBLE_DEVICES=""
PY="${PY:-python}"
STAGES="${STAGES:-paper,kr,lyapunov,bh,bhinit,plots,summary,bundle}"   # the test suite runs first, below
STAGES="${STAGES//+/,}"
LADDERS="${LADDERS:-}"
LADDERS="${LADDERS//+/,}"
EXTRA=()
[ -n "$LADDERS" ] && EXTRA+=(--ladders "$LADDERS")
[ -n "${CEILING_HOURS:-}" ] && EXTRA+=(--ceiling-hours "$CEILING_HOURS")
[ -n "${OUT_DIR:-}" ] && EXTRA+=(--out-dir "$OUT_DIR")
[ -n "${SHARD:-}" ] && EXTRA+=(--shard "$SHARD")
[ -n "${SHARD_DIR:-}" ] && EXTRA+=(--shard-dir "$SHARD_DIR")
LOGS="${OUT_DIR:-.}/logs"

echo "host $(hostname)  cores $QPD_CORES  mem ${SLURM_MEM_PER_NODE:-?} MB  gpu ${GPU:-0}  stages $STAGES ${EXTRA[*]+${EXTRA[*]}}"
mkdir -p "$LOGS"
{ echo "$(hostname)  granted ${SLURM_MEM_PER_NODE:-?} MB  node clock $(date -u '+%Y-%m-%d %H:%M UTC')"
  grep -E '^(MemTotal|MemAvailable):' /proc/meminfo; } > "$LOGS/node_memory.txt"
"$PY" -m pytest -q tests/ -p no:cacheprovider
"$PY" run_hpc.py --stages "$STAGES" --workers "$QPD_CORES" --resume ${EXTRA[@]+"${EXTRA[@]}"}
