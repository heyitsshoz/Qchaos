#!/bin/bash
# PBS job for run_hpc.py. Submit from the repository directory (qsub -v splits on commas, so separate the
# items of STAGES and LADDERS with +):
#     qsub -v STAGES=ceiling+bundle,LADDERS=bh-poincare+bh-poincare-sliced,CEILING_HOURS=8 hpc/pbs_job.sh
# Several jobs at once from one checkout (e.g. one per node): give each its own OUT_DIR. One ceiling step split
# over n jobs: SHARD=i/n and a SHARD_DIR all jobs can reach, then one job with SHARD_DIR and no SHARD assembles it.
# hpc/README.md has complete examples.
# Edit the resource line to what the node has free (pbsnodes -a; qstat -Q for queue names: add -q <queue>).
#PBS -N qchaos
#PBS -l select=1:ncpus=16:mem=220gb
#PBS -l walltime=48:00:00
#PBS -j oe

set -euo pipefail
cd "${PBS_O_WORKDIR:-$(pwd)}"
NC="${NCPUS:-${PBS_NUM_PPN:-16}}"                 # PBS Pro: NCPUS, Torque: PBS_NUM_PPN; else the value above
export QPD_CORES="$NC" QPD_MEM_GB="${QPD_MEM_GB:-220}"
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${PBS_JOBID:-$$}"
# CPU job: hide the node's GPU, which this job did not request and no CPU run uses (tests/test_gpu.py then skips).
# Pass GPU=1 to keep it visible, e.g. for --backend cupy on a job that requested a GPU.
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

echo "host $(hostname)  cores $QPD_CORES  mem ${QPD_MEM_GB} GB  gpu ${GPU:-0}  stages $STAGES ${EXTRA[*]+${EXTRA[*]}}"
# The node's free memory, written at the start so that it can be checked while the job runs: processes of other
# jobs can hold memory that PBS does not account for.
mkdir -p "$LOGS"
{ echo "$(hostname)  requested ${QPD_MEM_GB} GB  node clock $(date -u '+%Y-%m-%d %H:%M UTC')"
  grep -E '^(MemTotal|MemAvailable):' /proc/meminfo; } > "$LOGS/node_memory.txt"
"$PY" -m pytest -q tests/ -p no:cacheprovider
"$PY" run_hpc.py --stages "$STAGES" --workers "$QPD_CORES" --resume ${EXTRA[@]+"${EXTRA[@]}"}
