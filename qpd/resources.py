"""qpd.resources: memory available to this job, and a check that refuses steps that cannot fit.

A step runs if its estimated peak memory fits; otherwise it stops with a message naming the step, the estimate and
the available memory. No approximate method is substituted automatically.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def _cgroup_limit() -> float:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            text = Path(path).read_text().strip()
            if text and text != "max":
                return float(text)
        except OSError:
            pass
    return float("inf")


SCHEDULER_CORES = ("QPD_CORES", "NCPUS", "PBS_NCPUS", "PBS_NUM_PPN", "SLURM_CPUS_PER_TASK")


def scheduled_cores() -> int | None:
    """Cores allocated to this job: QPD_CORES, else the scheduler's number (PBS Pro NCPUS / PBS_NCPUS, Torque
    PBS_NUM_PPN, SLURM SLURM_CPUS_PER_TASK); None outside a job."""
    for var in SCHEDULER_CORES:
        value = os.environ.get(var, "")
        if value.isdigit() and int(value) > 0:
            return int(value)
    return None


def available_cores() -> int:
    """scheduled_cores(), else the CPU affinity mask. A PBS job without cpusets sees every core of the node in its
    affinity mask, so the scheduler's number comes first."""
    n = scheduled_cores()
    if n:
        return n
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def available_bytes(xp=np) -> float:
    """Free memory: GPU memory for xp = cupy; otherwise the smallest of MemAvailable, the cgroup limit, SLURM's
    per-node allocation (SLURM_MEM_PER_NODE, MB) and QPD_MEM_GB (set it to the memory a PBS job requested: PBS
    exports no such variable, and on nodes shared with other jobs MemAvailable counts their free memory too)."""
    if xp is not np:
        free, _total = xp.cuda.Device().mem_info
        return float(free)
    avail = float("inf")
    explicit = os.environ.get("QPD_MEM_GB", "")
    try:
        if explicit:
            avail = float(explicit) * 2 ** 30
    except ValueError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = min(avail, float(line.split()[1]) * 1024.0)
    except OSError:
        pass
    slurm = os.environ.get("SLURM_MEM_PER_NODE")
    if slurm and slurm.isdigit():
        avail = min(avail, float(slurm) * 2 ** 20)
    return min(avail, _cgroup_limit())


def require(bytes_needed: float, what: str, xp=np, fraction: float = 0.85) -> None:
    """Raise MemoryError unless bytes_needed fits in `fraction` of the available memory."""
    avail = available_bytes(xp)
    if bytes_needed > fraction * avail:
        where = "GPU" if xp is not np else "RAM"
        raise MemoryError(f"{what} needs about {bytes_needed / 2 ** 30:.1f} GiB of {where}, but only "
                          f"{avail / 2 ** 30:.1f} GiB is available (limit {fraction:.0%}); use a larger node or a "
                          f"smaller size")
