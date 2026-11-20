#!/usr/bin/env python3
"""Gather the outputs of several `run_hpc.py --out-dir` jobs (e.g. one per node) into one directory, so that the
figures, the summary, the bundle and the checks cover all of them:

    python hpc/merge_runs.py runs/node1 runs/node2 runs/node3 --into runs/all
    python run_hpc.py --stages plots,summary,bundle --out-dir runs/all
    python hpc/check_ceiling.py runs/all

* results/, paper_results/ and ceiling/ are copied file by file. A file that two jobs both wrote must be identical
  in both; otherwise nothing is written and every conflict is listed (decide which run to keep, then merge again
  without the other).
* logs/ceiling.jsonl rows are appended to the merged table, each with the job folder it came from. Rows of the
  parts of a split step (--shard i/n) go to logs/ceiling_parts.jsonl instead: the step's result is the row of the
  job that assembled it.
* Each job's whole logs/ folder is copied to logs/jobs/<folder name>/ (run logs, manifests, node_memory.txt).

The merged directory must not exist yet, so that nothing is mixed with older results.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import shutil
import sys
from pathlib import Path

DATA = ("results", "paper_results", "ceiling")


def plan(sources: list[Path]) -> tuple[dict[Path, Path], list[str]]:
    """Destination (relative) -> source file for every data file, and the list of conflicts."""
    chosen: dict[Path, Path] = {}
    conflicts = []
    for src in sources:
        for sub in DATA:
            folder = src / sub
            if not folder.is_dir():
                continue
            for f in sorted(p for p in folder.rglob("*") if p.is_file()):
                rel = f.relative_to(src)
                if rel in chosen:
                    if not filecmp.cmp(chosen[rel], f, shallow=False):
                        conflicts.append(f"{rel}: {chosen[rel].parent.parent} and {src} differ")
                    continue
                chosen[rel] = f
    return chosen, conflicts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", type=Path, help="run_hpc.py --out-dir folders")
    ap.add_argument("--into", type=Path, required=True, help="merged folder (must not exist)")
    a = ap.parse_args()
    sources = [s.resolve() for s in a.sources]
    names = [s.name for s in sources]
    if len(set(names)) != len(names):
        sys.exit("the job folders must have different names (they become logs/jobs/<name>)")
    for s in sources:
        if not s.is_dir():
            sys.exit(f"{s}: not a folder")
    if a.into.exists():
        sys.exit(f"{a.into} exists: choose a new folder")
    chosen, conflicts = plan(sources)
    if conflicts:
        print("Conflicting files (nothing written):\n  " + "\n  ".join(conflicts))
        return 1
    into = a.into.resolve()
    for rel, f in chosen.items():
        (into / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, into / rel)
    (into / "logs" / "jobs").mkdir(parents=True)
    rows, part_rows = [], []
    for s in sources:
        if (s / "logs").is_dir():
            shutil.copytree(s / "logs", into / "logs" / "jobs" / s.name)
        table = s / "logs" / "ceiling.jsonl"
        if table.exists():
            for line in table.read_text().splitlines():
                if line.strip():
                    row = {**json.loads(line), "job": s.name}
                    (part_rows if "/" in str(row.get("shard", "")) else rows).append(row)
    for name, rs in (("ceiling.jsonl", rows), ("ceiling_parts.jsonl", part_rows)):
        if rs:
            (into / "logs" / name).write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    print(f"merged {len(chosen)} result files and {len(rows)} ceiling rows ({len(part_rows)} part rows) from "
          f"{len(sources)} jobs into {into}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
