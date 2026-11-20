#!/usr/bin/env python3
"""Sanity checks on the ceiling stage outputs (run in the repository after the ceiling jobs):

    python hpc/check_ceiling.py [repo_dir ...]

For every ladder: the largest size that ran, its time and peak memory, and the first failure. Then, per step:
  - every certified W1 interval (lower <= value <= upper) and its largest relative width, whatever the field
    names (value_lower, value_lower_L36, kr-poincare's chaos_measure with physical_dist_lower, kr-lyapunov's
    per-pair lists);
  - the eigenvector error bound of every infinite-time value against the value itself (each record's own bound;
    outputs that record one bound per kr-poincare run or per spin-chain defect strength use that one), with
    the eigensolver route and pairing radius;
  - bh-poincare dense vs sliced at the sizes both ran with the same tau: the chaos measures must agree within the
    reported eigenvector error bounds (in practice to about 1e-10).
Exit code 1 if an interval or a dense-sliced comparison fails; large eigenvector bounds are reported, not failed.
"""

import json
import math
import sys
from pathlib import Path


def rows(repo: Path):
    table = repo / "logs" / "ceiling.jsonl"
    return [json.loads(l) for l in table.read_text().splitlines() if l.strip()] if table.exists() else []


def has_result(row: dict) -> bool:
    """A finished step with a result file (the parts of a split step, --shard i/n, have none)."""
    return row["status"] == "ok" and "/" not in str(row.get("shard", ""))


def load(repo: Path, name: str):
    """(metadata, records) of a ladder step's output; ({}, []) when it has none."""
    p = repo / "ceiling" / f"{name}.json"
    if not p.exists():
        return {}, []
    data = json.loads(p.read_text())
    return data.get("metadata", {}), [r for r in data.get("records", []) if isinstance(r, dict)]


def intervals(rec: dict):
    """(value, lower, upper) of every certified interval in a record: value_lower / value_upper, also with a suffix
    (physical_dist_lower_L36), and kr-poincare's chaos_measure certified as physical_dist_lower / _upper."""
    for key, lo in rec.items():
        if "_lower" not in key:
            continue
        hi = rec.get(key.replace("_lower", "_upper"))
        name = key.replace("_lower", "")
        v = rec.get(name)
        if v is None and name == "physical_dist":
            v = rec.get("chaos_measure")
        if None not in (v, lo, hi):
            yield v, lo, hi


def list_intervals(entry: dict):
    """The same for list-valued fields (kr-lyapunov's per_pair: quantum_dist with quantum_dist_lower / _upper)."""
    for key, lo in entry.items():
        if "_lower" in key and isinstance(lo, list):
            v, hi = entry.get(key.replace("_lower", "")), entry.get(key.replace("_lower", "_upper"))
            if isinstance(v, list) and isinstance(hi, list):
                yield from zip(v, lo, hi)


def eigvec_bound(meta: dict, rec: dict):
    """(value, eigenvector W1 bound) of an infinite-time record: its own bound where recorded, else the run's
    (kr-poincare outputs with one bound per run) or the run's for its defect strength (spin-chain outputs with one
    bound per defect strength); None for other records."""
    if rec.get("chaos_measure") is not None:
        b = rec.get("eigvec_w1_error_bound", meta.get("eigvec_w1_error_bound"))
        return (rec["chaos_measure"], b) if b is not None else None
    eig = meta.get("eigen", {}).get(f"eps{rec.get('defect_epsilon')}")
    if eig and rec.get("chaos_measure_w1") is not None:      # its own bound, else the run's
        return rec["chaos_measure_w1"], rec.get("eigvec_w1_error_bound", eig["eigvec_w1_error_bound"])
    return None


def solver_note(meta: dict) -> str:
    """Eigensolver route(s) and pairing radius of an infinite-time step, as the run recorded them."""
    parts = [meta[k] for k in ("eigensolver",) if isinstance(meta.get(k), str)]
    parts += sorted({v["eigensolver"] for v in meta.get("eigen", {}).values() if "eigensolver" in v})
    radius = meta.get("pairing_radius")
    radii = list(radius.values()) if isinstance(radius, dict) else [radius] if radius is not None else []
    radii += [v["pairing_radius"] for v in meta.get("eigen", {}).values() if "pairing_radius" in v]
    # tau and the merges it caused: a large radius (MRRR) widens tau, which changes what is averaged
    taus = ([meta["tau"]] if "tau" in meta else []) + [v["tau"] for v in meta.get("eigen", {}).values() if "tau" in v]
    merged = [meta[k] for k in ("merged_groups", "merged_within_block_groups") if k in meta]
    merged += [v["merged_groups"] for v in meta.get("eigen", {}).values() if "merged_groups" in v]
    return "; ".join(parts) + (f"; pairing radius <= {max(radii):.1e}" if radii else "") \
        + (f"; tau {' / '.join(f'{t:.1e}' for t in taus)}" if taus else "") \
        + (f"; merged groups {' / '.join(str(m) for m in merged)}" if merged else "")


def main() -> int:
    repos = [Path(a) for a in sys.argv[1:]] or [Path(__file__).resolve().parent.parent]
    bad = 0
    for repo in repos:
        rs = rows(repo)
        print(f"== {repo}  ({len(rs)} ladder steps)")
        for ladder in dict.fromkeys(r["ladder"] for r in rs):
            mine = [r for r in rs if r["ladder"] == ladder]
            ok = [r for r in mine if r["status"] == "ok"]
            fail = [r for r in mine if r["status"] != "ok"]
            last = ok[-1] if ok else None
            print(f"  {ladder:20s} largest ok {last['step'] if last else '-':>8s}"
                  f" {str(last['seconds']) + ' s' if last else '':>10s} {str(last['peak_gb']) + ' GiB' if last else '':>10s}"
                  f"   first failure: {fail[0]['step'] + ' ' + fail[0]['status'] if fail else 'none'}")
        dense = {r["step"] for r in rs if r["ladder"] == "bh-poincare" and has_result(r)}
        sliced = {r["step"] for r in rs if r["ladder"] == "bh-poincare-sliced" and has_result(r)}
        for step in sorted(dense & sliced, key=lambda s: int(s[1:])):
            bad += not compare_dense_sliced(step, repo, repo)
        for r in rs:
            if r["status"] != "ok":
                continue
            name = f"{r['ladder']} {r['step']}"
            if "/" in str(r.get("shard", "")):          # a part of a split step writes no result file
                print(f"  {name}: part {r['shard']} of a split step (its result is checked in the job that "
                      f"assembled it)")
                continue
            meta, recs = load(repo, f"{r['ladder']}_{r['step']}")
            checked = [t for rec in recs for t in intervals(rec)]
            checked += [t for entry in meta.get("per_pair", []) for t in list_intervals(entry)]
            # [lo, hi] is the certificate (qpd.transport). The value is the cost of the solver's plan, whose
            # marginals are exact only up to rounding, so it may sit outside [lo, hi] by up to the repair cost that
            # hi includes: allow the interval's own width
            failed = [(v, lo, hi) for v, lo, hi in checked
                      if lo > hi or not (lo - (hi - lo) - 1e-15 <= v <= hi + (hi - lo) + 1e-15)
                      or hi - lo > 1e-8 * max(1.0, abs(v))]
            bad += len(failed)
            for v, lo, hi in failed[:5]:
                print(f"  {name}: interval check failed: {lo} <= {v} <= {hi}")
            width = max(((hi - lo) / abs(v) for v, lo, hi in checked if v), default=0.0)
            line = f"  {name}: {len(checked)} certified intervals, widest {width:.1e} of its value"
            pairs = [p for p in (eigvec_bound(meta, rec) for rec in recs) if p]
            if pairs:
                rel = sorted(bd / v for v, bd in pairs if v > 0)
                worst = rel[-1]
                big = sum(bd > 1e-3 * v for v, bd in pairs)
                line += (f"; eigenvector W1 bound <= {max(bd for _, bd in pairs):.1e}, at most {worst:.2%} of a value "
                         f"(median {rel[len(rel) // 2]:.2%})"
                         + (f" (above 0.1% for {big} of {len(pairs)} values: report it)" if big else ""))
                # dense runs also record the Cauchy-Schwarz form of the bound, where available
                cs = [rec["eigvec_w1_error_bound_cauchy_schwarz"] / rec["eigvec_w1_error_bound"] for rec in recs
                      if rec.get("eigvec_w1_error_bound_cauchy_schwarz") and rec.get("eigvec_w1_error_bound")]
                if cs:
                    cs.sort()
                    line += (f"\n      population-weighted bound: smaller than the Cauchy-Schwarz form by x{cs[0]:.1f} "
                             f"(median x{cs[len(cs) // 2]:.1f})")
                line += f"\n      {solver_note(meta)}"
            prop = meta.get("propagation")
            if isinstance(prop, dict) and checked:
                parts = prop.values() if all(isinstance(v, dict) for v in prop.values()) else [prop]   # per L
                effect = max(p.get("w1_effect_estimate", 0.0) for p in parts)
                trunc = max((p.get("truncation_w1_bound_final", 0.0) for p in parts), default=0.0)
                smallest = min(abs(v) for v, _, _ in checked if v) if any(v for v, _, _ in checked) else 0.0
                line += (f"\n      dynamics: round-trip rounding moves W1 by about {effect:.1e} or less"
                         + (f", truncation by at most {trunc:.1e}" if trunc else "")
                         + (f" ({(effect + trunc) / smallest:.1e} of the smallest distance)" if smallest else ""))
            angles = meta.get("split_angles")
            if angles:
                line += "\n      split angles: " + "; ".join(
                    f"{a['block']} {a['max_residual']:.1e} ({'accepted' if a['accepted'] else 'rejected'})" for a in angles)
            print(line)
    if len(repos) > 1:              # dense and sliced runs of the same L made in different job folders
        dense = {r["step"]: repo for repo in repos for r in rows(repo)
                 if r["ladder"] == "bh-poincare" and has_result(r)}
        sliced = {r["step"]: repo for repo in repos for r in rows(repo)
                  if r["ladder"] == "bh-poincare-sliced" and has_result(r)}
        for step in sorted(set(dense) & set(sliced), key=lambda s: int(s[1:])):
            if dense[step] != sliced[step]:
                print(f"== dense {dense[step]} vs sliced {sliced[step]}")
                bad += not compare_dense_sliced(step, dense[step], sliced[step])
    print("all checks passed" if not bad else f"{bad} checks FAILED")
    return 1 if bad else 0


def compare_dense_sliced(step: str, dense_repo: Path, sliced_repo: Path) -> bool:
    """bh-poincare dense and sliced at one L with the same tau: every chaos measure must agree within the two
    runs' eigenvector error bounds added. Prints one line; False on a mismatch."""
    (ma, a), (mb, b) = load(dense_repo, f"bh-poincare_{step}"), load(sliced_repo, f"bh-poincare-sliced_{step}")
    if not math.isclose(ma.get("tau", 0.0), mb.get("tau", 0.0), rel_tol=1e-12):
        print(f"  bh-poincare {step}: dense and sliced used different tau ({ma.get('tau')}, {mb.get('tau')}): "
              f"not compared (report it)")
        return True
    va = [r["chaos_measure"] for r in a if r["allowed"]]
    vb = [r["chaos_measure"] for r in b if r["allowed"]]
    bound = max(r["eigvec_w1_error_bound"] for r in a if r["allowed"]) + \
        max(r["eigvec_w1_error_bound"] for r in b if r["allowed"])
    diff = max(abs(x - y) for x, y in zip(va, vb)) if len(va) == len(vb) else float("inf")
    good = diff <= bound + 1e-12
    print(f"  bh-poincare {step}: dense vs sliced max |diff| {diff:.2e} (allowed {bound:.2e}) "
          f"{'OK' if good else 'MISMATCH'}")
    return good


if __name__ == "__main__":
    sys.exit(main())
