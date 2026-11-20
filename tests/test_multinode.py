"""Runs split over several jobs (e.g. one per node): --shard i/n --shard-dir DIR, then --shard-dir DIR alone.

The assembled result must equal a single job's (to rounding: BLAS may block the smaller part products
differently), and assembly must refuse an incomplete set of parts, parts made with other settings, and parts made
by other code."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from qpd.longtime import long_time_cells_sliced
from test_longtime import _setup

ROOT = Path(__file__).resolve().parent.parent
RUN = [sys.executable, str(ROOT / "quantum_physical_distance.py")]


def _run(args, cwd, check=True):
    return subprocess.run(RUN + args, cwd=cwd, capture_output=True, text=True, check=check)


def test_sliced_intervals_split_into_parts_equal_one_job():
    H, occ, scan, env, cell_fn, blocks = _setup(8)
    n_cells = cell_fn(scan[:, :1]).shape[0]
    kw = dict(smooth_span=40, per_interval=300, workers=1, dense_below=40)
    one = long_time_cells_sliced(blocks, cell_fn, n_cells, scan, env, **kw)
    parts = [long_time_cells_sliced(blocks, cell_fn, n_cells, scan, env, shard=(i, 2), **kw) for i in range(2)]
    assert one["intervals"] >= 3 and [len(p["results"]) for p in parts] == [2, 1]
    both = long_time_cells_sliced(blocks, cell_fn, n_cells, scan, env, parts=parts, **kw)
    assert np.allclose(both["p_inf"], one["p_inf"], rtol=1e-12, atol=1e-15)
    assert np.allclose(both["p_erg"], one["p_erg"], rtol=1e-12, atol=1e-15)
    for key in ("eps_scan_states", "eps_erg", "tau", "S", "theta", "merged_groups"):
        assert np.allclose(both[key], one[key], rtol=1e-12, atol=0)
    with pytest.raises(RuntimeError, match="expected each"):                 # a part missing
        long_time_cells_sliced(blocks, cell_fn, n_cells, scan, env, parts=parts[:1], **kw)
    with pytest.raises(RuntimeError, match="expected each"):                 # a part given twice
        long_time_cells_sliced(blocks, cell_fn, n_cells, scan, env, parts=parts + parts[:1], **kw)
    with pytest.raises(RuntimeError, match="different settings"):            # planned with another span
        long_time_cells_sliced(blocks, cell_fn, n_cells, scan, env, parts=parts, **{**kw, "smooth_span": 30})
    with pytest.raises(RuntimeError, match="different scan"):                # other states (reordered)
        long_time_cells_sliced(blocks, cell_fn, n_cells, scan[:, ::-1], env, parts=parts, **kw)
    # a global phase changes no distribution, and is accepted
    phased = long_time_cells_sliced(blocks, cell_fn, n_cells, scan * np.exp(0.3j), env, parts=parts, **kw)
    assert np.allclose(phased["p_inf"], one["p_inf"], rtol=1e-12, atol=1e-15)


def _records(path):
    return json.loads(Path(path).read_text())


def test_kr_poincare_split_over_jobs_equals_one_job(tmp_path):
    base = ["--mode", "kr-poincare", "--m", "10", "--k", "0.9", "--workers", "1"]
    _run(base + ["--output-json", str(tmp_path / "one.json")], tmp_path)
    shards = tmp_path / "parts"
    for i in range(3):
        r = _run(base + ["--shard", f"{i}/3", "--shard-dir", str(shards), "--output-json", str(tmp_path / "x.json")],
                 tmp_path)
        assert "saved" in r.stdout
    assert not (tmp_path / "x.json").exists()                     # a part writes no result file
    _run(base + ["--shard-dir", str(shards), "--output-json", str(tmp_path / "both.json")], tmp_path)
    one, both = _records(tmp_path / "one.json"), _records(tmp_path / "both.json")
    a, b = one["records"], both["records"]
    assert [(r["ix"], r["ip"]) for r in a] == [(r["ix"], r["ip"]) for r in b] and len(a) == 100
    for ra, rb in zip(a, b):
        assert abs(ra["chaos_measure"] - rb["chaos_measure"]) <= 1e-12
        assert abs(ra["eigvec_w1_error_bound"] - rb["eigvec_w1_error_bound"]) <= 1e-12 * ra["eigvec_w1_error_bound"]
        assert rb["physical_dist_lower"] <= rb["physical_dist_upper"]
    meta = both["metadata"]
    assert meta["assembled_from_parts"] == 3 and len(meta["parts"]) == 3
    assert meta["eigvec_w1_error_bound"] == max(r["eigvec_w1_error_bound"] for r in b)
    assert [s["part"] for s in meta["split_angles"]] == [0, 0, 1, 1, 2, 2]
    # refusals: a missing part, and a part made with other settings
    (shards / "part_2_of_3.json").rename(tmp_path / "keep.json")
    r = _run(base + ["--shard-dir", str(shards), "--output-json", str(tmp_path / "bad.json")], tmp_path, check=False)
    assert r.returncode != 0 and "every part" in r.stderr
    _run(["--mode", "kr-poincare", "--m", "10", "--k", "0.8", "--workers", "1", "--shard", "2/3", "--shard-dir",
          str(shards)], tmp_path)
    r = _run(base + ["--shard-dir", str(shards), "--output-json", str(tmp_path / "bad.json")], tmp_path, check=False)
    assert r.returncode != 0 and "different settings" in r.stderr
    assert not (tmp_path / "bad.json").exists()


def test_kr_poincare_assembly_refuses_parts_made_by_other_code(tmp_path):
    base = ["--mode", "kr-poincare", "--m", "8", "--k", "0.9", "--workers", "1"]
    shards = tmp_path / "parts"
    for i in range(2):
        _run(base + ["--shard", f"{i}/2", "--shard-dir", str(shards)], tmp_path)
    part = shards / "part_1_of_2.json"
    data = json.loads(part.read_text())
    data["code"]["code_sha256"] = "0" * 64
    part.write_text(json.dumps(data))
    r = _run(base + ["--shard-dir", str(shards), "--output-json", str(tmp_path / "bad.json")], tmp_path, check=False)
    assert r.returncode != 0 and "different code" in r.stderr


def test_bh_poincare_sliced_split_over_jobs_equals_one_job(tmp_path):
    base = ["--mode", "bh-poincare", "--L", "8", "--bh-grid", "5", "--erg-smooth", "14", "--eigensolver", "sliced",
            "--slice-size", "300", "--workers", "1"]
    _run(base + ["--output-json", str(tmp_path / "one.json")], tmp_path)
    shards = tmp_path / "parts"
    for i in range(2):
        _run(base + ["--shard", f"{i}/2", "--shard-dir", str(shards)], tmp_path)
    _run(base + ["--shard-dir", str(shards), "--output-json", str(tmp_path / "both.json")], tmp_path)
    one, both = _records(tmp_path / "one.json"), _records(tmp_path / "both.json")
    pairs = [(x, y) for x, y in zip(one["records"], both["records"]) if x["allowed"]]
    assert len(pairs) > 5 and all(y["allowed"] for _, y in pairs)
    for x, y in pairs:
        assert abs(x["chaos_measure"] - y["chaos_measure"]) <= 1e-12
        assert abs(x["eigvec_w1_error_bound"] - y["eigvec_w1_error_bound"]) <= 1e-9 * x["eigvec_w1_error_bound"]
    assert one["metadata"]["tau"] == both["metadata"]["tau"]
    assert "solved in 2 parts" in both["metadata"]["eigensolver"] and len(both["metadata"]["parts"]) == 2
    r = _run(["--mode", "bh-poincare", "--L", "8", "--shard", "0/2", "--shard-dir", str(shards)], tmp_path,
             check=False)
    assert r.returncode != 0 and "--eigensolver sliced" in r.stderr


def test_run_hpc_out_dirs_split_steps_merge_and_check(tmp_path):
    """The multi-node workflow of hpc/README.md at the --quick sizes: two part jobs and an assembling job per split
    ladder step, each in its own --out-dir, a separate job with ordinary stages, then hpc/merge_runs.py and
    hpc/check_ceiling.py over the merged folder."""
    hpc = [sys.executable, str(ROOT / "run_hpc.py"), "--quick", "--workers", "1"]
    snapshot = lambda: sorted((str(p), p.stat().st_mtime_ns) for p in (ROOT / "quick_check").rglob("*")) \
        if (ROOT / "quick_check").exists() else []
    before = snapshot()
    shared = tmp_path / "shared"
    steps = "kr-poincare@m8:m8,bh-poincare-sliced@L7:L7"
    for i in range(2):
        subprocess.run(hpc + ["--stages", "ceiling", "--ladders", steps, "--shard", f"{i}/2", "--shard-dir",
                              str(shared), "--out-dir", str(tmp_path / f"part{i}")], check=True, capture_output=True)
    subprocess.run(hpc + ["--stages", "ceiling", "--ladders", steps, "--shard-dir", str(shared), "--out-dir",
                          str(tmp_path / "assemble")], check=True, capture_output=True)
    subprocess.run(hpc + ["--stages", "bhinit", "--out-dir", str(tmp_path / "other")], check=True,
                   capture_output=True)
    for name in ("part0", "part1"):                      # parts write no result file
        assert not list((tmp_path / name / "ceiling").glob("*.json"))
    assert (tmp_path / "other" / "results" / "bh_initial_regular.json").exists()
    assert snapshot() == before                          # --out-dir leaves the repository's own folders alone
    merged = tmp_path / "all"
    r = subprocess.run([sys.executable, str(ROOT / "hpc" / "merge_runs.py"), *(str(tmp_path / n) for n in
                        ("part0", "part1", "assemble", "other")), "--into", str(merged)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [json.loads(l) for l in (merged / "logs" / "ceiling.jsonl").read_text().splitlines()]
    parts = [json.loads(l) for l in (merged / "logs" / "ceiling_parts.jsonl").read_text().splitlines()]
    assert sorted((x["ladder"], x["shard"]) for x in rows) == [("bh-poincare-sliced", "assembled"),
                                                                ("kr-poincare", "assembled")]
    assert len(parts) == 4 and all(x["status"] == "ok" for x in rows + parts)
    assert (merged / "results" / "bh_initial_regular.json").exists()
    chk = subprocess.run([sys.executable, str(ROOT / "hpc" / "check_ceiling.py"), str(merged)], capture_output=True,
                         text=True)
    assert chk.returncode == 0 and "all checks passed" in chk.stdout, chk.stdout
    meta = json.loads((merged / "ceiling" / "kr-poincare_m8.json").read_text())["metadata"]
    assert meta["assembled_from_parts"] == 2
    # a conflicting file in two jobs stops the merge
    (tmp_path / "other" / "ceiling").mkdir(exist_ok=True)
    (tmp_path / "other" / "ceiling" / "kr-poincare_m8.json").write_text("{}")
    r = subprocess.run([sys.executable, str(ROOT / "hpc" / "merge_runs.py"), str(tmp_path / "assemble"),
                        str(tmp_path / "other"), "--into", str(tmp_path / "all2")], capture_output=True, text=True)
    assert r.returncode == 1 and "differ" in r.stdout and not (tmp_path / "all2").exists()
