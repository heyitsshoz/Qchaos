#!/usr/bin/env python3
"""Figures of the reproduction and extension of PRE 103, 042209.

Every figure is drawn from the result files written by quantum_physical_distance.py.
A figure is skipped when its input file does not exist.

Modes:
  --mode main (default): figures/ from results/
      kr_pair_growth_m192.png    : one packet pair at m=192, quantum vs classical distance (single pair)
      kr_pair_growth_m96.png     : one chaotic and one regular pair at m=96
      kr_exact_vs_sinkhorn.png   : exact W1 vs certified Sinkhorn interval at m=96
      bh_scaling_L12.png         : Bose-Hubbard regular trajectory up to L=12
      bh_initial_scaling.png     : exact t=0 distance vs L (up to L=30) against the classical separation
      kr_lyapunov_ensemble.png   : ensemble growth curves and fitted rates vs m (kr-lyapunov)

  --mode paper: paper_reproduction/plots/ from paper_reproduction/results/
      figN_*.png                     : following the paper's text
      figN_*_paper_conventions.png   : with the authors' code conventions, published values overlaid
      fig8_level_spacing.png         : XXZ level-spacing statistics

  --mode all: both.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
PAPER_DATA = REPO_ROOT / "paper_reproduction" / "paper_figure_data.json"


def load_csv_records(csv_path: Path) -> list[dict[str, Any]]:
    """Loads CSV rows as dicts with numeric conversion; returns [] if the file does not exist."""
    if not csv_path.exists():
        return []
    records = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except (ValueError, TypeError):
                    parsed[k] = v
            records.append(parsed)
    return records


def load_run(stem: Path) -> Tuple[dict[str, Any], list[dict[str, Any]]]:
    """(metadata, records) from stem.json, falling back to stem.csv (no metadata). ({}, []) if neither exists.
    Stems contain dots (K1.5), so extensions are appended rather than set with Path.with_suffix."""
    json_path = stem.parent / f"{stem.name}.json"
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("metadata", {}), data.get("records", [])
    return {}, load_csv_records(stem.parent / f"{stem.name}.csv")


def load_paper_data() -> dict[str, Any]:
    if not PAPER_DATA.exists():
        return {}
    with open(PAPER_DATA, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(fig: Any, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved: {path}")


def _suffix(paper: bool) -> str:
    return "_paperconv" if paper else ""


# ==============================================================================
# 1. Main-results figures (figures/)
# ==============================================================================

def plot_pair_growth_m192(results_dir: Path, output_dir: Path) -> None:
    """One chaotic packet pair at m=192: quantum physical distance vs classical separation (log scale)."""
    md, recs = load_run(results_dir / "kr_traj_m192_chaotic_K1.5")
    if not recs:
        return
    kicks = np.array([r["kick"] for r in recs])
    dq = np.array([r["physical_dist"] for r in recs])
    dc = np.array([r["classical_dist"] for r in recs])

    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    ax.plot(kicks, dc, "b-o", lw=2.0, markersize=5, label=r"Classical separation")
    ax.plot(kicks, dq, "r-s", lw=2.0, markersize=5, label=rf"Quantum $W_1$, $m=192$ ({md.get('solver', '?')} solver)")
    fit = kicks <= 6
    slope_q = np.polyfit(kicks[fit], np.log(dq[fit]), 1)[0]
    slope_c = np.polyfit(kicks[fit], np.log(dc[fit]), 1)[0]
    ax.text(0.04, 0.95, f"Single pair, log-linear slope over kicks 0-6\n(not a Lyapunov exponent; see kr-lyapunov)\n"
                        f"classical {slope_c:+.4f}   quantum {slope_q:+.4f}",
            transform=ax.transAxes, fontsize=9.5, va="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="gray", alpha=0.9))
    ax.set_yscale("log")
    ax.set_xlabel("Kick $t$", fontsize=12)
    ax.set_ylabel(r"Distance", fontsize=12)
    ax.set_title(r"Single-Pair Distance Growth, $m=192$ ($K=1.5$)", fontsize=13)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=9.5)
    _save(fig, output_dir / "kr_pair_growth_m192.png")


def plot_pair_growth_m96(results_dir: Path, output_dir: Path) -> None:
    """One chaotic pair (log scale) and one regular-island pair (linear scale) at m=96."""
    _, r_ch = load_run(results_dir / "kr_traj_m96_chaotic_K1.5")
    md_reg, r_reg = load_run(results_dir / "kr_traj_m96_regular_K0.3")
    if not r_ch or not r_reg:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    t = [r["kick"] for r in r_ch]
    ax1.semilogy(t, [r["physical_dist"] for r in r_ch], "ro-", lw=2.0, label=r"Quantum $W_1$")
    ax1.semilogy(t, [r["classical_dist"] for r in r_ch], "b^--", lw=1.8, label="Classical separation")
    ax1.set_title(r"Chaotic pair ($K=1.5$, $x_0=4.7$, $p_0=3.0$), $m=96$", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Kick $t$", fontsize=11)
    ax1.set_ylabel("Distance (log scale)", fontsize=11)
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=9.5)

    t = [r["kick"] for r in r_reg]
    ax2.plot(t, [r["physical_dist"] for r in r_reg], "ro-", lw=2.0, label=r"Quantum $W_1$")
    ax2.plot(t, [r["classical_dist"] for r in r_reg], "b^--", lw=1.8, label="Classical separation")
    x0, p0 = md_reg.get("x0", "?"), md_reg.get("p0", "?")
    ax2.set_title(rf"Regular pair ($K=0.3$, $x_0={x0:.3g}$, $p_0={p0:.3g}$), $m=96$" if md_reg else r"Regular pair, $m=96$",
                  fontsize=12, fontweight="bold")
    ax2.set_xlabel("Kick $t$", fontsize=11)
    ax2.set_ylabel("Distance", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9.5)
    _save(fig, output_dir / "kr_pair_growth_m96.png")


def plot_exact_vs_sinkhorn(results_dir: Path, output_dir: Path) -> None:
    """Exact W1 against the certified Sinkhorn interval at m=96, on the kicks present in both files."""
    md_ex, r_ex = load_run(results_dir / "kr_traj_m96_chaotic_K1.5")
    md_sk, r_sk = load_run(results_dir / "kr_traj_m96_chaotic_K1.5_sinkhorn")
    if not r_ex or not r_sk or md_ex.get("solver") != "exact" or md_sk.get("solver") != "sinkhorn":
        return
    sk = {int(r["kick"]): r for r in r_sk}
    common = [r for r in r_ex if int(r["kick"]) in sk]
    k = np.array([int(r["kick"]) for r in common])
    exact = np.array([r["physical_dist"] for r in common])
    mid = np.array([sk[i]["physical_dist"] for i in k])
    lo = np.array([sk[i].get("physical_dist_lower", np.nan) for i in k])
    hi = np.array([sk[i].get("physical_dist_upper", np.nan) for i in k])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    ax1.fill_between(k, lo, hi, color="tab:red", alpha=0.25, label="Sinkhorn certified interval")
    ax1.plot(k, mid, "r--s", lw=1.5, markersize=4, label="Sinkhorn midpoint")
    ax1.plot(k, exact, "k-o", lw=2.0, markersize=5, label=r"Exact $W_1$ (network simplex)")
    ax1.plot(k, [r["classical_dist"] for r in common], "b:", lw=1.5, label="Classical separation")
    ax1.set_title(r"$m=96$, $K=1.5$: Exact vs Certified Sinkhorn", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Kick $t$", fontsize=11)
    ax1.set_ylabel("Physical distance", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=9.5)

    ax2.plot(k, 100 * (mid - exact) / exact, "r-s", label="midpoint error")
    ax2.fill_between(k, 100 * (lo - exact) / exact, 100 * (hi - exact) / exact, color="tab:red", alpha=0.25,
                     label="certified interval (must contain 0)")
    ax2.axhline(0.0, color="k", lw=1.0)
    ax2.set_xlabel("Kick $t$", fontsize=11)
    ax2.set_ylabel("Relative to exact (%)", fontsize=11)
    ax2.set_title("Sinkhorn Error and Certificate", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=9.5)
    _save(fig, output_dir / "kr_exact_vs_sinkhorn.png")


def plot_bh_scaling_L12(results_dir: Path, output_dir: Path) -> None:
    """Bose-Hubbard regular trajectory for L = 6, 9, 12 against the mean-field (classical) distance."""
    rows = load_csv_records(results_dir / "bh_traj_regular.csv")
    if not rows or "physical_dist_L12" not in rows[0]:
        return
    t_vals = np.array([r["c0_t"] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    ax.plot(t_vals, np.array([r["classical_dist"] for r in rows]) * 1e3, "k:", lw=2.0, label="Classical (mean field)")
    for L, style in ((6, "g--"), (9, "m-."), (12, "r-")):
        key = f"physical_dist_L{L}"
        if key in rows[0]:
            ax.plot(t_vals, np.array([r[key] for r in rows]) * 1e3, style, lw=1.8, label=rf"$L = {L}$ ($N={L * L - 1}$)")
    ax.set_xlabel(r"$c_0 t$", fontsize=12)
    ax.set_ylabel(r"Physical distance ($\times 10^{-3}$)", fontsize=12)
    ax.set_title(r"Bose-Hubbard Regular Pair up to $L=12$ (exact $W_1$)", fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=10)
    _save(fig, output_dir / "bh_scaling_L12.png")


def plot_bh_initial_scaling(results_dir: Path, output_dir: Path) -> None:
    """Exact t=0 distance between the Fig. 6 coherent states vs L, relative to the classical separation."""
    runs = [(label, *load_run(results_dir / name)) for label, name in
            (("on the E=0.8 shell", "bh_initial_regular"), (r"$\theta_2 = 0$ (pure $n_1$ shift)", "bh_initial_regular_theta2zero"))]
    runs = [(label, md, recs) for label, md, recs in runs if recs]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    for label, md, recs in runs:
        ax.plot([r["L"] for r in recs], [r["ratio_to_classical"] for r in recs], "o-", lw=1.8, label=label)
    ax.axhline(1.0, color="k", ls="--", lw=1.2, label="classical separation")
    ax.set_xlabel(r"$L$ (Planck cells per axis, $N = L^2 - 1$ bosons)", fontsize=11)
    ax.set_ylabel(r"$W_1(t=0)$ / classical distance", fontsize=11)
    ax.set_title("Bose-Hubbard Initial Distance vs Resolution (exact $W_1$)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=9.5)
    _save(fig, output_dir / "bh_initial_scaling.png")


def plot_kr_lyapunov_ensemble(results_dir: Path, output_dir: Path) -> None:
    """Plots kr-lyapunov results: ensemble-mean log growth for each m and the fitted rates versus m."""
    runs = []
    for path in sorted(results_dir.glob("kr_lyapunov_m*_K*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        runs.append((data["metadata"], data["records"]))
    if not runs:
        return
    runs.sort(key=lambda run: run[0]["m"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    for md, recs in runs:
        t = np.array([r["kick"] for r in recs])
        y = np.array([r["quantum_mean_log_growth"] for r in recs])
        se = np.array([r["quantum_stderr"] for r in recs])
        (line,) = ax1.plot(t, y, "o-", lw=1.8, markersize=4, label=rf"quantum, $m={md['m']}$")
        ax1.fill_between(t, y - se, y + se, color=line.get_color(), alpha=0.2)
    md, recs = runs[-1]
    t = np.array([r["kick"] for r in recs])
    ax1.plot(t, [r["classical_tangent_mean_log_growth"] for r in recs], "k:", lw=2.0, label="classical, tangent map")
    ax1.plot(t, [r["classical_same_separation_mean_log_growth"] for r in recs], "k--", lw=1.5,
             label=rf"classical, same separation ($m={md['m']}$)")
    ax1.set_xlabel("Kick $t$", fontsize=11)
    ax1.set_ylabel(r"$\langle \ln[D(t)/D(0)] \rangle$ over pairs", fontsize=11)
    ax1.set_title(r"Ensemble Distance Growth (exact $W_1$)", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=9)

    fitted = [(md["m"], md["fit"]) for md, _ in runs if md["fit"].get("quantum") is not None]
    if fitted:
        ms = [m for m, _ in fitted]
        ax2.errorbar(ms, [f["quantum"]["slope"] for _, f in fitted], yerr=[f["quantum"]["stderr"] for _, f in fitted],
                     fmt="o-", capsize=4, label=r"$\gamma_Q$ (quantum, exact $W_1$)")
        ax2.errorbar(ms, [f["classical_same_separation"]["slope"] for _, f in fitted],
                     yerr=[f["classical_same_separation"]["stderr"] for _, f in fitted],
                     fmt="s--", capsize=4, label=r"$\gamma_C$ (classical, same pairs and window)")
    lam = runs[-1][0]["fit"]["classical_long_time"]
    ax2.axhspan(lam["mean"] - lam["stderr"], lam["mean"] + lam["stderr"], color="gray", alpha=0.3,
                label=rf"classical long-time $\lambda$ ({lam['kicks']} kicks)")
    ax2.set_xlabel(r"$m$  ($\hbar_{\mathrm{eff}} = 2\pi/m^2$)", fontsize=11)
    ax2.set_ylabel("Fitted growth rate per kick", fontsize=11)
    ax2.set_title("Fitted Rates in the Pre-Saturation Window", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=9)
    _save(fig, output_dir / "kr_lyapunov_ensemble.png")


# ==============================================================================
# 2. Paper reproduction figures (paper_reproduction/plots/)
# ==============================================================================

def plot_fig4_kr_trajectories(results_dir: Path, output_dir: Path, paper: bool = False) -> None:
    """Fig. 4(a-d): classical, physical and expectation distances; published values overlaid with paper=True."""
    configs = [("a", "kr_traj_m30_K0.3", "K = 0.3"), ("b", "kr_traj_m30_K0.9", "K = 0.9"),
               ("c", "kr_traj_m30_K1.5", "K = 1.5"), ("d", "kr_traj_m30_K1.5_T50", "K = 1.5, 50 kicks")]
    ref = load_paper_data().get("fig4", {}) if paper else {}
    runs = [(p, title, *load_run(results_dir / (stem + _suffix(paper)))) for p, stem, title in configs]
    if not any(recs for *_, recs in runs):
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    for ax, (panel, title, md, recs) in zip(axes.flatten(), runs):
        if not recs:
            continue
        n = len(ref[panel]["physical"]) if panel in ref else len(recs)
        recs = [r for r in recs if r["kick"] < n] if panel in ref else recs
        k = [r["kick"] for r in recs]
        ax.plot(k, [r["classical_dist"] for r in recs], "b-", lw=1.8, label="Classical")
        ax.plot(k, [r["physical_dist"] for r in recs], "r-", lw=2.0, label="Physical (exact $W_1$)")
        ax.plot(k, [r["expectation_dist"] for r in recs], "k-", lw=1.2, label="Expectation")
        if panel in ref:
            kk = np.arange(n)
            ax.plot(kk, ref[panel]["physical"], "rx", markersize=6, label="published physical")
            ax.plot(kk, ref[panel]["expectation"], "k+", markersize=7, label="published expectation")
        ax.set_title(f"Fig. 4({panel}): {title}, m = 30" + (" (authors' conventions)" if paper else ""),
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Kick $t$ (paper's axis = t + 1)", fontsize=11)
        ax.set_ylabel("Distance", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.5)
    _save(fig, output_dir / ("fig4_kr_trajectories" + ("_paper_conventions" if paper else "") + ".png"))


def _classical_kr_poincare(K: float, num_pts: int = 16, steps: int = 250) -> Tuple[np.ndarray, np.ndarray]:
    """Standard-map orbits for the classical Poincare panels."""
    q_vals, p_vals = [], []
    for p0 in np.linspace(0.05, 2 * math.pi - 0.05, num_pts):
        for q0 in np.linspace(0.05, 2 * math.pi - 0.05, num_pts):
            q, p = q0, p0
            for _ in range(steps):
                p = (p + K * math.sin(q)) % (2.0 * math.pi)
                q = (q + p) % (2.0 * math.pi)
                q_vals.append(q / (2.0 * math.pi))
                p_vals.append(p / (2.0 * math.pi))
    return np.array(q_vals), np.array(p_vals)


def _grid_from_records(recs: list[dict[str, Any]], key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ix = np.array([int(r["ix"]) for r in recs])
    ip = np.array([int(r["ip"]) for r in recs])
    Z = np.full((ix.max() + 1, ip.max() + 1), np.nan)
    Q = np.zeros_like(Z)
    P = np.zeros_like(Z)
    for r, i, j in zip(recs, ix, ip):
        Z[i, j], Q[i, j], P[i, j] = r[key], r["q_over_2pi"], r["p_over_2pi"]
    return Q, P, Z


def plot_fig5_kr_poincare(results_dir: Path, output_dir: Path, paper: bool = False) -> None:
    """Fig. 5: classical sections (a, c) and quantum chaos measure maps (b, d) for K = 0.9 and 1.5."""
    runs = {K: load_run(results_dir / f"kr_poincare_m30_K{K}{_suffix(paper)}") for K in (0.9, 1.5)}
    if not any(recs for _, recs in runs.values()):
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)
    for row, (K, (md, recs)) in enumerate(runs.items()):
        qc, pc = _classical_kr_poincare(K)
        axes[row, 0].scatter(qc, pc, s=0.25, c="black", alpha=0.5, rasterized=True)
        axes[row, 0].set_title(f"Fig. 5({'ac'[row]}): Classical Map (K = {K})", fontsize=12, fontweight="bold")
        ax = axes[row, 1]
        if recs:
            Q, P, Z = _grid_from_records(recs, "chaos_measure")
            im = ax.pcolormesh(Q, P, Z, cmap="jet", shading="auto")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(
                "authors' eigenbasis indicator" if paper else r"Chaos measure $\Upsilon$ (Eq. 13)", fontsize=10)
            method = md.get("method", "")
            ax.set_title(f"Fig. 5({'bd'[row]}): K = {K}, m = 30\n{method}", fontsize=10, fontweight="bold")
        for a in (axes[row, 0], ax):
            a.set_xlabel(r"$q / 2\pi$", fontsize=11)
            a.set_ylabel(r"$p / 2\pi$", fontsize=11)
            a.set_xlim(0, 1)
            a.set_ylim(0, 1)
    _save(fig, output_dir / ("fig5_kr_poincare_sections" + ("_paper_conventions" if paper else "") + ".png"))


def plot_fig6_bh_trajectories(results_dir: Path, output_dir: Path, paper: bool = False) -> None:
    """Fig. 6(a, b): Bose-Hubbard physical distance for L = 6..9 against the mean-field distance."""
    ref = load_paper_data().get("fig6_L9", {}) if paper else {}
    runs = [(reg, load_csv_records(results_dir / f"bh_traj_{reg}{_suffix(paper)}.csv")) for reg in ("regular", "chaotic")]
    if not any(rows for _, rows in runs):
        return
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    shades = {6: "#f4a6a6", 7: "#ee7d7d", 8: "#e65454", 9: "#c41e1e", 12: "#7a0000"}
    for ax, (reg, rows) in zip(axes, runs):
        if not rows:
            continue
        t = [r["c0_t"] for r in rows]
        ax.plot(t, [r["classical_dist"] * 1e3 for r in rows], "k:", lw=2.0, label="classical (mean field)")
        for L, color in shades.items():
            key = f"physical_dist_L{L}"
            if key in rows[0] and (L <= 9 or not paper):
                ax.plot(t, [r[key] * 1e3 for r in rows], lw=1.6, color=color, label=f"L={L}, N={L * L - 1}")
        if reg in ref:
            ax.plot(ref[reg]["t"], ref[reg]["physical_L9_x1e-3"], "kx", markersize=3.5, label="published L=9 (digitized)")
        ax.set_title(f"Fig. 6({'ab'[reg == 'chaotic']}): {reg} pair" + (" (authors' conventions)" if paper else ""),
                     fontsize=12, fontweight="bold")
        ax.set_xlabel(r"$c_0 t$", fontsize=11)
        ax.set_ylabel(r"Physical distance ($\times 10^{-3}$)", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.5)
    _save(fig, output_dir / ("fig6_bose_hubbard_trajectories" + ("_paper_conventions" if paper else "") + ".png"))


def plot_fig7_bh_poincare(results_dir: Path, output_dir: Path, paper: bool = False) -> None:
    """Fig. 7(b): Bose-Hubbard chaos measure on the Poincare section, plus the energy-shell captured fraction."""
    md, recs = load_run(results_dir / f"bh_poincare_L10{_suffix(paper)}")
    if not recs:
        return
    in1 = np.array([int(r["in1"]) for r in recs])
    ith = np.array([int(r["ith"]) for r in recs])
    C = np.full((in1.max() + 1, ith.max() + 1), np.nan)
    S = np.full_like(C, np.nan)
    N1 = np.zeros_like(C)
    TH = np.zeros_like(C)
    for r, i, j in zip(recs, in1, ith):
        N1[i, j], TH[i, j] = r["n1"], r["theta1_over_2pi"]
        if r["allowed"] in (True, "True", 1.0):
            C[i, j] = r["chaos_measure"]
            S[i, j] = r["captured_fraction"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    for ax, Z, label in ((ax1, C, r"Chaos measure $\Upsilon$"), (ax2, S, "Share of $\\rho_\\infty$ inside the energy shell")):
        im = ax.pcolormesh(TH, N1, Z, cmap="jet", shading="auto")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(label, fontsize=10)
        ax.set_xlabel(r"$\theta_1 / 2\pi$", fontsize=11)
        ax.set_ylabel(r"$n_1$", fontsize=11)
        ax.set_xlim(0, 1)
    ax1.set_title(f"Fig. 7(b): L = {md.get('L', 10)}, n2 = {md.get('n2', '?')}" + (" (authors' conventions)" if paper else ""),
                  fontsize=12, fontweight="bold")
    ax2.set_title(f"Captured fraction: {100 * md.get('captured_fraction_mean', float('nan')):.0f}% "
                  f"+/- {100 * md.get('captured_fraction_std', float('nan')):.0f}% (paper: 70% +/- 7%)", fontsize=12, fontweight="bold")
    _save(fig, output_dir / ("fig7_bh_poincare_section" + ("_paper_conventions" if paper else "") + ".png"))


def plot_fig8_level_spacing(results_dir: Path, output_dir: Path) -> None:
    """Fig. 8: XXZ level-spacing distributions (authors' local unfolding) against Wigner and Poisson."""
    md, recs = load_run(results_dir / "xxz_spin_chain_N15_k5")
    spacing = [r for r in recs if r.get("experiment") == "level_spacing"]
    if not spacing:
        return
    summary = {r["defect_epsilon"]: r for r in recs if r.get("experiment") == "level_spacing_summary"}
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=300)
    for eps, color in zip(sorted({r["defect_epsilon"] for r in spacing}), ("tab:blue", "tab:red", "tab:green")):
        rows = [r for r in spacing if r["defect_epsilon"] == eps]
        r_val = summary.get(eps, {}).get("mean_r", float("nan"))
        ax.plot([r["s"] for r in rows], [r["density"] for r in rows], color=color, lw=1.6,
                label=rf"$\epsilon = {eps}$  ($\langle r \rangle = {r_val:.3f}$)")
    s = np.linspace(0, 6, 300)
    ax.plot(s, np.pi * s / 2 * np.exp(-np.pi * s ** 2 / 4), "k--", lw=1.5, label="Wigner (GOE, <r>=0.531)")
    ax.plot(s, np.exp(-s), "k:", lw=1.5, label="Poisson (<r>=0.386)")
    ax.set_xlim(0, 6)
    ax.set_xlabel("Energy spacing", fontsize=11)
    ax.set_ylabel("Normalized frequency", fontsize=11)
    ax.set_title(f"Fig. 8: XXZ Level Spacing (N={md.get('n_spins', '?')}, {md.get('n_up', '?')} up spins)",
                 fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=9)
    _save(fig, output_dir / "fig8_level_spacing.png")


def plot_fig9_spin_chain(results_dir: Path, output_dir: Path, paper: bool = False) -> None:
    """Fig. 9: chaos measure of the localized block states; published values overlaid with paper=True."""
    md, recs = load_run(results_dir / f"xxz_spin_chain_N15_k5{_suffix(paper)}")
    chaos = [r for r in recs if r.get("experiment") == "fig9_chaos_measure"]
    traj = [r for r in recs if r.get("experiment") == "krylov_trajectory"]
    if not chaos:
        return
    ref = load_paper_data().get("fig9", {}) if paper else {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    for eps in sorted({r["defect_epsilon"] for r in chaos}):
        rows = sorted((r for r in chaos if r["defect_epsilon"] == eps), key=lambda r: r["position"])
        (line,) = ax1.plot([r["position"] for r in rows], [r["chaos_measure_w1"] for r in rows], "o-", lw=2.0,
                           markersize=5, label=rf"$\epsilon = {eps}$")
        if f"eps{eps}" in ref:
            ax1.plot(range(1, len(ref[f"eps{eps}"]) + 1), ref[f"eps{eps}"], "x", color=line.get_color(), markersize=8,
                     label=rf"published, $\epsilon = {eps}$")
    ax1.set_title(f"Fig. 9: chaos measure ({md.get('metric', '')})", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Position of the first up-spin", fontsize=11)
    ax1.set_ylabel(r"Chaos measure $\Upsilon$", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=9)

    if traj:
        t_vals = [r["time"] for r in traj]
        ax2.plot(t_vals, [r["physical_dist_w1"] for r in traj], "r-o", lw=2.0, markersize=4, label="Physical distance $D(t)$")
        ax2.set_xlabel("Evolution time $t$", fontsize=11)
        ax2.set_ylabel("Physical distance $D(t)$", color="darkred", fontsize=11)
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2_right = ax2.twinx()
        ax2_right.plot(t_vals, [r["inner_product"] for r in traj], color="tab:blue", lw=1.8, linestyle=":")
        ax2_right.set_ylabel(r"Inner product $|\langle\psi_1(t)|\psi_2(t)\rangle|$", color="tab:blue", fontsize=11)
        ax2.set_title(r"Distance Between Two Orthogonal States ($\epsilon = 0.5$)", fontsize=12, fontweight="bold")
    _save(fig, output_dir / ("fig9_xxz_spin_chain" + ("_paper_conventions" if paper else "") + ".png"))


# ==============================================================================
# 3. Dispatchers
# ==============================================================================

def generate_high_scale_plots(results_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Generating main figures into: {output_dir.resolve()}")
    plot_pair_growth_m192(results_dir, output_dir)
    plot_pair_growth_m96(results_dir, output_dir)
    plot_exact_vs_sinkhorn(results_dir, output_dir)
    plot_bh_scaling_L12(results_dir, output_dir)
    plot_bh_initial_scaling(results_dir, output_dir)
    plot_kr_lyapunov_ensemble(results_dir, output_dir)


def generate_paper_plots(results_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Generating paper reproduction figures into: {output_dir.resolve()}")
    for paper in (False, True):
        plot_fig4_kr_trajectories(results_dir, output_dir, paper)
        plot_fig5_kr_poincare(results_dir, output_dir, paper)
        plot_fig6_bh_trajectories(results_dir, output_dir, paper)
        plot_fig7_bh_poincare(results_dir, output_dir, paper)
        plot_fig9_spin_chain(results_dir, output_dir, paper)
    plot_fig8_level_spacing(results_dir, output_dir)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Render figures from result files.")
    parser.add_argument("--mode", choices=["main", "paper", "all"], default="main")
    parser.add_argument("--results-dir", type=Path, default=None, help="Results directory (default depends on --mode).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Figure directory (default depends on --mode).")
    args = parser.parse_args()

    if args.mode in ("main", "all"):
        generate_high_scale_plots(args.results_dir or (REPO_ROOT / "results"), args.output_dir or (REPO_ROOT / "figures"))
    if args.mode in ("paper", "all"):
        generate_paper_plots(args.results_dir or (REPO_ROOT / "paper_reproduction" / "results"),
                             args.output_dir or (REPO_ROOT / "paper_reproduction" / "plots"))


if __name__ == "__main__":
    main()
