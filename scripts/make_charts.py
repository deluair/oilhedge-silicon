#!/usr/bin/env python3
"""
Generate publication-grade visuals strictly from real JSON receipts:
  1. assets/header.jpg            (clean editorial banner; accurate futures/spot date spans)
  2. assets/oilhedge_benchmark.png (4-panel empirical + Apple Silicon benchmark figure)
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
EMP_JSON = REPO_ROOT / "results" / "empirical_results.json"
BENCH_JSON = REPO_ROOT / "results" / "benchmark_results.json"
ASSETS_DIR = REPO_ROOT / "assets"


def make_header(emp: dict) -> None:
    """Clean editorial banner driven by real Schwartz-Smith equilibrium & WTI trajectory."""
    ss_ser = emp["chart_series"]["schwartz_smith"]
    dates = [dt.date.fromisoformat(d) for d in ss_ser["dates"]]
    f1 = np.array(ss_ser["f1_usd"], dtype=float)
    eq = np.array(ss_ser["eq_price_exp_xi_usd"], dtype=float)

    fig = plt.figure(figsize=(12.8, 4.2), dpi=150, facecolor="#0B132B")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#0B132B")

    x = np.linspace(0.0, 1.0, len(dates))
    y_f1 = (f1 - np.min(f1)) / (np.max(f1) - np.min(f1) + 1e-9)
    y_eq = (eq - np.min(f1)) / (np.max(f1) - np.min(f1) + 1e-9)

    ax.fill_between(x, 0.02, 0.04 + 0.44 * y_f1, color="#1C2541", alpha=0.65, zorder=1)
    ax.plot(x, 0.04 + 0.44 * y_f1, color="#3A86FF", lw=1.1, alpha=0.45, zorder=2)
    ax.plot(x, 0.04 + 0.44 * y_eq, color="#F4A261", lw=2.0, alpha=0.72, zorder=3)

    for gy in (0.2, 0.4, 0.6, 0.8):
        ax.axhline(gy, color="#FFFFFF", alpha=0.045, lw=0.8, zorder=0)

    grad = np.linspace(0.92, 0.0, 256).reshape(1, 256)
    scrim = np.zeros((2, 256, 4))
    scrim[:, :, 0] = 11 / 255.0
    scrim[:, :, 1] = 19 / 255.0
    scrim[:, :, 2] = 43 / 255.0
    scrim[:, :, 3] = grad
    ax.imshow(scrim, extent=(0.0, 0.72, 0.0, 1.0), aspect="auto", zorder=4)

    ax.text(
        0.045, 0.75, "oilhedge-silicon",
        color="#FFFFFF", fontsize=34, fontweight="bold", family="DejaVu Sans",
        transform=ax.transAxes, zorder=5,
    )
    ax.text(
        0.045, 0.54,
        "Crude Oil Basis Risk, Causal Minimum-Variance Cross-Hedging &\n"
        "Schwartz-Smith (2000) Two-Factor Spot/Futures Kalman Filter MLE",
        color="#E2E8F0", fontsize=14.2, family="DejaVu Sans", linespacing=1.45,
        transform=ax.transAxes, zorder=5,
    )
    ax.text(
        0.045, 0.28,
        "Raw Apple Silicon ARM64 + NEON Mach-O  ·  Zero libc/libm  ·  EIA Futures (1986–2024) & FRED Spot (1986–2026)",
        color="#F4A261", fontsize=10.3, fontweight="bold", family="DejaVu Sans",
        transform=ax.transAxes, zorder=5,
    )
    ax.text(
        0.965, 0.06,
        "NYMEX WTI F1 (blue) vs. Filtered Long-Run Equilibrium exp(ξ̂t) (amber, 2000–2024)",
        color="#94A3B8", fontsize=8.5, ha="right", family="DejaVu Sans",
        transform=ax.transAxes, zorder=5,
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_png = ASSETS_DIR / "_header_tmp.png"
    fig.savefig(tmp_png, dpi=150, facecolor="#0B132B")
    plt.close(fig)
    Image.open(tmp_png).convert("RGB").save(ASSETS_DIR / "header.jpg", "JPEG", quality=93, optimize=True)
    tmp_png.unlink()


def make_benchmark_figure(emp: dict, bench: dict) -> None:
    """4-panel publication-grade empirical + Apple Silicon benchmark figure."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.0), dpi=180, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.065, right=0.975, top=0.91, bottom=0.105, wspace=0.25, hspace=0.35)

    fig.suptitle(
        "Crude Oil Cross-Hedging (Zero Look-Ahead), Schwartz-Smith (2000) Equilibrium & Apple Silicon ARM64+NEON",
        fontsize=13.2, fontweight="bold", color="#0F172A", y=0.965,
    )

    # ------------------------------------------------------------------
    # Panel A: Schwartz-Smith Long-Run Equilibrium exp(xi_t) vs WTI F1
    # Accurately labels shaded dollar spread F1 - exp(xi_t), distinct from log-state chi_t!
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ss_ser = emp["chart_series"]["schwartz_smith"]
    ss_sum = emp["primary_panel"]["schwartz_smith"]
    se = ss_sum["standard_errors"]
    d_ss = [dt.date.fromisoformat(d) for d in ss_ser["dates"]]
    f1 = np.array(ss_ser["f1_usd"])
    eq = np.array(ss_ser["eq_price_exp_xi_usd"])

    ax.plot(d_ss, f1, color="#2563EB", lw=1.0, alpha=0.78, label="NYMEX WTI F1 (USD/bbl)")
    ax.plot(d_ss, eq, color="#D97706", lw=1.7, label=r"Long-Run Equilibrium $\exp(\hat{\xi}_t)$ (USD/bbl)")
    ax.fill_between(
        d_ss, f1, eq, color="#93C5FD", alpha=0.24,
        label=r"Dollar Spread $F_{1,t} - \exp(\hat{\xi}_t)$ (not log-state $\hat{\chi}_t$)",
    )
    ax.set_title(
        f"A. Schwartz-Smith (2000) Converged Kalman MLE (2000–2024, N={emp['primary_panel']['ss_n_obs']:,})",
        fontsize=10.3, fontweight="bold", color="#0F172A", pad=8,
    )
    ax.set_ylabel("USD / barrel", color="#334155")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", framealpha=0.92, fontsize=7.8)
    ax.text(
        0.98, 0.04,
        f"$\\hat{{\\kappa}}={ss_sum['kappa']:.3f}\\pm{se['se_kappa']:.3f}\\,\\mathrm{{yr}}^{{-1}}$  |  "
        f"$t_{{1/2}}={ss_sum['half_life_days']:.1f}\\pm{se['se_half_life_days_delta']:.1f}$d  |  "
        f"RMSE = {ss_sum['rmse_log_overall']*100:.2f}%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFFBEB", "edgecolor": "#F59E0B", "lw": 0.8},
    )

    # ------------------------------------------------------------------
    # Panel B: Causal Zero-Look-Ahead OOS Hedge Effectiveness (OLS vs RiskMetrics EWMA)
    # Shows BOTH h=1d and h=21d for OLS and EWMA so OLS winning at h=21d is transparent!
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ch = emp["primary_panel"]["cross_hedging"]
    keys = ["DCOILWTICO", "DCOILBRENTEU", "DHOILNYH", "DJFUELUSGULF", "DGASUSGULF"]
    labels = ["WTI\nSpot", "Brent\nSpot", "NYH No. 2\nHeat. Oil", "USGC\nJet Fuel", "USGC\nGasoline"]
    x = np.arange(len(keys))
    w = 0.20

    he_h1_ols = [ch[k]["horizons"]["h1"]["he_ols_oos"] * 100 for k in keys]
    he_h1_ewma = [ch[k]["horizons"]["h1"]["he_ewma_oos"] * 100 for k in keys]
    he_h21_ols = [ch[k]["horizons"]["h21"]["he_ols_oos"] * 100 for k in keys]
    he_h21_ewma = [ch[k]["horizons"]["h21"]["he_ewma_oos"] * 100 for k in keys]

    b1 = ax.bar(x - 1.5 * w, he_h1_ols, width=w, color="#94A3B8", label="h=1d Static OLS")
    b2 = ax.bar(x - 0.5 * w, he_h1_ewma, width=w, color="#2563EB", label="h=1d RiskMetrics EWMA")
    b3 = ax.bar(x + 0.5 * w, he_h21_ols, width=w, color="#0D9488", label="h=21d Static OLS")
    b4 = ax.bar(x + 1.5 * w, he_h21_ewma, width=w, color="#F59E0B", label="h=21d RiskMetrics EWMA")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.0f}",
                ha="center", va="bottom", fontsize=6.7, color="#1E293B",
            )

    ax.set_title("B. Zero-Look-Ahead OOS Hedge Effectiveness (Per-Asset Panels)",
                 fontsize=10.3, fontweight="bold", color="#0F172A", pad=8)
    ax.set_ylabel("OOS Variance Reduction (%)", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 114)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", framealpha=0.92, fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel C: Unclipped Causal Daily RiskMetrics EWMA Cross-Hedge Ratios (2000-2024)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ew = emp["chart_series"]["ewma_hedge_ratios"]
    styles = [
        ("DCOILBRENTEU", "Brent / WTI F1", "#1D4ED8", 0.95, 0.88),
        ("DHOILNYH", "NYH No. 2 Heat. Oil / WTI F1", "#0D9488", 0.85, 0.82),
        ("DJFUELUSGULF", "USGC Jet / WTI F1", "#D97706", 0.85, 0.80),
        ("DGASUSGULF", "USGC Gas / WTI F1", "#DC2626", 0.75, 0.72),
    ]
    all_vals: list[float] = []
    for key, lbl, col, lw, alpha in styles:
        ser = ew[key]
        d_ew = [dt.date.fromisoformat(d) for d in ser["dates"]]
        vals = ser["values"]
        all_vals.extend(vals)
        ax.plot(d_ew, vals, color=col, lw=lw, alpha=alpha, label=lbl)

    y_min = min(all_vals)
    y_max = max(all_vals)
    pad = 0.08 * (y_max - y_min)
    ax.set_ylim(y_min - pad, y_max + pad * 2.2)
    ax.axhline(1.0, color="#64748B", lw=0.8, ls=":")
    if y_min < 0.05:
        ax.axhline(0.0, color="#94A3B8", lw=0.8, ls="--")
    ax.set_title(r"C. Unclipped Causal RiskMetrics EWMA ($\lambda=0.94$) Daily Hedge Ratios $h_t^*$",
                 fontsize=10.3, fontweight="bold", color="#0F172A", pad=8)
    ax.set_ylabel(r"Optimal Hedge Ratio $h_t^*$", color="#334155")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", framealpha=0.92, fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel D: Fair Matched Apple Silicon Compute Latency & Non-Confounded Breakdown
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    bd = bench["component_breakdown_ms"]
    bins_info = bench["binaries"]
    sp = bench["speedups"]
    order = ["oilhedge_c", "oilhedge_c_simd", "oilhedge_arm64"]
    bar_labels = [
        f"Scalar C\n(-fno-vectorize)\n{bins_info['oilhedge_c']['size_bytes']/1024:.1f} KB",
        f"Matched NEON-C\n(-O3 <arm_neon.h>)\n{bins_info['oilhedge_c_simd']['size_bytes']/1024:.1f} KB",
        f"Raw ARM64+NEON\n(Zero libc/libm)\n{bins_info['oilhedge_arm64']['size_bytes']/1024:.1f} KB",
    ]
    y_pos = np.arange(len(order))
    boot_v = np.array([bd[k]["block_bootstrap_ms"] for k in order])
    grid_v = np.array([bd[k]["ss_grid_2048_ms"] for k in order])
    nm_v = np.array([bd[k]["ss_nelder_mead_and_ch_ms"] for k in order])
    tot_med = [bins_info[k]["compute_ms_median"] for k in order]

    ax.barh(y_pos, boot_v, height=0.52, color="#2563EB", label="Block Bootstrap (B=2,000 × 15)")
    ax.barh(y_pos, grid_v, left=boot_v, height=0.52, color="#0D9488", label="SS Grid (2,048 pts, fixed top-8)")
    ax.barh(y_pos, nm_v, left=boot_v + grid_v, height=0.52, color="#F59E0B", label="Multi-Restart MLE + CH")

    for i, k in enumerate(order):
        tot = boot_v[i] + grid_v[i] + nm_v[i]
        med = tot_med[i]
        if k == "oilhedge_arm64":
            txt = f"{med:.1f} ms\n({sp['arm64_vs_c_scalar']:.2f}× vs C, {sp['arm64_vs_c_simd']:.2f}× vs NEON-C)"
        else:
            txt = f"{med:.1f} ms"
        ax.text(
            tot + 8, y_pos[i], txt, va="center", ha="left",
            fontsize=8.0, fontweight="bold" if k == "oilhedge_arm64" else "normal", color="#0F172A",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(bar_labels)
    ax.set_ylim(-0.55, 2.95)
    ax.invert_yaxis()
    ax.set_xlim(0, max(tot_med) * 1.32)
    ax.set_xlabel("Hardware Compute Time (ms, CNTVCT_EL0 / CNTFRQ_EL0 median of 7 trials)", color="#334155")
    ax.set_title(
        f"D. {bench['hardware']['cpu']} Fair Matched Latency (~{sp['arm64_vs_python_numpy_est']:.0f}× vs NumPy)",
        fontsize=10.3, fontweight="bold", color="#0F172A", pad=8,
    )
    ax.legend(loc="lower center", ncol=3, frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=7.1)

    c_mhz = bins_info["oilhedge_c_simd"]["cntfrq_hz"] // 1_000_000
    a_mhz = bins_info["oilhedge_arm64"]["cntfrq_hz"] // 1_000_000
    fig.text(
        0.5, 0.018,
        "Primary Sources: U.S. EIA NYMEX WTI Futures (RCLC1–RCLC4, 1983–2024) & FRED/EIA Spot Benchmarks (DCOILWTICO, DCOILBRENTEU, DHOILNYH, DJFUELUSGULF, DGASUSGULF, 1986–2026).\n"
        f"Timings: CNTVCT_EL0 / CNTFRQ_EL0 ({a_mhz} MHz portable ARM64 vs {c_mhz} MHz native Clang SDK, both converted to ms) on 100% matched algorithms. Strictly generated from results/*.json.",
        ha="center", fontsize=7.7, color="#475569", linespacing=1.35,
    )

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS_DIR / "oilhedge_benchmark.png", dpi=180, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    emp = json.loads(EMP_JSON.read_text(encoding="utf-8"))
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    make_header(emp)
    make_benchmark_figure(emp, bench)
    print("[charts] generated assets/header.jpg and assets/oilhedge_benchmark.png from real JSON receipts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
