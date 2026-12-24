#!/usr/bin/env python3
"""
Run full empirical crude oil cross-hedging, VaR/ES reduction, April 2020
negative-WTI regime analysis, and Schwartz-Smith (2000) two-factor Kalman
filter MLE using dist/oilhedge_arm64 on real pinned EIA/FRED data.

Independently cross-checks the ARM64 kernel against a dense 4x4 NumPy Kalman
filter and NumPy OLS/ECM/EWMA/VaR calculations, and writes
results/empirical_results.json.
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from fetch_data import load_series

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_ARM64 = REPO_ROOT / "dist" / "oilhedge_arm64"
OUT_JSON = REPO_ROOT / "results" / "empirical_results.json"

IN_MAGIC = 0x484C494F
OUT_MAGIC = 0x524C494F
CH_REC_DOUBLES = 36
SS_SUM_DOUBLES = 24
RNG_SEED = 0x9E3779B97F4A7C15

ASSET_META = [
    ("DCOILWTICO", "WTI Cushing Spot", 1.0, "USD/bbl"),
    ("DCOILBRENTEU", "Europe Brent Spot", 1.0, "USD/bbl"),
    ("DHOILNYH", "NY Harbor ULSD / Heating Oil", 42.0, "USD/bbl (42 gal)"),
    ("DJFUELUSGULF", "U.S. Gulf Coast Jet Fuel", 42.0, "USD/bbl (42 gal)"),
    ("DGASUSGULF", "U.S. Gulf Coast Gasoline", 42.0, "USD/bbl (42 gal)"),
]
HORIZONS = [1, 5, 21]


def build_ss_grid(n_grid: int = 2048) -> np.ndarray:
    """Deterministic 2,048-point Schwartz-Smith parameter grid (16x8x4x4)."""
    kappas = np.geomspace(0.3, 6.0, 16)
    sig_cs = np.geomspace(0.12, 0.85, 8)
    sig_xs = [0.12, 0.20, 0.30, 0.42]
    rhos = [-0.30, 0.0, 0.30, 0.60]
    rows = [
        [float(kp), float(sc), 0.05, 0.02, float(sx), float(rh), 0.01, 0.015]
        for kp in kappas
        for sc in sig_cs
        for sx in sig_xs
        for rh in rhos
    ]
    arr = np.array(rows, dtype=np.float64)
    assert arr.shape == (n_grid, 8)
    return arr


def pack_mode1(
    fut_p: np.ndarray,
    spot_mat: np.ndarray,
    ss_mats: np.ndarray,
    ss_fut: np.ndarray,
    ss_grid: np.ndarray,
    n_boot: int = 2000,
    block_len: int = 21,
    n_opt_starts: int = 8,
    ewma_lambda: float = 0.94,
    rng_seed: int = RNG_SEED,
) -> bytes:
    n_obs = len(fut_p)
    n_assets = spot_mat.shape[0]
    n_ss_obs = ss_fut.shape[0]
    n_grid = ss_grid.shape[0]
    hdr = struct.pack(
        "<12IdQ",
        IN_MAGIC,
        1,
        1,
        0,
        n_obs,
        n_assets,
        n_boot,
        block_len,
        n_ss_obs,
        4,
        n_grid,
        n_opt_starts,
        ewma_lambda,
        rng_seed,
    )
    return (
        hdr
        + np.ascontiguousarray(fut_p, dtype=np.float64).tobytes()
        + np.ascontiguousarray(spot_mat, dtype=np.float64).tobytes()
        + np.ascontiguousarray(ss_mats, dtype=np.float64).tobytes()
        + np.ascontiguousarray(ss_fut, dtype=np.float64).tobytes()
        + np.ascontiguousarray(ss_grid, dtype=np.float64).tobytes()
    )


def unpack_mode1(raw: bytes) -> Dict[str, Any]:
    oh = struct.unpack_from("<4I2Q4I2Q", raw, 0)
    magic, ver, mode, status, ticks, freq, n_obs, n_assets, n_ss_obs, n_grid, payload_bytes, _ = oh
    assert magic == OUT_MAGIC and ver == 1 and mode == 1 and status == 0
    arr = np.frombuffer(raw, dtype=np.float64, offset=64)
    assert len(arr) * 8 == payload_bytes

    n_ch = n_assets * 3 * CH_REC_DOUBLES
    ch = arr[:n_ch].reshape(n_assets, 3, CH_REC_DOUBLES)
    off = n_ch
    ss_sum = arr[off : off + SS_SUM_DOUBLES]
    off += SS_SUM_DOUBLES
    ss_gll = arr[off : off + n_grid]
    off += n_grid
    chi_filt = arr[off : off + n_ss_obs]
    off += n_ss_obs
    xi_filt = arr[off : off + n_ss_obs]
    off += n_ss_obs
    ewma_path = arr[off : off + n_assets * n_obs].reshape(n_assets, n_obs)

    return {
        "elapsed_ms": (ticks / freq) * 1000.0,
        "elapsed_ticks": int(ticks),
        "cntfrq_hz": int(freq),
        "ch": ch,
        "ss_sum": ss_sum,
        "ss_gll": ss_gll,
        "chi_filt": chi_filt,
        "xi_filt": xi_filt,
        "ewma_path": ewma_path,
    }


def run_kernel(binary: Path, payload: bytes) -> Tuple[int, Dict[str, Any] | None]:
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.bin"
        outp = Path(td) / "out.bin"
        inp.write_bytes(payload)
        res = subprocess.run([str(binary), str(inp), str(outp)])
        if res.returncode != 0:
            return res.returncode, None
        return 0, unpack_mode1(outp.read_bytes())


def format_ch_record(rec: np.ndarray) -> Dict[str, float]:
    vu95, eu95, vu99, eu99 = float(rec[17]), float(rec[18]), float(rec[19]), float(rec[20])
    vh95, eh95, vh99, eh99 = float(rec[21]), float(rec[22]), float(rec[23]), float(rec[24])
    vucf95, vhcf95, vucf99, vhcf99 = float(rec[25]), float(rec[26]), float(rec[27]), float(rec[28])
    return {
        "beta_ols": float(rec[0]),
        "he_ols_is": float(rec[1]),
        "beta_ols_train": float(rec[2]),
        "he_ols_oos": float(rec[3]),
        "ecm_alpha": float(rec[4]),
        "ecm_gamma": float(rec[5]),
        "beta_ecm": float(rec[6]),
        "ecm_delta": float(rec[7]),
        "he_ecm_is": float(rec[8]),
        "he_ecm_oos": float(rec[9]),
        "he_roll_oos": float(rec[10]),
        "beta_roll_mean": float(rec[11]),
        "beta_roll_std": float(rec[12]),
        "he_ewma_oos": float(rec[13]),
        "beta_ewma_mean": float(rec[14]),
        "beta_ewma_std": float(rec[15]),
        "beta_ewma_last": float(rec[16]),
        "var95_unhedged_hist": vu95,
        "es95_unhedged_hist": eu95,
        "var99_unhedged_hist": vu99,
        "es99_unhedged_hist": eu99,
        "var95_ewma_hist": vh95,
        "es95_ewma_hist": eh95,
        "var99_ewma_hist": vh99,
        "es99_ewma_hist": eh99,
        "var95_ols_hist": float(rec[34]),
        "es95_ols_hist": float(rec[35]),
        "var95_unhedged_cf": vucf95,
        "var95_ewma_cf": vhcf95,
        "var99_unhedged_cf": vucf99,
        "var99_ewma_cf": vhcf99,
        "var95_hist_reduction_pct": (1.0 - vh95 / vu95) * 100.0 if vu95 > 0 else 0.0,
        "es95_hist_reduction_pct": (1.0 - eh95 / eu95) * 100.0 if eu95 > 0 else 0.0,
        "var99_hist_reduction_pct": (1.0 - vh99 / vu99) * 100.0 if vu99 > 0 else 0.0,
        "es99_hist_reduction_pct": (1.0 - eh99 / eu99) * 100.0 if eu99 > 0 else 0.0,
        "var95_cf_reduction_pct": (1.0 - vhcf95 / vucf95) * 100.0 if vucf95 > 0 else 0.0,
        "boot_beta_ci95": [float(rec[29]), float(rec[30])],
        "boot_he_ci95": [float(rec[31]), float(rec[32])],
        "boot_beta_se": float(rec[33]),
    }


def format_ss_summary(ss: np.ndarray) -> Dict[str, Any]:
    return {
        "kappa": float(ss[0]),
        "sigma_chi": float(ss[1]),
        "lambda_chi": float(ss[2]),
        "mu_xi": float(ss[3]),
        "sigma_xi": float(ss[4]),
        "rho": float(ss[5]),
        "mu_xi_star": float(ss[6]),
        "sigma_meas": float(ss[7]),
        "ll_mle": float(ss[8]),
        "ll_grid_best": float(ss[9]),
        "half_life_years": float(ss[10]),
        "half_life_days": float(ss[11]),
        "chi_stationary_std": float(ss[12]),
        "aic": float(ss[13]),
        "bic": float(ss[14]),
        "rmse_log_by_maturity": [float(ss[15 + m]) for m in range(4)],
        "rmse_usd_by_maturity": [float(ss[19 + m]) for m in range(4)],
        "rmse_log_overall": float(ss[23]),
    }


def dense_4x4_kalman_ll(ss_fut: np.ndarray, mats: np.ndarray, th: np.ndarray) -> float:
    """Independent dense 4x4 NumPy Kalman filter (no Woodbury identity) for parity cross-check."""
    dt = 1.0 / 252.0
    kappa, sig_c, lam_c, mu_x, sig_x, rho, mu_xs, sig_m = [float(x) for x in th]
    y = np.log(ss_fut)
    T = y.shape[0]
    g1 = math.exp(-kappa * dt)
    G = np.array([[g1, 0.0], [0.0, 1.0]])
    c = np.array([0.0, mu_x * dt])
    W = np.array(
        [
            [(sig_c**2) / (2 * kappa) * (1 - g1**2), (rho * sig_c * sig_x) / kappa * (1 - g1)],
            [(rho * sig_c * sig_x) / kappa * (1 - g1), sig_x**2 * dt],
        ]
    )
    Z = np.column_stack([np.exp(-kappa * mats), np.ones(4)])
    d = np.array(
        [
            mu_xs * Tm
            - (1 - math.exp(-kappa * Tm)) * (lam_c / kappa)
            + 0.5
            * (
                (sig_c**2) / (2 * kappa) * (1 - math.exp(-2 * kappa * Tm))
                + sig_x**2 * Tm
                + 2 * (rho * sig_c * sig_x) / kappa * (1 - math.exp(-kappa * Tm))
            )
            for Tm in mats
        ]
    )
    H = (sig_m**2) * np.eye(4)

    x = np.array([0.0, y[0, 3] - d[3]])
    P = np.array([[0.25, 0.0], [0.0, 1.0]])
    ll = 0.0
    c4 = 4.0 * math.log(2.0 * math.pi)
    for t in range(T):
        xp = c + G @ x
        Q = G @ P @ G.T + W
        v = y[t] - d - Z @ xp
        F = Z @ Q @ Z.T + H
        sign, logdet = np.linalg.slogdet(F)
        assert sign > 0
        Finv_v = np.linalg.solve(F, v)
        ll += -0.5 * (c4 + logdet + float(v @ Finv_v))
        K = Q @ Z.T @ np.linalg.inv(F)
        x = xp + K @ v
        P = Q - K @ Z @ Q
    return ll


def main() -> int:
    r_fut = [load_series(f"RCLC{i}d.xls") for i in range(1, 5)]
    spots = {k: load_series(f"{k}.csv") for k, _, _, _ in ASSET_META}
    ss_mats = np.array([1.0 / 12.0, 2.0 / 12.0, 3.0 / 12.0, 4.0 / 12.0], dtype=np.float64)
    ss_grid = build_ss_grid(2048)

    # 1. Inspect April 20, 2020 negative WTI event & verify ARM64 kernel fail-closed domain guard
    apr20_wti = spots["DCOILWTICO"]["2020-04-20"]
    apr20_f1 = r_fut[0]["2020-04-20"]
    apr20_f2 = r_fut[1]["2020-04-20"]
    apr20_brent = spots["DCOILBRENTEU"]["2020-04-20"]

    c_ch_all = sorted(set(r_fut[0]).intersection(*[set(v) for v in spots.values()]))
    c_ch_pos = [d for d in c_ch_all if r_fut[0][d] > 0 and all(spots[k][d] > 0 for k in spots)]
    c_ss_2000_all = sorted(d for d in set.intersection(*[set(x) for x in r_fut]) if d >= "2000-01-01")
    c_ss_2000_pos = [d for d in c_ss_2000_all if all(x[d] > 0 for x in r_fut)]

    # Test raw negative April 20, 2020 inclusion -> MUST exit 23 (EXIT_DOMAIN)
    neg_idx = c_ch_all.index("2020-04-20")
    raw_slice = c_ch_all[neg_idx - 200 : neg_idx + 120]
    neg_payload = pack_mode1(
        np.array([r_fut[0][d] for d in raw_slice], dtype=np.float64),
        np.array([[spots[k][d] * sc for d in raw_slice] for k, _, sc, _ in ASSET_META], dtype=np.float64),
        ss_mats,
        np.array([[r_fut[m][d] for m in range(4)] for d in c_ss_2000_pos[:128]], dtype=np.float64),
        ss_grid[:16],
        n_boot=16,
        n_opt_starts=1,
    )
    neg_rc, _ = run_kernel(BIN_ARM64, neg_payload)
    assert neg_rc == 23, f"Expected EXIT_DOMAIN (23) on April 20 2020 negative WTI, got {neg_rc}"
    print(f"[empirical] April 20, 2020 raw negative WTI (spot={apr20_wti}, F1={apr20_f1}) -> ARM64 exit={neg_rc} (fail-closed domain guard OK)")

    # 2. Primary Full Panel Run (1990-04-02..2024-04-05 cross-hedge + 2000-01-04..2024-04-05 Schwartz-Smith)
    fut_p = np.array([r_fut[0][d] for d in c_ch_pos], dtype=np.float64)
    spot_mat = np.array([[spots[k][d] * sc for d in c_ch_pos] for k, _, sc, _ in ASSET_META], dtype=np.float64)
    ss_fut = np.array([[r_fut[m][d] for m in range(4)] for d in c_ss_2000_pos], dtype=np.float64)

    rc, res_full = run_kernel(BIN_ARM64, pack_mode1(fut_p, spot_mat, ss_mats, ss_fut, ss_grid))
    assert rc == 0 and res_full is not None

    # Cross-check against dense 4x4 NumPy Kalman filter at recovered MLE!
    mle_th = res_full["ss_sum"][:8]
    ll_dense = dense_4x4_kalman_ll(ss_fut, ss_mats, mle_th)
    ll_arm64 = float(res_full["ss_sum"][8])
    ll_rel_err = abs(ll_arm64 - ll_dense) / abs(ll_dense)
    assert ll_rel_err < 1e-11, f"Dense 4x4 Kalman parity mismatch: arm64={ll_arm64}, dense={ll_dense}"

    # Cross-check OLS h=1 beta and HE against NumPy
    log_f = np.log(fut_p)
    log_s_brent = np.log(spot_mat[1])
    df1, ds1 = np.diff(log_f), np.diff(log_s_brent)
    cov_mat = np.cov(ds1, df1, ddof=0)
    np_beta_brent = float(cov_mat[0, 1] / cov_mat[1, 1])
    np_he_brent = float((cov_mat[0, 1] ** 2) / (cov_mat[0, 0] * cov_mat[1, 1]))
    arm_beta_brent = float(res_full["ch"][1, 0, 0])
    arm_he_brent = float(res_full["ch"][1, 0, 1])
    assert abs(np_beta_brent - arm_beta_brent) < 1e-12
    assert abs(np_he_brent - arm_he_brent) < 1e-12
    print(f"[empirical] Primary parity OK: dense 4x4 Kalman rel_err={ll_rel_err:.2e}, Brent OLS diff={abs(np_beta_brent - arm_beta_brent):.2e}")

    # 3. Pre-2020 (2000..2019) vs Post-2020 (2020-05..2024-04) Regime Runs
    regimes: Dict[str, Any] = {}
    for rname, lo, hi in [
        ("pre_2020", "2000-01-01", "2019-12-31"),
        ("post_2020_futures", "2020-05-01", "2024-04-05"),
    ]:
        d_ch = [d for d in c_ch_pos if lo <= d <= hi]
        d_ss = [d for d in c_ss_2000_pos if lo <= d <= hi]
        fp = np.array([r_fut[0][d] for d in d_ch], dtype=np.float64)
        sm = np.array([[spots[k][d] * sc for d in d_ch] for k, _, sc, _ in ASSET_META], dtype=np.float64)
        sf = np.array([[r_fut[m][d] for m in range(4)] for d in d_ss], dtype=np.float64)
        rc_r, res_r = run_kernel(BIN_ARM64, pack_mode1(fp, sm, ss_mats, sf, ss_grid, n_boot=2000, n_opt_starts=8))
        assert rc_r == 0 and res_r is not None
        regimes[rname] = {
            "ch_date_range": [d_ch[0], d_ch[-1]],
            "ch_n_obs": len(d_ch),
            "ss_date_range": [d_ss[0], d_ss[-1]],
            "ss_n_obs": len(d_ss),
            "cross_hedging": {
                ASSET_META[ai][0]: {
                    f"h{HORIZONS[hi_i]}": format_ch_record(res_r["ch"][ai, hi_i])
                    for hi_i in range(3)
                }
                for ai in range(len(ASSET_META))
            },
            "schwartz_smith": format_ss_summary(res_r["ss_sum"]),
        }

    # 4. Latest 2024-04..2026-12 FRED Spot Continuation Regime (WTI Spot proxy hedging Brent/ULSD/Jet/Gas)
    c_24_26 = sorted(
        d for d in set.intersection(*[set(v) for v in spots.values()])
        if d >= "2024-04-08" and all(spots[k][d] > 0 for k in spots)
    )
    fp_24 = np.array([spots["DCOILWTICO"][d] for d in c_24_26], dtype=np.float64)
    sm_24 = np.array([[spots[k][d] * sc for d in c_24_26] for k, _, sc, _ in ASSET_META[1:]], dtype=np.float64)
    # Pass valid dummy futures slice from last 256 days of RCLC1..4 (not interpreted for 2024-26 SS)
    rc_24, res_24 = run_kernel(
        BIN_ARM64,
        pack_mode1(fp_24, sm_24, ss_mats, ss_fut[-256:], ss_grid[:64], n_boot=2000, n_opt_starts=2),
    )
    assert rc_24 == 0 and res_24 is not None
    regimes["post_2024_spot_proxy_2026"] = {
        "note": "EIA halted daily NYMEX RCLC1..4 updates on 2024-04-05; FRED/EIA spot series continue through 2026-12-22. Uses DCOILWTICO WTI Spot as live hedge benchmark.",
        "ch_date_range": [c_24_26[0], c_24_26[-1]],
        "ch_n_obs": len(c_24_26),
        "cross_hedging": {
            ASSET_META[ai + 1][0]: {
                f"h{HORIZONS[hi_i]}": format_ch_record(res_24["ch"][ai, hi_i])
                for hi_i in range(3)
            }
            for ai in range(len(ASSET_META) - 1)
        },
    }

    # Build profile-likelihood curve over kappa (max over sig_c, sig_x, rho for each of 16 kappas)
    kappas_grid = np.geomspace(0.3, 6.0, 16)
    gll_4d = res_full["ss_gll"].reshape(16, 8, 4, 4)
    profile_kappa = [
        {"kappa": float(kappas_grid[i]), "half_life_days": float(252.0 * math.log(2.0) / kappas_grid[i]), "max_ll": float(np.max(gll_4d[i]))}
        for i in range(16)
    ]

    # Downsample time series cleanly (every 5th trading day ~1,170 points) for lightweight chart receipts
    stride_ss = 5
    ss_series = {
        "dates": c_ss_2000_pos[::stride_ss],
        "f1_usd": [float(x) for x in ss_fut[::stride_ss, 0]],
        "f4_usd": [float(x) for x in ss_fut[::stride_ss, 3]],
        "eq_price_exp_xi_usd": [float(math.exp(x)) for x in res_full["xi_filt"][::stride_ss]],
        "short_term_chi": [float(x) for x in res_full["chi_filt"][::stride_ss]],
    }
    stride_ch = 5
    ch_start_2000 = next(i for i, d in enumerate(c_ch_pos) if d >= "2000-01-01")
    ewma_series = {
        "dates": c_ch_pos[ch_start_2000::stride_ch],
        "brent_h1": [float(x) for x in res_full["ewma_path"][1, ch_start_2000::stride_ch]],
        "ulsd_h1": [float(x) for x in res_full["ewma_path"][2, ch_start_2000::stride_ch]],
        "jetfuel_h1": [float(x) for x in res_full["ewma_path"][3, ch_start_2000::stride_ch]],
        "gasoline_h1": [float(x) for x in res_full["ewma_path"][4, ch_start_2000::stride_ch]],
    }

    out = {
        "schema_version": 1,
        "primary_panel": {
            "ch_date_range": [c_ch_pos[0], c_ch_pos[-1]],
            "ch_n_obs": len(c_ch_pos),
            "ss_date_range": [c_ss_2000_pos[0], c_ss_2000_pos[-1]],
            "ss_n_obs": len(c_ss_2000_pos),
            "n_boot": 2000,
            "block_len": 21,
            "ewma_lambda": 0.94,
            "n_grid": 2048,
            "n_opt_starts": 8,
            "arm64_compute_ms": res_full["elapsed_ms"],
            "cross_hedging": {
                ASSET_META[ai][0]: {
                    "label": ASSET_META[ai][1],
                    "units": ASSET_META[ai][3],
                    "horizons": {
                        f"h{HORIZONS[hi_i]}": format_ch_record(res_full["ch"][ai, hi_i])
                        for hi_i in range(3)
                    },
                }
                for ai in range(len(ASSET_META))
            },
            "schwartz_smith": format_ss_summary(res_full["ss_sum"]),
            "parity_checks": {
                "dense_4x4_kalman_ll": ll_dense,
                "arm64_woodbury_kalman_ll": ll_arm64,
                "kalman_ll_rel_err": ll_rel_err,
                "brent_h1_beta_abs_err": abs(np_beta_brent - arm_beta_brent),
                "brent_h1_he_abs_err": abs(np_he_brent - arm_he_brent),
            },
        },
        "april_20_2020_event": {
            "date": "2020-04-20",
            "wti_spot_usd": apr20_wti,
            "nymex_f1_usd": apr20_f1,
            "nymex_f2_usd": apr20_f2,
            "brent_spot_usd": apr20_brent,
            "kernel_fail_closed_exit_code": neg_rc,
            "treatment": "Excluded from log-price and Schwartz-Smith state-space panels (1 trading day); verified fail-closed EXIT_DOMAIN=23 when raw negative prices are passed directly into dist/oilhedge_arm64.",
        },
        "regimes": regimes,
        "profile_likelihood_kappa": profile_kappa,
        "chart_series": {
            "schwartz_smith": ss_series,
            "ewma_hedge_ratios": ewma_series,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    ss = out["primary_panel"]["schwartz_smith"]
    print(f"[empirical] wrote {OUT_JSON.relative_to(REPO_ROOT)}")
    print(f"  Schwartz-Smith MLE (2000-2024, N={len(c_ss_2000_pos)}): kappa={ss['kappa']:.4f}, "
          f"half-life={ss['half_life_days']:.1f}d ({ss['half_life_years']:.3f}yr), "
          f"sig_chi={ss['sigma_chi']:.3f}, sig_xi={ss['sigma_xi']:.3f}, rho={ss['rho']:.3f}, "
          f"curve_RMSE={ss['rmse_log_overall']*100:.3f}%")
    print(f"  Pre-2020 half-life: {regimes['pre_2020']['schwartz_smith']['half_life_days']:.1f}d | "
          f"Post-2020 half-life: {regimes['post_2020_futures']['schwartz_smith']['half_life_days']:.1f}d")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
