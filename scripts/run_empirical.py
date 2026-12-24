#!/usr/bin/env python3
"""
Run full empirical crude oil cross-hedging, VaR/ES reduction, April 2020
negative-WTI regime analysis, and Schwartz-Smith (2000) two-factor Kalman
filter MLE using dist/oilhedge_arm64 on real pinned EIA/FRED data.

Key methodological guarantees:
  - Per-asset calendar alignment against NYMEX WTI F1 (RCLC1d.xls) — never
    intersecting all 6 series into a sparse panel with multi-month gaps.
  - Explicit calendar-gap & April 20, 2020 break segment IDs (flags=1) passed
    natively into dist/oilhedge_arm64 so zero returns bridge > 5-calendar-day
    gaps or April 17 -> April 21, 2020.
  - Strict zero look-ahead across all horizons h in {1, 5, 21}: rolling-252d
    and RiskMetrics EWMA hedge ratios at initiation day t only incorporate
    returns finishing on or before day t; static OLS/ECM training ends cleanly
    at orig_i[u] + h <= orig_i[oos_start].
  - Converged multi-start + adaptive multi-restart Schwartz-Smith (2000) MLE
    cross-checked against an independent dense 4x4 NumPy Kalman filter, plus
    observed Fisher information / Hessian & delta-method standard errors for
    kappa, half-life, and rho.

Writes results/empirical_results.json.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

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
MAX_CAL_GAP_DAYS = 5
APR20_DATE = "2020-04-20"

ASSET_META = [
    ("DCOILWTICO", "WTI Cushing Spot", 1.0, "USD/bbl"),
    ("DCOILBRENTEU", "Europe Brent Spot", 1.0, "USD/bbl"),
    ("DHOILNYH", "NY Harbor No. 2 Heating Oil", 42.0, "USD/bbl (42 gal)"),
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


def build_segment_ids(dates: list[str], max_gap_days: int = MAX_CAL_GAP_DAYS) -> tuple[np.ndarray, dict[str, Any]]:
    """Build monotonically non-decreasing segment IDs separating any calendar gap > max_gap_days
    AND explicitly breaking across the excluded April 20, 2020 negative-WTI event."""
    n = len(dates)
    seg = np.zeros(n, dtype=np.float64)
    parsed = [dt.date.fromisoformat(d) for d in dates]
    apr20 = dt.date.fromisoformat(APR20_DATE)
    cur_seg = 0
    n_cal_breaks = 0
    apr20_break = False
    max_gap = 0
    for i in range(1, n):
        gap = (parsed[i] - parsed[i - 1]).days
        if gap > max_gap:
            max_gap = gap
        crossed_apr20 = parsed[i - 1] < apr20 < parsed[i]
        if gap > max_gap_days or crossed_apr20:
            cur_seg += 1
            if gap > max_gap_days:
                n_cal_breaks += 1
            if crossed_apr20:
                apr20_break = True
        seg[i] = float(cur_seg)

    valid_by_h: dict[str, int] = {}
    dropped_by_h: dict[str, int] = {}
    for h in HORIZONS:
        n_raw = n - h
        n_valid = int(np.sum(seg[h:] == seg[:-h]))
        valid_by_h[f"h{h}"] = n_valid
        dropped_by_h[f"h{h}"] = n_raw - n_valid

    stats = {
        "n_obs": n,
        "date_range": [dates[0], dates[-1]],
        "max_gap_days_before_filter": max_gap,
        "calendar_gap_threshold_days": max_gap_days,
        "n_calendar_breaks_gt_threshold": n_cal_breaks,
        "april_20_2020_break_enforced": apr20_break,
        "n_segments": cur_seg + 1,
        "valid_returns_by_horizon": valid_by_h,
        "dropped_gap_returns_by_horizon": dropped_by_h,
    }
    return seg, stats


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
    seg_ids: np.ndarray | None = None,
) -> bytes:
    n_obs = len(fut_p)
    n_assets = spot_mat.shape[0]
    n_ss_obs = ss_fut.shape[0]
    n_grid = ss_grid.shape[0]
    flags = 1 if seg_ids is not None else 0
    hdr = struct.pack(
        "<12IdQ",
        IN_MAGIC,
        1,
        1,
        flags,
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
    parts = [
        hdr,
        np.ascontiguousarray(fut_p, dtype=np.float64).tobytes(),
        np.ascontiguousarray(spot_mat, dtype=np.float64).tobytes(),
        np.ascontiguousarray(ss_mats, dtype=np.float64).tobytes(),
        np.ascontiguousarray(ss_fut, dtype=np.float64).tobytes(),
        np.ascontiguousarray(ss_grid, dtype=np.float64).tobytes(),
    ]
    if seg_ids is not None:
        assert len(seg_ids) == n_obs
        parts.append(np.ascontiguousarray(seg_ids, dtype=np.float64).tobytes())
    return b"".join(parts)


def unpack_mode1(raw: bytes) -> dict[str, Any]:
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


def run_kernel(binary: Path, payload: bytes) -> tuple[int, dict[str, Any] | None]:
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.bin"
        outp = Path(td) / "out.bin"
        inp.write_bytes(payload)
        res = subprocess.run([str(binary), str(inp), str(outp)])
        if res.returncode != 0:
            return res.returncode, None
        return 0, unpack_mode1(outp.read_bytes())


def format_ch_record(rec: np.ndarray) -> dict[str, Any]:
    vu95, eu95, vu99, eu99 = float(rec[17]), float(rec[18]), float(rec[19]), float(rec[20])
    vh95, eh95, vh99, eh99 = float(rec[21]), float(rec[22]), float(rec[23]), float(rec[24])
    vucf95, vhcf95, vucf99, vhcf99 = float(rec[25]), float(rec[26]), float(rec[27]), float(rec[28])
    vo95, eo95 = float(rec[34]), float(rec[35])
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
        "var95_ols_hist": vo95,
        "es95_ols_hist": eo95,
        "var95_unhedged_cf": vucf95,
        "var95_ewma_cf": vhcf95,
        "var99_unhedged_cf": vucf99,
        "var99_ewma_cf": vhcf99,
        "var95_hist_reduction_pct": (1.0 - vh95 / vu95) * 100.0 if vu95 > 0 else 0.0,
        "es95_hist_reduction_pct": (1.0 - eh95 / eu95) * 100.0 if eu95 > 0 else 0.0,
        "var99_hist_reduction_pct": (1.0 - vh99 / vu99) * 100.0 if vu99 > 0 else 0.0,
        "es99_hist_reduction_pct": (1.0 - eh99 / eu99) * 100.0 if eu99 > 0 else 0.0,
        "var95_ols_hist_reduction_pct": (1.0 - vo95 / vu95) * 100.0 if vu95 > 0 else 0.0,
        "es95_ols_hist_reduction_pct": (1.0 - eo95 / eu95) * 100.0 if eu95 > 0 else 0.0,
        "var95_cf_reduction_pct": (1.0 - vhcf95 / vucf95) * 100.0 if vucf95 > 0 else 0.0,
        "boot_beta_ci95": [float(rec[29]), float(rec[30])],
        "boot_he_ci95": [float(rec[31]), float(rec[32])],
        "boot_beta_se": float(rec[33]),
    }


def dense_4x4_kalman_ll(ss_fut: np.ndarray, mats: np.ndarray, th: np.ndarray) -> float:
    """Independent dense 4x4 NumPy Kalman filter (no Woodbury identity) for parity cross-check."""
    dt_yr = 1.0 / 252.0
    kappa, sig_c, lam_c, mu_x, sig_x, rho, mu_xs, sig_m = [float(x) for x in th]
    y = np.log(ss_fut)
    t_len = y.shape[0]
    g1 = math.exp(-kappa * dt_yr)
    g_mat = np.array([[g1, 0.0], [0.0, 1.0]])
    c_vec = np.array([0.0, mu_x * dt_yr])
    w_mat = np.array(
        [
            [(sig_c**2) / (2 * kappa) * (1 - g1**2), (rho * sig_c * sig_x) / kappa * (1 - g1)],
            [(rho * sig_c * sig_x) / kappa * (1 - g1), sig_x**2 * dt_yr],
        ]
    )
    z_mat = np.column_stack([np.exp(-kappa * mats), np.ones(4)])
    d_vec = np.array(
        [
            mu_xs * tm
            - (1 - math.exp(-kappa * tm)) * (lam_c / kappa)
            + 0.5
            * (
                (sig_c**2) / (2 * kappa) * (1 - math.exp(-2 * kappa * tm))
                + sig_x**2 * tm
                + 2 * (rho * sig_c * sig_x) / kappa * (1 - math.exp(-kappa * tm))
            )
            for tm in mats
        ]
    )
    h_mat = (sig_m**2) * np.eye(4)

    x = np.array([0.0, y[0, 3] - d_vec[3]])
    p_mat = np.array([[0.25, 0.0], [0.0, 1.0]])
    ll = 0.0
    c4 = 4.0 * math.log(2.0 * math.pi)
    for t in range(t_len):
        xp = c_vec + g_mat @ x
        q_mat = g_mat @ p_mat @ g_mat.T + w_mat
        v = y[t] - d_vec - z_mat @ xp
        f_mat = z_mat @ q_mat @ z_mat.T + h_mat
        sign, logdet = np.linalg.slogdet(f_mat)
        assert sign > 0
        finv_v = np.linalg.solve(f_mat, v)
        ll += -0.5 * (c4 + logdet + float(v @ finv_v))
        k_gain = q_mat @ z_mat.T @ np.linalg.inv(f_mat)
        x = xp + k_gain @ v
        p_mat = q_mat - k_gain @ z_mat @ q_mat
    return ll


def woodbury_kalman_ll_fast(y_mat: np.ndarray, mats: np.ndarray, th: np.ndarray) -> float:
    """Fast scalar Python Woodbury Kalman filter for central-difference Hessian standard errors."""
    dt_yr = 1.0 / 252.0
    kappa, sig_c, lam_c, mu_x, sig_x, rho, mu_xs, sig_m = [float(x) for x in th]
    g1 = math.exp(-kappa * dt_yr)
    g1_2 = g1 * g1
    w11 = (sig_c * sig_c) / (2.0 * kappa) * (1.0 - g1_2)
    w12 = (rho * sig_c * sig_x) / kappa * (1.0 - g1)
    w22 = sig_x * sig_x * dt_yr
    mu_dt = mu_x * dt_yr
    em = np.exp(-kappa * mats)
    em2 = em * em
    z0, z1, z2, z3 = float(em[0]), float(em[1]), float(em[2]), float(em[3])
    g11 = float(np.sum(em2))
    g12 = float(np.sum(em))
    var_m = (
        (sig_c**2) / (2.0 * kappa) * (1.0 - em2)
        + (sig_x**2) * mats
        + 2.0 * (rho * sig_c * sig_x) / kappa * (1.0 - em)
    )
    d = mu_xs * mats - (1.0 - em) * (lam_c / kappa) + 0.5 * var_m
    d0, d1, d2, d3 = float(d[0]), float(d[1]), float(d[2]), float(d[3])
    s2 = sig_m * sig_m
    tau = 1.0 / s2
    b11, b12, b22 = tau * g11, tau * g12, tau * 4.0
    det_b = b11 * b22 - b12 * b12
    c0 = 4.0 * math.log(2.0 * math.pi) + 4.0 * math.log(s2)
    chi = 0.0
    xi = float(y_mat[0, 3] - d3)
    p11, p12, p22 = 0.25, 0.0, 1.0
    ll = 0.0
    for t in range(y_mat.shape[0]):
        cp = g1 * chi
        xp = xi + mu_dt
        q11 = g1_2 * p11 + w11
        q12 = g1 * p12 + w12
        q22 = p22 + w22
        yt = y_mat[t]
        v0 = yt[0] - d0 - z0 * cp - xp
        v1 = yt[1] - d1 - z1 * cp - xp
        v2 = yt[2] - d2 - z2 * cp - xp
        v3 = yt[3] - d3 - z3 * cp - xp
        vv = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
        u1 = tau * (z0 * v0 + z1 * v1 + z2 * v2 + z3 * v3)
        u2 = tau * (v0 + v1 + v2 + v3)
        det_q = q11 * q22 - q12 * q12
        delta = 1.0 + b11 * q11 + 2.0 * b12 * q12 + b22 * q22 + det_b * det_q
        if delta <= 1e-30:
            return -1e30
        inv_d = 1.0 / delta
        p11 = (q11 + b22 * det_q) * inv_d
        p12 = (q12 - b12 * det_q) * inv_d
        p22 = (q22 + b11 * det_q) * inv_d
        dc = p11 * u1 + p12 * u2
        dx = p12 * u1 + p22 * u2
        chi = cp + dc
        xi = xp + dx
        quad = tau * vv - (u1 * dc + u2 * dx)
        ll += -0.5 * (c0 + math.log(delta) + quad)
    return ll


def compute_ss_hessian_se(ss_fut: np.ndarray, mats: np.ndarray, th: np.ndarray) -> dict[str, Any]:
    """Compute observed Fisher information (-Hessian), gradient norm, and delta-method SEs."""
    y_mat = np.log(ss_fut)
    h_step = np.array([1e-4, 1e-4, 1e-3, 1e-3, 1e-4, 1e-4, 1e-3, 1e-5], dtype=np.float64)
    f0 = woodbury_kalman_ll_fast(y_mat, mats, th)
    grad = np.zeros(8, dtype=np.float64)
    hess = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        ei = np.zeros(8)
        ei[i] = h_step[i]
        fp = woodbury_kalman_ll_fast(y_mat, mats, th + ei)
        fm = woodbury_kalman_ll_fast(y_mat, mats, th - ei)
        grad[i] = (fp - fm) / (2.0 * h_step[i])
        hess[i, i] = (fp - 2.0 * f0 + fm) / (h_step[i] ** 2)
        for j in range(i + 1, 8):
            ej = np.zeros(8)
            ej[j] = h_step[j]
            fpp = woodbury_kalman_ll_fast(y_mat, mats, th + ei + ej)
            fpm = woodbury_kalman_ll_fast(y_mat, mats, th + ei - ej)
            fmp = woodbury_kalman_ll_fast(y_mat, mats, th - ei + ej)
            fmm = woodbury_kalman_ll_fast(y_mat, mats, th - ei - ej)
            hess[i, j] = hess[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * h_step[i] * h_step[j])

    info = -hess
    eigvals = np.linalg.eigvalsh(info)
    assert eigvals[0] > 0.0, f"Observed Fisher information not positive-definite: min_eig={eigvals[0]}"
    cov = np.linalg.inv(info)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    kappa = float(th[0])
    hl_days = 252.0 * math.log(2.0) / kappa
    se_hl_days = (hl_days / kappa) * float(se[0])
    return {
        "hessian_min_eig": float(eigvals[0]),
        "grad_inf_norm": float(np.max(np.abs(grad))),
        "se_kappa": float(se[0]),
        "se_sigma_chi": float(se[1]),
        "se_lambda_chi": float(se[2]),
        "se_mu_xi": float(se[3]),
        "se_sigma_xi": float(se[4]),
        "se_rho": float(se[5]),
        "se_mu_xi_star": float(se[6]),
        "se_sigma_meas": float(se[7]),
        "se_half_life_days_delta": float(se_hl_days),
        "ci95_kappa": [kappa - 1.96 * float(se[0]), kappa + 1.96 * float(se[0])],
        "ci95_half_life_days_delta": [hl_days - 1.96 * se_hl_days, hl_days + 1.96 * se_hl_days],
        "ci95_rho": [float(th[5]) - 1.96 * float(se[5]), float(th[5]) + 1.96 * float(se[5])],
    }


def format_ss_summary(ss: np.ndarray, se_info: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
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
    if se_info is not None:
        out["standard_errors"] = se_info
    return out


def verify_causal_numpy_parity(
    fut_p: np.ndarray,
    spot_p: np.ndarray,
    seg_ids: np.ndarray,
    arm_ch: np.ndarray,
    lam: float = 0.94,
) -> dict[str, float]:
    """Independently cross-check causal h=1 and h=21 OLS + RiskMetrics EWMA against ARM64."""
    log_f = np.log(fut_p)
    log_s = np.log(spot_p)
    max_ols_err = 0.0
    max_ewma_err = 0.0
    for hi, h in enumerate(HORIZONS):
        n_raw = len(fut_p) - h
        mask = seg_ids[h:] == seg_ids[:-h]
        orig_i = np.nonzero(mask)[0]
        ds = log_s[orig_i + h] - log_s[orig_i]
        df = log_f[orig_i + h] - log_f[orig_i]
        n_ret = len(ds)
        w = 252
        min_day = int(orig_i[w - 1]) + h
        warm_idx = int(np.searchsorted(orig_i, min_day, side="left"))
        warm_idx = max(warm_idx, w)
        split = (n_ret * 6) // 10
        oos_start = max(split, warm_idx)
        oos_day = int(orig_i[oos_start])
        n_train = int(np.sum((orig_i[:oos_start] + h) <= oos_day))

        c_tr = np.cov(ds[:n_train], df[:n_train], ddof=0)
        beta_tr = float(c_tr[0, 1] / c_tr[1, 1])
        r_u = ds[oos_start:]
        r_o = r_u - beta_tr * df[oos_start:]
        he_ols_oos = float(1.0 - np.var(r_o) / np.var(r_u))
        max_ols_err = max(max_ols_err, abs(he_ols_oos - float(arm_ch[hi, 3])))

        c_w = np.cov(ds[:w], df[:w], ddof=0)
        s_ff = max(float(c_w[1, 1]), 1e-12)
        s_sf = float(c_w[0, 1])
        upd = w
        r_ew = []
        for v in range(warm_idx, n_ret):
            cur_day = int(orig_i[v])
            while upd < v and int(orig_i[upd]) + h <= cur_day:
                s_ff = max(lam * s_ff + (1.0 - lam) * (df[upd] * df[upd]), 1e-12)
                s_sf = lam * s_sf + (1.0 - lam) * (ds[upd] * df[upd])
                upd += 1
            if v >= oos_start:
                b_ew = s_sf / s_ff
                r_ew.append(ds[v] - b_ew * df[v])
        he_ew_oos = float(1.0 - np.var(r_ew) / np.var(r_u))
        max_ewma_err = max(max_ewma_err, abs(he_ew_oos - float(arm_ch[hi, 13])))
    return {"max_ols_he_oos_abs_err": max_ols_err, "max_ewma_he_oos_abs_err": max_ewma_err}


def main() -> int:
    r_fut = [load_series(f"RCLC{i}d.xls") for i in range(1, 5)]
    spots = {k: load_series(f"{k}.csv") for k, _, _, _ in ASSET_META}
    ss_mats = np.array([1.0 / 12.0, 2.0 / 12.0, 3.0 / 12.0, 4.0 / 12.0], dtype=np.float64)
    ss_grid = build_ss_grid(2048)

    # 1. Inspect April 20, 2020 negative WTI event & verify ARM64 fail-closed domain guard
    apr20_wti = spots["DCOILWTICO"][APR20_DATE]
    apr20_f1 = r_fut[0][APR20_DATE]
    apr20_f2 = r_fut[1][APR20_DATE]
    apr20_brent = spots["DCOILBRENTEU"][APR20_DATE]

    c_ss_2000_all = sorted(d for d in set.intersection(*[set(x) for x in r_fut]) if d >= "2000-01-01")
    c_ss_2000_pos = [d for d in c_ss_2000_all if all(x[d] > 0 for x in r_fut)]
    ss_fut_full = np.array([[r_fut[m][d] for m in range(4)] for d in c_ss_2000_pos], dtype=np.float64)
    _, ss_gap_stats = build_segment_ids(c_ss_2000_pos)

    # Raw April 20, 2020 inclusion -> MUST exit 23 (EXIT_DOMAIN)
    wti_all = sorted(set(r_fut[0]).intersection(spots["DCOILWTICO"]))
    neg_idx = wti_all.index(APR20_DATE)
    raw_slice = wti_all[neg_idx - 200 : neg_idx + 120]
    neg_payload = pack_mode1(
        np.array([r_fut[0][d] for d in raw_slice], dtype=np.float64),
        np.array([[spots["DCOILWTICO"][d] for d in raw_slice]], dtype=np.float64),
        ss_mats,
        ss_fut_full[:128],
        ss_grid[:16],
        n_boot=16,
        n_opt_starts=1,
    )
    neg_rc, _ = run_kernel(BIN_ARM64, neg_payload)
    assert neg_rc == 23, f"Expected EXIT_DOMAIN (23) on April 20 2020 negative WTI, got {neg_rc}"
    print(
        f"[empirical] April 20, 2020 raw negative WTI (spot={apr20_wti}, F1={apr20_f1}, Brent={apr20_brent}) "
        f"-> ARM64 exit={neg_rc} (fail-closed domain guard OK)"
    )

    # 2. Primary Per-Asset Calendar-Aligned Cross-Hedging Panels (individually aligned with RCLC1, flags=1)
    # Also run full Schwartz-Smith MLE on the first asset call to get exact full-sample state & profile LL!
    per_asset_ch: dict[str, Any] = {}
    ewma_chart_series: dict[str, Any] = {}
    ss_full_res: dict[str, Any] | None = None
    max_causal_ols_err = 0.0
    max_causal_ewma_err = 0.0
    dummy_ss_fut = ss_fut_full[-128:]
    dummy_ss_grid = ss_grid[:16]

    for ai, (key, label, scale, units) in enumerate(ASSET_META):
        dates_pos = sorted(
            d for d in set(r_fut[0]).intersection(spots[key]) if r_fut[0][d] > 0 and spots[key][d] > 0
        )
        seg_ids, panel_stats = build_segment_ids(dates_pos)
        fut_p = np.array([r_fut[0][d] for d in dates_pos], dtype=np.float64)
        spot_p = np.array([spots[key][d] * scale for d in dates_pos], dtype=np.float64)

        use_full_ss = ai == 0
        payload = pack_mode1(
            fut_p,
            spot_p[None, :],
            ss_mats,
            ss_fut_full if use_full_ss else dummy_ss_fut,
            ss_grid if use_full_ss else dummy_ss_grid,
            n_boot=2000,
            block_len=21,
            n_opt_starts=8 if use_full_ss else 1,
            seg_ids=seg_ids,
        )
        rc, res = run_kernel(BIN_ARM64, payload)
        assert rc == 0 and res is not None
        if use_full_ss:
            ss_full_res = res

        # Also run L=42 (2*h) circular block bootstrap sensitivity for h=21 overlapping returns!
        payload_l42 = pack_mode1(
            fut_p,
            spot_p[None, :],
            ss_mats,
            dummy_ss_fut,
            dummy_ss_grid,
            n_boot=2000,
            block_len=42,
            n_opt_starts=1,
            seg_ids=seg_ids,
        )
        rc42, res42 = run_kernel(BIN_ARM64, payload_l42)
        assert rc42 == 0 and res42 is not None

        # Independent causal NumPy cross-check across all 3 horizons
        p_err = verify_causal_numpy_parity(fut_p, spot_p, seg_ids, res["ch"][0])
        assert p_err["max_ols_he_oos_abs_err"] < 1e-12
        assert p_err["max_ewma_he_oos_abs_err"] < 1e-12
        max_causal_ols_err = max(max_causal_ols_err, p_err["max_ols_he_oos_abs_err"])
        max_causal_ewma_err = max(max_causal_ewma_err, p_err["max_ewma_he_oos_abs_err"])

        horizons_out: dict[str, Any] = {}
        for hi, h in enumerate(HORIZONS):
            h_rec = format_ch_record(res["ch"][0, hi])
            h_rec["valid_returns"] = panel_stats["valid_returns_by_horizon"][f"h{h}"]
            h_rec["dropped_gap_returns"] = panel_stats["dropped_gap_returns_by_horizon"][f"h{h}"]
            if h == 21:
                rec42 = format_ch_record(res42["ch"][0, hi])
                h_rec["boot_beta_ci95_L42"] = rec42["boot_beta_ci95"]
                h_rec["boot_he_ci95_L42"] = rec42["boot_he_ci95"]
                h_rec["boot_beta_se_L42"] = rec42["boot_beta_se"]
            horizons_out[f"h{h}"] = h_rec

        per_asset_ch[key] = {
            "label": label,
            "units": units,
            "panel_stats": panel_stats,
            "horizons": horizons_out,
        }

        # Store 2000-2024 causal daily RiskMetrics EWMA path for Panel C (every 5th obs, plus exact min/max)
        if key != "DCOILWTICO":
            start_2000 = next(i for i, d in enumerate(dates_pos) if d >= "2000-01-01")
            path_2000 = res["ewma_path"][0, start_2000:]
            dates_2000 = dates_pos[start_2000:]
            idx_keep = sorted(
                set(range(0, len(dates_2000), 5))
                | {int(np.argmin(path_2000)), int(np.argmax(path_2000)), len(dates_2000) - 1}
            )
            ewma_chart_series[key] = {
                "label": label,
                "dates": [dates_2000[i] for i in idx_keep],
                "values": [float(path_2000[i]) for i in idx_keep],
                "min": float(np.min(path_2000)),
                "max": float(np.max(path_2000)),
            }

    assert ss_full_res is not None
    mle_th_full = ss_full_res["ss_sum"][:8]
    ll_dense_full = dense_4x4_kalman_ll(ss_fut_full, ss_mats, mle_th_full)
    ll_arm64_full = float(ss_full_res["ss_sum"][8])
    ll_rel_err_full = abs(ll_arm64_full - ll_dense_full) / abs(ll_dense_full)
    assert ll_rel_err_full < 1e-11, f"Dense 4x4 Kalman parity mismatch: arm64={ll_arm64_full}, dense={ll_dense_full}"
    se_full = compute_ss_hessian_se(ss_fut_full, ss_mats, mle_th_full)
    print(
        f"[empirical] Full parity OK: dense 4x4 KF rel_err={ll_rel_err_full:.2e}, "
        f"causal OLS err={max_causal_ols_err:.2e}, causal EWMA err={max_causal_ewma_err:.2e}"
    )

    # 3. Pre-2020 (2000-01-04..2019-12-31) vs Post-2020 (2020-05-01..2024-04-05) Schwartz-Smith Regimes
    # (Plus WTI Spot per-asset cross-hedge stats for reference)
    regimes: dict[str, Any] = {}
    wti_pos = sorted(
        d for d in set(r_fut[0]).intersection(spots["DCOILWTICO"]) if r_fut[0][d] > 0 and spots["DCOILWTICO"][d] > 0
    )
    for rname, lo, hi in [
        ("pre_2020", "2000-01-01", "2019-12-31"),
        ("post_2020_futures", "2020-05-01", "2024-04-05"),
    ]:
        d_ss = [d for d in c_ss_2000_pos if lo <= d <= hi]
        sf = np.array([[r_fut[m][d] for m in range(4)] for d in d_ss], dtype=np.float64)
        _, r_ss_stats = build_segment_ids(d_ss)

        # Pass valid per-asset WTI slice for the regime
        d_ch = [d for d in wti_pos if lo <= d <= hi]
        seg_r, _ = build_segment_ids(d_ch)
        fp_r = np.array([r_fut[0][d] for d in d_ch], dtype=np.float64)
        sp_r = np.array([[spots["DCOILWTICO"][d] for d in d_ch]], dtype=np.float64)
        rc_r, res_r = run_kernel(
            BIN_ARM64,
            pack_mode1(fp_r, sp_r, ss_mats, sf, ss_grid, n_boot=16, block_len=21, n_opt_starts=8, seg_ids=seg_r),
        )
        assert rc_r == 0 and res_r is not None
        th_r = res_r["ss_sum"][:8]
        ll_dense_r = dense_4x4_kalman_ll(sf, ss_mats, th_r)
        rel_err_r = abs(float(res_r["ss_sum"][8]) - ll_dense_r) / abs(ll_dense_r)
        assert rel_err_r < 1e-11
        se_r = compute_ss_hessian_se(sf, ss_mats, th_r)
        regimes[rname] = {
            "ss_date_range": [d_ss[0], d_ss[-1]],
            "ss_n_obs": len(d_ss),
            "ss_panel_stats": r_ss_stats,
            "dense_4x4_kalman_ll": ll_dense_r,
            "kalman_ll_rel_err": rel_err_r,
            "schwartz_smith": format_ss_summary(res_r["ss_sum"], se_r),
        }

    # 4. Latest 2024-04-08..2026-12-22 FRED Spot Continuation Regime (per-asset aligned against DCOILWTICO)
    cont_ch: dict[str, Any] = {}
    for key, label, scale, units in ASSET_META[1:]:
        d_24 = sorted(
            d
            for d in set(spots["DCOILWTICO"]).intersection(spots[key])
            if d >= "2024-04-08" and spots["DCOILWTICO"][d] > 0 and spots[key][d] > 0
        )
        seg_24, stats_24 = build_segment_ids(d_24)
        fp_24 = np.array([spots["DCOILWTICO"][d] for d in d_24], dtype=np.float64)
        sp_24 = np.array([[spots[key][d] * scale for d in d_24]], dtype=np.float64)
        rc_24, res_24 = run_kernel(
            BIN_ARM64,
            pack_mode1(fp_24, sp_24, ss_mats, dummy_ss_fut, dummy_ss_grid, n_boot=2000, block_len=21, n_opt_starts=1, seg_ids=seg_24),
        )
        assert rc_24 == 0 and res_24 is not None
        cont_ch[key] = {
            "label": label,
            "units": units,
            "panel_stats": stats_24,
            "horizons": {f"h{HORIZONS[hi]}": format_ch_record(res_24["ch"][0, hi]) for hi in range(3)},
        }

    regimes["post_2024_spot_proxy_2026"] = {
        "note": "EIA halted daily NYMEX RCLC1..4 updates on 2024-04-05; FRED/EIA spot series continue through 2026-12-22. Each benchmark is aligned individually against DCOILWTICO WTI Spot with gap filtering (flags=1).",
        "cross_hedging": cont_ch,
    }

    # Profile-likelihood curve over kappa
    kappas_grid = np.geomspace(0.3, 6.0, 16)
    gll_4d = ss_full_res["ss_gll"].reshape(16, 8, 4, 4)
    profile_kappa = [
        {
            "kappa": float(kappas_grid[i]),
            "half_life_days": float(252.0 * math.log(2.0) / kappas_grid[i]),
            "max_ll": float(np.max(gll_4d[i])),
        }
        for i in range(16)
    ]

    stride_ss = 5
    f1_sub = ss_fut_full[::stride_ss, 0]
    eq_sub = np.exp(ss_full_res["xi_filt"][::stride_ss])
    ss_series = {
        "dates": c_ss_2000_pos[::stride_ss],
        "f1_usd": [float(x) for x in f1_sub],
        "f4_usd": [float(x) for x in ss_fut_full[::stride_ss, 3]],
        "eq_price_exp_xi_usd": [float(x) for x in eq_sub],
        "dollar_spread_usd": [float(f1_sub[i] - eq_sub[i]) for i in range(len(f1_sub))],
        "short_term_chi_log": [float(x) for x in ss_full_res["chi_filt"][::stride_ss]],
    }

    out = {
        "schema_version": 2,
        "methodology": {
            "causal_look_ahead_rule": "At initiation day orig_i[v] for horizon h in {1, 5, 21}, rolling-252d and RiskMetrics EWMA hedge ratios only incorporate returns u with orig_i[u] + h <= orig_i[v] (h-1 step lag on contiguous data); static OLS/ECM training strictly uses orig_i[j] + h <= orig_i[oos_start] with zero overlap.",
            "calendar_gap_rule": f"Each spot benchmark is aligned individually against NYMEX WTI F1 (RCLC1d.xls). Any return spanning a calendar gap > {MAX_CAL_GAP_DAYS} days or crossing the excluded 2020-04-20 negative-WTI break is dropped natively inside the kernel via flags=1 segment IDs.",
            "front_contract_roll_convention": "U.S. EIA RCLC1..RCLC4 are unadjusted nearby rolling NYMEX WTI contracts (rolling shortly before delivery expiration) modeled with fixed nominal maturities T_m = m/12 yr following EIA contract definitions.",
            "bootstrap_block_length_note": "Primary block bootstrap uses L=21 trading days (B=2,000); for h=21 overlapping monthly returns, L=21 equals the return overlap length so intervals can be narrow. We additionally report L=42 (2*h) bootstrap CIs for h=21.",
            "model_naming": {
                "DHOILNYH": "NY Harbor No. 2 Heating Oil (distinct from ULSD series DDFUELNYH)",
                "dynamic_hedge_estimator": "RiskMetrics EWMA covariance ratio (lambda=0.94, no separate DCC recursion)",
            },
        },
        "primary_panel": {
            "alignment_mode": "per_asset_individual_against_RCLC1",
            "ss_date_range": [c_ss_2000_pos[0], c_ss_2000_pos[-1]],
            "ss_n_obs": len(c_ss_2000_pos),
            "ss_panel_stats": ss_gap_stats,
            "n_boot": 2000,
            "block_len": 21,
            "block_len_h21_sensitivity": 42,
            "ewma_lambda": 0.94,
            "n_grid": 2048,
            "n_opt_starts": 8,
            "cross_hedging": per_asset_ch,
            "schwartz_smith": format_ss_summary(ss_full_res["ss_sum"], se_full),
            "parity_checks": {
                "dense_4x4_kalman_ll": ll_dense_full,
                "arm64_woodbury_kalman_ll": ll_arm64_full,
                "kalman_ll_rel_err": ll_rel_err_full,
                "max_causal_ols_he_oos_abs_err": max_causal_ols_err,
                "max_causal_ewma_he_oos_abs_err": max_causal_ewma_err,
            },
        },
        "april_20_2020_event": {
            "date": APR20_DATE,
            "wti_spot_usd": apr20_wti,
            "nymex_f1_usd": apr20_f1,
            "nymex_f2_usd": apr20_f2,
            "brent_spot_usd": apr20_brent,
            "kernel_fail_closed_exit_code": neg_rc,
            "treatment": "Excluded from log-price and Schwartz-Smith panels (1 trading day); an explicit segment break separates 2020-04-17 from 2020-04-21 so zero returns bridge the negative-price event. Raw negative prices fail closed with EXIT_DOMAIN=23.",
        },
        "regimes": regimes,
        "profile_likelihood_kappa": profile_kappa,
        "chart_series": {
            "schwartz_smith": ss_series,
            "ewma_hedge_ratios": ewma_chart_series,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    ss = out["primary_panel"]["schwartz_smith"]
    ss_pre = regimes["pre_2020"]["schwartz_smith"]
    ss_post = regimes["post_2020_futures"]["schwartz_smith"]
    print(f"[empirical] wrote {OUT_JSON.relative_to(REPO_ROOT)}")
    print(
        f"  Full     (N={len(c_ss_2000_pos)}): LL={ss['ll_mle']:.2f} | "
        f"kappa={ss['kappa']:.4f}±{ss['standard_errors']['se_kappa']:.4f}, "
        f"t1/2={ss['half_life_days']:.1f}±{ss['standard_errors']['se_half_life_days_delta']:.1f}d, "
        f"rho={ss['rho']:+.3f}±{ss['standard_errors']['se_rho']:.3f}"
    )
    print(
        f"  Pre-2020 (N={regimes['pre_2020']['ss_n_obs']}): LL={ss_pre['ll_mle']:.2f} | "
        f"kappa={ss_pre['kappa']:.4f}±{ss_pre['standard_errors']['se_kappa']:.4f}, "
        f"t1/2={ss_pre['half_life_days']:.1f}±{ss_pre['standard_errors']['se_half_life_days_delta']:.1f}d, "
        f"rho={ss_pre['rho']:+.3f}±{ss_pre['standard_errors']['se_rho']:.3f}"
    )
    print(
        f"  Post-2020(N={regimes['post_2020_futures']['ss_n_obs']}): LL={ss_post['ll_mle']:.2f} | "
        f"kappa={ss_post['kappa']:.4f}±{ss_post['standard_errors']['se_kappa']:.4f}, "
        f"t1/2={ss_post['half_life_days']:.1f}±{ss_post['standard_errors']['se_half_life_days_delta']:.1f}d, "
        f"rho={ss_post['rho']:+.3f}±{ss_post['standard_errors']['se_rho']:.3f}"
    )
    print("  Corrected h=21 OOS HE (OLS vs RiskMetrics EWMA):")
    for k, _, _, _ in ASSET_META:
        h21 = per_asset_ch[k]["horizons"]["h21"]
        print(
            f"    {k:14s} (N={per_asset_ch[k]['panel_stats']['n_obs']:4d}, valid_h21={h21['valid_returns']:4d}): "
            f"OLS={h21['he_ols_oos']*100:5.1f}% | EWMA={h21['he_ewma_oos']*100:5.1f}% | "
            f"VaR95 red OLS={h21['var95_ols_hist_reduction_pct']:5.1f}% EWMA={h21['var95_hist_reduction_pct']:5.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
