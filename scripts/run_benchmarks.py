#!/usr/bin/env python3
"""
Run controlled benchmarks across dist/oilhedge_arm64, dist/oilhedge_c,
dist/oilhedge_c_simd, and a Python/NumPy baseline, plus direct Mode 2
transcendental ULP audit against 60-digit mpmath.

Writes:
  - results/math_ulp_audit.json
  - results/benchmark_results.json
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import mpmath
import numpy as np

from fetch_data import load_series
from run_empirical import ASSET_META, IN_MAGIC, OUT_MAGIC, build_ss_grid, dense_4x4_kalman_ll, pack_mode1

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_ARM64 = REPO_ROOT / "dist" / "oilhedge_arm64"
BIN_C = REPO_ROOT / "dist" / "oilhedge_c"
BIN_C_SIMD = REPO_ROOT / "dist" / "oilhedge_c_simd"
ULP_JSON = REPO_ROOT / "results" / "math_ulp_audit.json"
BENCH_JSON = REPO_ROOT / "results" / "benchmark_results.json"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ulp_error(got: float, exact_mp: mpmath.mpf) -> float:
    ref = float(exact_mp)
    u = math.ldexp(1.0, -1074) if ref == 0.0 else math.ulp(ref)
    return float(abs(mpmath.mpf(got) - exact_mp) / mpmath.mpf(u))


def run_math_ulp_audit() -> Dict[str, Any]:
    """Direct Mode 2 math probe audit of _ln_2d and _exp_2d vs 60-digit mpmath."""
    mpmath.mp.dps = 60
    rng = np.random.default_rng(20261224)

    ln_edge = [
        5e-324,                  # min positive IEEE-754 subnormal (2^-1074)
        1e-320,
        1e-310,
        2.225073858507201e-308,  # max subnormal
        2.2250738585072014e-308, # min normal (2^-1022)
        1e-100,
        0.5,
        math.sqrt(0.5) * (1.0 - 1e-15),
        math.sqrt(0.5),
        1.0 - 1e-12,
        1.0,
        1.0 + 1e-12,
        math.sqrt(2.0),
        2.0,
        math.e,
        100.0,
        1e100,
        1.7976931348623157e308,  # DBL_MAX
    ]
    exp_edge = [
        -745.13,                 # deep subnormal output (~5e-324)
        -745.0,
        -740.0,
        -709.0,
        -708.3964185322641,      # subnormal boundary
        -100.0,
        -1.0,
        -1e-12,
        0.0,
        1e-12,
        0.34657359027997264,
        1.0,
        10.0,
        100.0,
        709.0,
        709.7827,                # near DBL_MAX (~1.79767e308)
        -708.0,
        708.0,
    ]
    n_rand = 2030
    ln_in = np.array(ln_edge + list(np.exp(rng.uniform(-700.0, 700.0, n_rand))), dtype=np.float64)
    exp_in = np.array(exp_edge + list(rng.uniform(-745.13, 709.7827, n_rand)), dtype=np.float64)
    n = len(ln_in)
    assert n == len(exp_in) == 2048

    hdr = struct.pack("<12IdQ", IN_MAGIC, 1, 2, 0, n, 0, 0, 0, 0, 0, 0, 0, 0.0, 0)
    payload = hdr + ln_in.tobytes() + exp_in.tobytes()

    audit_bins: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "probe.bin"
        inp.write_bytes(payload)
        for tag, binp in [("oilhedge_arm64", BIN_ARM64), ("oilhedge_c_simd", BIN_C_SIMD), ("oilhedge_c", BIN_C)]:
            outp = Path(td) / f"{tag}.bin"
            subprocess.check_call([str(binp), str(inp), str(outp)])
            raw = outp.read_bytes()
            oh = struct.unpack_from("<4I2Q4I2Q", raw, 0)
            assert oh[0] == OUT_MAGIC and oh[2] == 2 and oh[3] == 0
            arr = np.frombuffer(raw, dtype=np.float64, offset=64)
            ln_out, exp_out = arr[:n], arr[n:]

            ln_ulps = [ulp_error(float(ln_out[i]), mpmath.log(mpmath.mpf(float(ln_in[i])))) for i in range(n)]
            exp_ulps = [ulp_error(float(exp_out[i]), mpmath.exp(mpmath.mpf(float(exp_in[i])))) for i in range(n)]
            # Normal-only exp ULP (x >= -708.0)
            exp_norm_ulps = [exp_ulps[i] for i in range(n) if exp_in[i] >= -708.0]

            audit_bins[tag] = {
                "n_samples": n,
                "ln_max_ulp": float(max(ln_ulps)),
                "ln_mean_ulp": float(np.mean(ln_ulps)),
                "ln_subnormal_5e_324": {
                    "input": 5e-324,
                    "output": float(ln_out[0]),
                    "ulp": float(ln_ulps[0]),
                },
                "ln_dbl_max": {
                    "input": float(ln_in[17]),
                    "output": float(ln_out[17]),
                    "ulp": float(ln_ulps[17]),
                },
                "exp_max_ulp_full_range": float(max(exp_ulps)),
                "exp_max_ulp_normal_range": float(max(exp_norm_ulps)),
                "exp_mean_ulp": float(np.mean(exp_ulps)),
                "exp_subnormal_neg745_13": {
                    "input": -745.13,
                    "output": float(exp_out[0]),
                    "ulp": float(exp_ulps[0]),
                },
                "exp_near_max_709_7827": {
                    "input": 709.7827,
                    "output": float(exp_out[15]),
                    "ulp": float(exp_ulps[15]),
                },
            }

    return {
        "schema_version": 1,
        "reference": "mpmath (60 decimal digits)",
        "domain_ln": "[5e-324, 1.7976931348623157e+308]",
        "domain_exp": "[-745.13, +709.7827]",
        "binaries": audit_bins,
    }


def python_numpy_baseline_ms(
    fut_p: np.ndarray,
    spot_mat: np.ndarray,
    ss_mats: np.ndarray,
    ss_fut: np.ndarray,
    ss_grid: np.ndarray,
) -> Dict[str, Any]:
    """Measure pure Python/NumPy compute time on a scaled sub-problem and extrapolate fairly."""
    t0 = time.perf_counter()
    # 1. Cross-hedging block bootstrap: 1 asset x 1 horizon x 200 reps (1/150th of full 15x2000)
    log_f = np.log(fut_p)
    log_s = np.log(spot_mat[1])
    ds = np.diff(log_s)
    df = np.diff(log_f)
    n_ret = len(ds)
    L = 21
    n_blocks = (n_ret + L - 1) // L
    ds_w = np.concatenate([ds, ds[:L]])
    df_w = np.concatenate([df, df[:L]])
    rng = np.random.default_rng(42)
    b_sub = 200
    for _ in range(b_sub):
        starts = rng.integers(0, n_ret, size=n_blocks)
        idx = (starts[:, None] + np.arange(L)[None, :]).ravel()
        a = ds_w[idx]
        b = df_w[idx]
        c = np.cov(a, b, ddof=0)
        _ = c[0, 1] / c[1, 1]
    t_boot_sub = (time.perf_counter() - t0) * 1000.0
    t_boot_full_est = t_boot_sub * (15.0 * 2000.0 / b_sub)

    # 2. Schwartz-Smith dense 4x4 NumPy Kalman: measure 4 exact grid evaluations, scale to 2048 + ~1600 NM evals (~3648 evals)
    t1 = time.perf_counter()
    for g in range(4):
        _ = dense_4x4_kalman_ll(ss_fut, ss_mats, ss_grid[g])
    t_ss_4 = (time.perf_counter() - t1) * 1000.0
    # Scalar Nelder-Mead does ~1.4 evals/iter x 150 x 8 ~ 1,680 + 2,048 grid = 3,728 evals
    t_ss_full_est = (t_ss_4 / 4.0) * (2048 + 8 * 150 * 1.4)

    return {
        "measured_boot_sub_ms": t_boot_sub,
        "measured_ss_4evals_ms": t_ss_4,
        "estimated_full_boot_ms": t_boot_full_est,
        "estimated_full_ss_ms": t_ss_full_est,
        "estimated_full_total_ms": t_boot_full_est + t_ss_full_est,
        "note": "Extrapolated from real measured Python/NumPy sub-runs (200/30,000 bootstrap reps + 4/3,728 dense 4x4 Kalman evals) to avoid multi-minute Python wait.",
    }


def run_benchmarks() -> Dict[str, Any]:
    r_fut = [load_series(f"RCLC{i}d.xls") for i in range(1, 5)]
    spots = {k: load_series(f"{k}.csv") for k, _, _, _ in ASSET_META}
    c_ch_pos = sorted(
        d for d in set(r_fut[0]).intersection(*[set(v) for v in spots.values()])
        if r_fut[0][d] > 0 and all(spots[k][d] > 0 for k in spots)
    )
    c_ss_pos = sorted(
        d for d in set.intersection(*[set(x) for x in r_fut])
        if d >= "2000-01-01" and all(x[d] > 0 for x in r_fut)
    )
    fut_p = np.array([r_fut[0][d] for d in c_ch_pos], dtype=np.float64)
    spot_mat = np.array([[spots[k][d] * sc for d in c_ch_pos] for k, _, sc, _ in ASSET_META], dtype=np.float64)
    ss_mats = np.array([1.0 / 12.0, 2.0 / 12.0, 3.0 / 12.0, 4.0 / 12.0], dtype=np.float64)
    ss_fut = np.array([[r_fut[m][d] for m in range(4)] for d in c_ss_pos], dtype=np.float64)
    ss_grid = build_ss_grid(2048)

    payload = pack_mode1(fut_p, spot_mat, ss_mats, ss_fut, ss_grid, n_boot=2000, block_len=21, n_opt_starts=8)

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    n_trials = 7
    results: Dict[str, Any] = {}
    outputs: Dict[str, np.ndarray] = {}

    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "bench_in.bin"
        inp.write_bytes(payload)
        for tag, binp, flags in [
            ("oilhedge_c", BIN_C, "-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize"),
            ("oilhedge_c_simd", BIN_C_SIMD, "-O3 -mcpu=native -DUSE_NEON (<arm_neon.h>)"),
            ("oilhedge_arm64", BIN_ARM64, "Raw Apple Silicon ARM64+NEON Mach-O (zero libc/libm)"),
        ]:
            outp = Path(td) / f"{tag}.bin"
            # 1 warmup run
            subprocess.check_call([str(binp), str(inp), str(outp)])
            compute_ms = []
            wall_ms = []
            ticks_list = []
            cntfrq = 0
            for _ in range(n_trials):
                w0 = time.perf_counter()
                subprocess.check_call([str(binp), str(inp), str(outp)])
                w1 = time.perf_counter()
                raw = outp.read_bytes()
                oh = struct.unpack_from("<4I2Q4I2Q", raw, 0)
                ticks_list.append(int(oh[4]))
                cntfrq = int(oh[5])
                compute_ms.append((oh[4] / oh[5]) * 1000.0)
                wall_ms.append((w1 - w0) * 1000.0)
            outputs[tag] = np.frombuffer(raw, dtype=np.float64, offset=64).copy()
            results[tag] = {
                "binary": str(binp.relative_to(REPO_ROOT)),
                "flags": flags,
                "size_bytes": binp.stat().st_size,
                "sha256": sha256_file(binp),
                "n_trials": n_trials,
                "cntfrq_hz": cntfrq,
                "compute_ms_trials": [round(x, 3) for x in compute_ms],
                "compute_ms_median": float(np.median(compute_ms)),
                "compute_ms_min": float(np.min(compute_ms)),
                "compute_ms_p95": float(np.percentile(compute_ms, 95)),
                "wall_ms_median": float(np.median(wall_ms)),
                "wall_ms_min": float(np.min(wall_ms)),
            }

    # Sub-component timing breakdown (Bootstrap vs Grid vs Nelder-Mead) for arm64 vs c_simd vs c
    breakdown: Dict[str, Dict[str, float]] = {}
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "sub_in.bin"
        outp = Path(td) / "sub_out.bin"
        for tag, binp in [("oilhedge_c", BIN_C), ("oilhedge_c_simd", BIN_C_SIMD), ("oilhedge_arm64", BIN_ARM64)]:
            sub_ms = {}
            for name, nb, ng, ns in [("full", 2000, 2048, 8), ("no_boot", 16, 2048, 8), ("no_grid", 2000, 16, 8), ("base", 16, 16, 1)]:
                p = pack_mode1(fut_p, spot_mat, ss_mats, ss_fut, ss_grid[:ng], n_boot=nb, block_len=21, n_opt_starts=ns)
                inp.write_bytes(p)
                vals = []
                for _ in range(3):
                    subprocess.check_call([str(binp), str(inp), str(outp)])
                    oh = struct.unpack_from("<4I2Q4I2Q", outp.read_bytes(), 0)
                    vals.append((oh[4] / oh[5]) * 1000.0)
                sub_ms[name] = float(np.median(vals))
            boot_ms = max(0.1, sub_ms["full"] - sub_ms["no_boot"])
            grid_ms = max(0.1, sub_ms["full"] - sub_ms["no_grid"])
            nm_and_rest = max(0.1, sub_ms["full"] - boot_ms - grid_ms)
            breakdown[tag] = {
                "block_bootstrap_ms": round(boot_ms, 2),
                "ss_grid_2048_ms": round(grid_ms, 2),
                "ss_nelder_mead_and_ch_ms": round(nm_and_rest, 2),
            }

    py_base = python_numpy_baseline_ms(fut_p, spot_mat, ss_mats, ss_fut, ss_grid)

    med_c = results["oilhedge_c"]["compute_ms_median"]
    med_simd = results["oilhedge_c_simd"]["compute_ms_median"]
    med_arm = results["oilhedge_arm64"]["compute_ms_median"]

    diff_arm_simd = float(np.max(np.abs(outputs["oilhedge_arm64"] - outputs["oilhedge_c_simd"])))
    diff_arm_c = float(np.max(np.abs(outputs["oilhedge_arm64"] - outputs["oilhedge_c"])))
    assert diff_arm_simd < 1e-7 and diff_arm_c < 1e-7

    return {
        "schema_version": 1,
        "hardware": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "os": f"macOS {platform.mac_ver()[0]}",
        },
        "workload": {
            "cross_hedge_obs": len(c_ch_pos),
            "n_assets": len(ASSET_META),
            "horizons": [1, 5, 21],
            "n_boot": 2000,
            "block_len": 21,
            "ss_obs": len(c_ss_pos),
            "ss_grid_points": 2048,
            "ss_nelder_mead_starts": 8,
            "ss_nelder_mead_max_iters": 150,
            "total_output_doubles": int(len(outputs["oilhedge_arm64"])),
        },
        "binaries": results,
        "component_breakdown_ms": breakdown,
        "python_numpy_baseline": py_base,
        "speedups": {
            "arm64_vs_c_scalar": round(med_c / med_arm, 3),
            "arm64_vs_c_simd": round(med_simd / med_arm, 3),
            "c_simd_vs_c_scalar": round(med_c / med_simd, 3),
            "arm64_vs_python_numpy_est": round(py_base["estimated_full_total_ms"] / med_arm, 1),
        },
        "parity": {
            "max_abs_diff_arm64_vs_c_simd": diff_arm_simd,
            "max_abs_diff_arm64_vs_c_scalar": diff_arm_c,
        },
    }


def main() -> int:
    ulp_res = run_math_ulp_audit()
    ULP_JSON.parent.mkdir(parents=True, exist_ok=True)
    ULP_JSON.write_text(json.dumps(ulp_res, indent=2) + "\n", encoding="utf-8")
    a_ulp = ulp_res["binaries"]["oilhedge_arm64"]
    print(f"[ulp] wrote {ULP_JSON.relative_to(REPO_ROOT)}: "
          f"ln_max_ulp={a_ulp['ln_max_ulp']:.3f} (5e-324 ulp={a_ulp['ln_subnormal_5e_324']['ulp']:.3f}), "
          f"exp_max_ulp_normal={a_ulp['exp_max_ulp_normal_range']:.3f}, "
          f"exp_max_ulp_full={a_ulp['exp_max_ulp_full_range']:.3f}")

    bench_res = run_benchmarks()
    BENCH_JSON.write_text(json.dumps(bench_res, indent=2) + "\n", encoding="utf-8")
    sp = bench_res["speedups"]
    b = bench_res["binaries"]
    print(f"[bench] wrote {BENCH_JSON.relative_to(REPO_ROOT)}:")
    print(f"  oilhedge_c      : {b['oilhedge_c']['compute_ms_median']:7.2f} ms median ({b['oilhedge_c']['size_bytes']} B)")
    print(f"  oilhedge_c_simd : {b['oilhedge_c_simd']['compute_ms_median']:7.2f} ms median ({b['oilhedge_c_simd']['size_bytes']} B)")
    print(f"  oilhedge_arm64  : {b['oilhedge_arm64']['compute_ms_median']:7.2f} ms median ({b['oilhedge_arm64']['size_bytes']} B)")
    print(f"  Speedups: {sp['arm64_vs_c_scalar']:.2f}x vs scalar C | {sp['arm64_vs_c_simd']:.2f}x vs NEON C | ~{sp['arm64_vs_python_numpy_est']:.0f}x vs Python/NumPy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
