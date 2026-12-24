#!/usr/bin/env python3
"""
Run controlled, 100% matched benchmarks across dist/oilhedge_arm64,
dist/oilhedge_c, dist/oilhedge_c_simd, and a Python/NumPy baseline, plus an
expanded 4,096-point Mode 2 transcendental ULP audit against 90-digit mpmath.

Writes:
  - results/math_ulp_audit.json
  - results/benchmark_results.json
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import mpmath
import numpy as np

from build_asm import audit_disassembly
from fetch_data import load_series
from run_empirical import (
    ASSET_META,
    IN_MAGIC,
    OUT_MAGIC,
    build_segment_ids,
    build_ss_grid,
    dense_4x4_kalman_ll,
    pack_mode1,
    unpack_mode1,
)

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


def run_math_ulp_audit() -> dict[str, Any]:
    """Expanded 4,096-point Mode 2 math probe audit of _ln_2d and _exp_2d vs 90-digit mpmath,
    explicitly covering dense near-1.0 clusters and deep subnormal/overflow edges."""
    mpmath.mp.dps = 90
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
        1.01556588845655,        # known high-ULP near-1.0 stress point
        math.sqrt(2.0),
        2.0,
        math.e,
        100.0,
        1e100,
        1.7976931348623157e308,  # DBL_MAX
        1.0 + 1e-6,
    ]
    exp_edge = [
        -745.13,                 # deep subnormal output (~5e-324)
        -745.0,
        -740.0,
        -709.0,
        -708.3964185322641,      # subnormal boundary
        -466.86837214007784,     # known high-ULP split-k / Cody-Waite stress point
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
        -0.34657359027997264,
    ]
    # Build 4,096 total samples:
    #   20 edge + 1,500 log-uniform full range + 1,500 dense near-1.0 [0.5, 2.0] + 1,076 ultra-close [0.98, 1.02]
    ln_full = list(np.exp(rng.uniform(-700.0, 700.0, 1500)))
    ln_near1 = list(rng.uniform(0.5, 2.0, 1500)) + list(rng.uniform(0.98, 1.02, 1076))
    ln_in = np.array(ln_edge + ln_full + ln_near1, dtype=np.float64)

    exp_in = np.array(
        exp_edge
        + list(rng.uniform(-745.13, 709.7827, 2576))
        + list(rng.uniform(-10.0, 10.0, 1500)),
        dtype=np.float64,
    )
    n = len(ln_in)
    assert n == len(exp_in) == 4096

    hdr = struct.pack("<12IdQ", IN_MAGIC, 1, 2, 0, n, 0, 0, 0, 0, 0, 0, 0, 0.0, 0)
    payload = hdr + ln_in.tobytes() + exp_in.tobytes()

    audit_bins: dict[str, Any] = {}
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
            exp_norm_ulps = [exp_ulps[i] for i in range(n) if exp_in[i] >= -708.0]
            ln_near1_ulps = ln_ulps[20 + 1500 :]
            ln_full_ulps = ln_ulps[20 : 20 + 1500]
            ln_max_idx = int(np.argmax(ln_ulps))
            exp_max_idx = int(np.argmax(exp_ulps))

            audit_bins[tag] = {
                "n_samples": n,
                "ln_max_ulp": float(max(ln_ulps)),
                "ln_max_ulp_input": float(ln_in[ln_max_idx]),
                "ln_mean_ulp_all": float(np.mean(ln_ulps)),
                "ln_mean_ulp_log_uniform": float(np.mean(ln_full_ulps)),
                "ln_mean_ulp_near_one": float(np.mean(ln_near1_ulps)),
                "ln_subnormal_5e_324": {
                    "input": 5e-324,
                    "output": float(ln_out[0]),
                    "ulp": float(ln_ulps[0]),
                },
                "ln_dbl_max": {
                    "input": float(ln_in[18]),
                    "output": float(ln_out[18]),
                    "ulp": float(ln_ulps[18]),
                },
                "exp_max_ulp_full_range": float(max(exp_ulps)),
                "exp_max_ulp_input": float(exp_in[exp_max_idx]),
                "exp_max_ulp_normal_range": float(max(exp_norm_ulps)),
                "exp_mean_ulp_all": float(np.mean(exp_ulps)),
                "exp_subnormal_neg745_13": {
                    "input": -745.13,
                    "output": float(exp_out[0]),
                    "ulp": float(exp_ulps[0]),
                },
                "exp_near_max_709_7827": {
                    "input": 709.7827,
                    "output": float(exp_out[16]),
                    "ulp": float(exp_ulps[16]),
                },
            }

    return {
        "schema_version": 2,
        "reference": "mpmath (90 decimal digits)",
        "note": "Identical 8-term minimax ln polynomial is used in Mode 2, log-price conversion, and Schwartz-Smith Kalman filter across all 3 binaries. Sample includes 2,576 dense near-1.0 points where ln ULP peaks.",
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
) -> dict[str, Any]:
    """Measure pure Python/NumPy compute time on a scaled sub-problem and extrapolate fairly."""
    t0 = time.perf_counter()
    log_f = np.log(fut_p)
    log_s = np.log(spot_mat[1])
    ds = np.diff(log_s)
    df = np.diff(log_f)
    n_ret = len(ds)
    block_l = 21
    n_blocks = (n_ret + block_l - 1) // block_l
    ds_w = np.concatenate([ds, ds[:block_l]])
    df_w = np.concatenate([df, df[:block_l]])
    rng = np.random.default_rng(42)
    b_sub = 200
    for _ in range(b_sub):
        starts = rng.integers(0, n_ret, size=n_blocks)
        idx = (starts[:, None] + np.arange(block_l)[None, :]).ravel()
        a = ds_w[idx]
        b = df_w[idx]
        c = np.cov(a, b, ddof=0)
        _ = c[0, 1] / c[1, 1]
    t_boot_sub = (time.perf_counter() - t0) * 1000.0
    t_boot_full_est = t_boot_sub * (15.0 * 2000.0 / b_sub)

    t1 = time.perf_counter()
    for g in range(4):
        _ = dense_4x4_kalman_ll(ss_fut, ss_mats, ss_grid[g])
    t_ss_4 = (time.perf_counter() - t1) * 1000.0
    # 2,048 grid evals + ~2,800 multi-start + adaptive-restart Nelder-Mead evals
    t_ss_full_est = (t_ss_4 / 4.0) * (2048 + 2800)

    return {
        "measured_boot_sub_ms": t_boot_sub,
        "measured_ss_4evals_ms": t_ss_4,
        "estimated_full_boot_ms": t_boot_full_est,
        "estimated_full_ss_ms": t_ss_full_est,
        "estimated_full_total_ms": t_boot_full_est + t_ss_full_est,
        "note": "Extrapolated from real measured Python/NumPy sub-runs (200/30,000 bootstrap reps + 4/4,848 dense 4x4 Kalman evals).",
    }


def run_benchmarks() -> dict[str, Any]:
    r_fut = [load_series(f"RCLC{i}d.xls") for i in range(1, 5)]
    spots = {k: load_series(f"{k}.csv") for k, _, _, _ in ASSET_META}
    # Benchmark workload: 5-asset positive panel with gap segment IDs (flags=1) + full 2000-2024 SS curve
    c_ch_pos = sorted(
        d
        for d in set(r_fut[0]).intersection(*[set(v) for v in spots.values()])
        if r_fut[0][d] > 0 and all(spots[k][d] > 0 for k in spots)
    )
    seg_ids, _ = build_segment_ids(c_ch_pos)
    c_ss_pos = sorted(
        d for d in set.intersection(*[set(x) for x in r_fut]) if d >= "2000-01-01" and all(x[d] > 0 for x in r_fut)
    )
    fut_p = np.array([r_fut[0][d] for d in c_ch_pos], dtype=np.float64)
    spot_mat = np.array([[spots[k][d] * sc for d in c_ch_pos] for k, _, sc, _ in ASSET_META], dtype=np.float64)
    ss_mats = np.array([1.0 / 12.0, 2.0 / 12.0, 3.0 / 12.0, 4.0 / 12.0], dtype=np.float64)
    ss_fut = np.array([[r_fut[m][d] for m in range(4)] for d in c_ss_pos], dtype=np.float64)
    ss_grid = build_ss_grid(2048)

    payload = pack_mode1(
        fut_p, spot_mat, ss_mats, ss_fut, ss_grid, n_boot=2000, block_len=21, n_opt_starts=8, seg_ids=seg_ids
    )

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    dis = subprocess.check_output(["otool", "-tV", str(BIN_ARM64)], text=True)
    total_insns, vec_alu_insns, total_neon_insns = audit_disassembly(dis)

    n_trials = 7
    results: dict[str, Any] = {}
    outputs: dict[str, np.ndarray] = {}
    unpacked: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "bench_in.bin"
        inp.write_bytes(payload)
        for tag, binp, flags in [
            ("oilhedge_c", BIN_C, "-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize"),
            ("oilhedge_c_simd", BIN_C_SIMD, "-O3 -mcpu=native -DUSE_NEON (<arm_neon.h>, matched 4-chain/umulh/4-pt simplex)"),
            ("oilhedge_arm64", BIN_ARM64, "Raw Apple Silicon ARM64+NEON Mach-O (zero libc/libm)"),
        ]:
            outp = Path(td) / f"{tag}.bin"
            subprocess.check_call([str(binp), str(inp), str(outp)])
            compute_ms = []
            wall_ms = []
            cntfrq = 0
            for _ in range(n_trials):
                w0 = time.perf_counter()
                subprocess.check_call([str(binp), str(inp), str(outp)])
                w1 = time.perf_counter()
                raw = outp.read_bytes()
                oh = struct.unpack_from("<4I2Q4I2Q", raw, 0)
                cntfrq = int(oh[5])
                compute_ms.append((oh[4] / oh[5]) * 1000.0)
                wall_ms.append((w1 - w0) * 1000.0)
            outputs[tag] = np.frombuffer(raw, dtype=np.float64, offset=64).copy()
            unpacked[tag] = unpack_mode1(raw)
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

    # Non-confounded component timing breakdown:
    # 1) Block bootstrap isolated via B=2000 vs B=16 with IDENTICAL 2,048-pt SS grid & 8-start NM!
    # 2) SS 2,048-pt grid isolated by constructing a 16-pt grid containing the EXACT same top-8
    #    starting points (+ 8 lowest-LL points) so Nelder-Mead runs IDENTICAL trajectories!
    gll_ref = unpacked["oilhedge_arm64"]["ss_gll"]
    top8_idx = np.argsort(gll_ref)[::-1][:8]
    bot8_idx = np.argsort(gll_ref)[:8]
    same_top8_grid16 = np.vstack([ss_grid[top8_idx], ss_grid[bot8_idx]])
    ll_ref = float(unpacked["oilhedge_arm64"]["ss_sum"][8])

    breakdown: dict[str, dict[str, float]] = {}
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "sub_in.bin"
        outp = Path(td) / "sub_out.bin"
        for tag, binp in [("oilhedge_c", BIN_C), ("oilhedge_c_simd", BIN_C_SIMD), ("oilhedge_arm64", BIN_ARM64)]:
            sub_ms = {}
            for name, nb, grid_arr in [
                ("full", 2000, ss_grid),
                ("min_boot", 16, ss_grid),
                ("min_boot_same_top8_grid16", 16, same_top8_grid16),
            ]:
                p = pack_mode1(
                    fut_p, spot_mat, ss_mats, ss_fut, grid_arr, n_boot=nb, block_len=21, n_opt_starts=8, seg_ids=seg_ids
                )
                inp.write_bytes(p)
                vals = []
                for _ in range(5):
                    subprocess.check_call([str(binp), str(inp), str(outp)])
                    raw_s = outp.read_bytes()
                    oh = struct.unpack_from("<4I2Q4I2Q", raw_s, 0)
                    vals.append((oh[4] / oh[5]) * 1000.0)
                # Confirm identical MLE trajectory on same_top8_grid16!
                if name == "min_boot_same_top8_grid16":
                    u_chk = unpack_mode1(raw_s)
                    assert abs(float(u_chk["ss_sum"][8]) - ll_ref) < 1e-5, (
                        f"Component isolation altered MLE: {u_chk['ss_sum'][8]} vs {ll_ref}"
                    )
                sub_ms[name] = float(np.median(vals))
            boot_ms = max(0.1, (sub_ms["full"] - sub_ms["min_boot"]) * (2000.0 / 1984.0))
            grid_ms = max(0.1, (sub_ms["min_boot"] - sub_ms["min_boot_same_top8_grid16"]) * (2048.0 / 2032.0))
            nm_and_ch = max(0.1, results[tag]["compute_ms_median"] - boot_ms - grid_ms)
            breakdown[tag] = {
                "block_bootstrap_ms": round(boot_ms, 2),
                "ss_grid_2048_ms": round(grid_ms, 2),
                "ss_nelder_mead_and_ch_ms": round(nm_and_ch, 2),
            }

    py_base = python_numpy_baseline_ms(fut_p, spot_mat, ss_mats, ss_fut, ss_grid)

    med_c = results["oilhedge_c"]["compute_ms_median"]
    med_simd = results["oilhedge_c_simd"]["compute_ms_median"]
    med_arm = results["oilhedge_arm64"]["compute_ms_median"]

    def section_parity(a_tag: str, b_tag: str) -> dict[str, float]:
        ua, ub = unpacked[a_tag], unpacked[b_tag]
        return {
            "ch_max_abs": float(np.max(np.abs(ua["ch"] - ub["ch"]))),
            "ewma_path_max_abs": float(np.max(np.abs(ua["ewma_path"] - ub["ewma_path"]))),
            "ss_gll_max_abs": float(np.max(np.abs(ua["ss_gll"] - ub["ss_gll"]))),
            "ss_ll_mle_abs": float(abs(ua["ss_sum"][8] - ub["ss_sum"][8])),
            "ss_theta_max_abs": float(np.max(np.abs(ua["ss_sum"][:8] - ub["ss_sum"][:8]))),
            "ss_state_max_abs": float(
                max(
                    np.max(np.abs(ua["chi_filt"] - ub["chi_filt"])),
                    np.max(np.abs(ua["xi_filt"] - ub["xi_filt"])),
                )
            ),
            "overall_max_abs": float(np.max(np.abs(outputs[a_tag] - outputs[b_tag]))),
        }

    par_simd = section_parity("oilhedge_arm64", "oilhedge_c_simd")
    par_c = section_parity("oilhedge_arm64", "oilhedge_c")
    assert par_simd["ch_max_abs"] < 1e-11 and par_c["ch_max_abs"] < 1e-11
    assert par_simd["ss_gll_max_abs"] < 1e-7 and par_c["ss_gll_max_abs"] < 1e-7
    assert par_simd["ss_ll_mle_abs"] < 1e-5 and par_c["ss_ll_mle_abs"] < 1e-5

    return {
        "schema_version": 2,
        "hardware": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "os": f"macOS {platform.mac_ver()[0]}",
            "timer_note": (
                "All 3 binaries read ARM64 CNTVCT_EL0 / CNTFRQ_EL0 directly. "
                "dist/oilhedge_arm64 targets macOS 14 LC_BUILD_VERSION for M1-M5 portability "
                "(XNU reports 24 MHz compatibility CNTFRQ_EL0), while Clang native SDK builds report "
                "1 GHz CNTFRQ_EL0 on M5; both divide elapsed_ticks / cntfrq_hz into exact seconds."
            ),
        },
        "arm64_disassembly": {
            "total_instructions": total_insns,
            "neon_vector_alu_perm": vec_alu_insns,
            "neon_q_load_store": total_neon_insns - vec_alu_insns,
            "neon_total": total_neon_insns,
        },
        "workload": {
            "cross_hedge_obs": len(c_ch_pos),
            "n_assets": len(ASSET_META),
            "horizons": [1, 5, 21],
            "flags": 1,
            "n_boot": 2000,
            "block_len": 21,
            "ss_obs": len(c_ss_pos),
            "ss_grid_points": 2048,
            "ss_nelder_mead_starts": 8,
            "ss_nelder_mead_initial_iters": 160,
            "ss_nelder_mead_max_restarts": 10,
            "ss_nelder_mead_restart_iters": 200,
            "total_output_doubles": int(len(outputs["oilhedge_arm64"])),
        },
        "binaries": results,
        "component_breakdown_ms": breakdown,
        "component_isolation_note": (
            "Bootstrap isolated via B=2000 vs B=16 with identical SS grid & MLE. "
            "Grid isolated via 2,048-pt grid vs 16-pt grid containing the exact same top-8 starts "
            "(verified identical converged LL within 1e-5)."
        ),
        "python_numpy_baseline": py_base,
        "speedups": {
            "arm64_vs_c_scalar": round(med_c / med_arm, 3),
            "arm64_vs_c_simd": round(med_simd / med_arm, 3),
            "c_simd_vs_c_scalar": round(med_c / med_simd, 3),
            "arm64_vs_python_numpy_est": round(py_base["estimated_full_total_ms"] / med_arm, 1),
        },
        "parity": {
            "arm64_vs_c_simd": par_simd,
            "arm64_vs_c_scalar": par_c,
        },
    }


def main() -> int:
    ulp_res = run_math_ulp_audit()
    ULP_JSON.parent.mkdir(parents=True, exist_ok=True)
    ULP_JSON.write_text(json.dumps(ulp_res, indent=2) + "\n", encoding="utf-8")
    a_ulp = ulp_res["binaries"]["oilhedge_arm64"]
    print(
        f"[ulp] wrote {ULP_JSON.relative_to(REPO_ROOT)} (N={a_ulp['n_samples']}, 90-digit mpmath): "
        f"ln_max_ulp={a_ulp['ln_max_ulp']:.3f} (near1_mean={a_ulp['ln_mean_ulp_near_one']:.3f}), "
        f"exp_max_ulp_full={a_ulp['exp_max_ulp_full_range']:.3f}"
    )

    bench_res = run_benchmarks()
    BENCH_JSON.write_text(json.dumps(bench_res, indent=2) + "\n", encoding="utf-8")
    sp = bench_res["speedups"]
    b = bench_res["binaries"]
    print(f"[bench] wrote {BENCH_JSON.relative_to(REPO_ROOT)}:")
    print(f"  oilhedge_c      : {b['oilhedge_c']['compute_ms_median']:7.2f} ms median ({b['oilhedge_c']['size_bytes']} B, {b['oilhedge_c']['cntfrq_hz']//1_000_000} MHz)")
    print(f"  oilhedge_c_simd : {b['oilhedge_c_simd']['compute_ms_median']:7.2f} ms median ({b['oilhedge_c_simd']['size_bytes']} B, {b['oilhedge_c_simd']['cntfrq_hz']//1_000_000} MHz)")
    print(f"  oilhedge_arm64  : {b['oilhedge_arm64']['compute_ms_median']:7.2f} ms median ({b['oilhedge_arm64']['size_bytes']} B, {b['oilhedge_arm64']['cntfrq_hz']//1_000_000} MHz)")
    print(
        f"  Fair matched speedups: {sp['arm64_vs_c_scalar']:.2f}x vs scalar C | "
        f"{sp['arm64_vs_c_simd']:.2f}x vs NEON C | ~{sp['arm64_vs_python_numpy_est']:.0f}x vs Python/NumPy"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
