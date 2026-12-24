"""
Comprehensive test suite for deluair/oilhedge-silicon covering all hardening,
memory safety, causal econometrics, and cross-binary parity invariants:
  1. Standalone Mach-O hygiene, deterministic inline SHA-256 rebuild parity,
     and full operand-aware disassembly audit (zero x18/w18/udf, legal sp/xzr/wzr,
     non-overlapping 32-byte stp q stack saves, EXIT_IO_CLOSE=17 handler).
  2. Complete exact exit-code matrix (10, 11, 12 incl. non-blocking FIFO, 13, 14
     same/symlink/hardlink aliasing, 15 short read via /dev/fd lseek, 16 RLIMIT_FSIZE
     write failure, 17 close check, 20, 21, 22, 23, 30 nonfinite output) AND
     unified mixed-invalid canonical ordering (20 -> 21 -> 22 -> 23) across ALL 3 binaries.
  3. Memory safety stress test (N=300, B=8192, L=21, T=64) & exact short-sample
     OOS slice bounds across ALL 3 binaries.
  4. Strict multi-horizon causal zero-look-ahead verification & flags=1 gap-crossing
     return exclusion across ALL 3 binaries.
  5. Direct Mode 2 transcendental math probe (_ln_2d & _exp_2d) audited in ULP
     against 90-digit mpmath (incl. 5e-324 subnormals, 1.01556588845655, -466.86837214007784)
     plus Mode 2 offset-48 NaN/Inf/non-zero and domain guards across ALL 3 binaries.
  6. Cross-binary & dense 4x4 NumPy Kalman parity, converged Schwartz-Smith MLE
     (Post-2020 LL >= 15,520, positive-definite Hessian SEs), and fail-closed manifest
     verification + cached timestamp preservation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import shutil
import signal
import struct
import subprocess
import sys
from pathlib import Path

import mpmath
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_asm import audit_disassembly, build_kernel, emit_macho
from fetch_data import EXPECTED_FILENAMES, load_series
from run_empirical import (
    IN_MAGIC,
    build_ss_grid,
    dense_4x4_kalman_ll,
    pack_mode1,
    unpack_mode1,
    verify_causal_numpy_parity,
)

BIN_ARM64 = REPO_ROOT / "dist" / "oilhedge_arm64"
BIN_C = REPO_ROOT / "dist" / "oilhedge_c"
BIN_C_SIMD = REPO_ROOT / "dist" / "oilhedge_c_simd"
ALL_BINS = [BIN_ARM64, BIN_C, BIN_C_SIMD]


def _mini_valid_payload(
    n_obs: int = 320,
    n_assets: int = 2,
    n_boot: int = 16,
    block_len: int = 10,
    n_ss_obs: int = 64,
    n_grid: int = 8,
    n_starts: int = 2,
    ewma_lambda: float = 0.94,
    rng_seed: int = 0x123456789ABCDEF1,
    seg_ids: np.ndarray | None = None,
) -> bytes:
    rng = np.random.default_rng(7)
    fut_p = 70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n_obs)))
    spot_mat = np.vstack([
        72.0 * np.exp(np.cumsum(rng.normal(0.0, 0.016, n_obs)))
        for _ in range(n_assets)
    ])
    ss_mats = np.array([1.0 / 12.0, 2.0 / 12.0, 3.0 / 12.0, 4.0 / 12.0], dtype=np.float64)
    ss_fut = np.column_stack([
        70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, n_ss_obs)) + 0.002 * m)
        for m in range(4)
    ])
    ss_grid = build_ss_grid(2048)[:n_grid]
    return pack_mode1(
        fut_p, spot_mat, ss_mats, ss_fut, ss_grid,
        n_boot=n_boot, block_len=block_len, n_opt_starts=n_starts,
        ewma_lambda=ewma_lambda, rng_seed=rng_seed, seg_ids=seg_ids,
    )


# ---------------------------------------------------------------------------
# 1. Binary Hygiene, Deterministic Inline Signing & Disassembly Audit
# ---------------------------------------------------------------------------

def test_arm64_binary_hygiene_determinism_and_disassembly(tmp_path: Path) -> None:
    assert BIN_ARM64.is_file()
    sz = BIN_ARM64.stat().st_size
    assert sz <= 65536, f"dist/oilhedge_arm64 size {sz} > 65536 B"

    # Byte-for-byte deterministic inline SHA-256 LC_CODE_SIGNATURE reproduction
    text_b, const_b, _ = build_kernel()
    rebuilt = tmp_path / "oilhedge_arm64_rebuilt"
    emit_macho(text_b, const_b, rebuilt)
    assert hashlib.sha256(rebuilt.read_bytes()).hexdigest() == hashlib.sha256(BIN_ARM64.read_bytes()).hexdigest()

    ot_l = subprocess.check_output(["otool", "-L", str(BIN_ARM64)], text=True).strip().splitlines()
    assert len(ot_l) == 1, f"Expected zero linked dylibs, got {ot_l}"

    nm = subprocess.run(["nm", "-u", str(BIN_ARM64)], capture_output=True, text=True)
    assert nm.returncode == 0
    assert nm.stdout.strip() == "", f"Unexpected undefined symbols: {nm.stdout}"

    cs = subprocess.run(["codesign", "-vvv", str(BIN_ARM64)], capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign -vvv failed: {cs.stderr}"

    dis = subprocess.check_output(["otool", "-tV", str(BIN_ARM64)], text=True)
    total_insns, vec_alu, total_neon = audit_disassembly(dis)
    assert total_insns > 3000 and vec_alu > 500 and total_neon > 800
    # Verify EXIT_IO_CLOSE (17 = 0x11) close-error path is emitted in ARM64 & present in C
    assert "#0x11" in dis, "Missing EXIT_IO_CLOSE (17) handler in ARM64 disassembly"
    c_src = (REPO_ROOT / "c_ref" / "oilhedge_ref.c").read_text(encoding="utf-8")
    assert "if (close(out_fd) != 0) return EXIT_IO_CLOSE;" in c_src


# ---------------------------------------------------------------------------
# 2. Complete Exact Non-Zero Exit Codes (10..17, 20..23, 30) Across All 3 Binaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_bad_argc(binary: Path) -> None:
    assert subprocess.run([str(binary)]).returncode == 10
    assert subprocess.run([str(binary), "only_one"]).returncode == 10
    assert subprocess.run([str(binary), "a", "b", "c"]).returncode == 10


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_missing_input(binary: Path, tmp_path: Path) -> None:
    rc = subprocess.run([str(binary), str(tmp_path / "missing.bin"), str(tmp_path / "out.bin")]).returncode
    assert rc == 11


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_stat_short_dir_and_nonblocking_fifo(binary: Path, tmp_path: Path) -> None:
    short = tmp_path / "short.bin"
    short.write_bytes(b"short")
    assert subprocess.run([str(binary), str(short), str(tmp_path / "out.bin")]).returncode == 12
    # Directory -> not S_ISREG -> exit 12
    assert subprocess.run([str(binary), str(tmp_path), str(tmp_path / "out.bin")]).returncode == 12
    # FIFO without writer -> MUST NOT block (O_NONBLOCK + S_ISREG) -> exit 12
    fifo = tmp_path / f"in_{binary.name}.fifo"
    os.mkfifo(fifo)
    rc_fifo = subprocess.run([str(binary), str(fifo), str(tmp_path / "out_f.bin")], timeout=2).returncode
    assert rc_fifo == 12


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_open_out_read_write_and_nonfinite_out(binary: Path, tmp_path: Path) -> None:
    # Valid tiny Mode 2 payload for I/O error checks
    hdr = struct.pack("<12IdQ", IN_MAGIC, 1, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0.0, 0)
    p = tmp_path / "m2.bin"
    p.write_bytes(hdr + struct.pack("<4d", 1.0, 2.0, 0.0, 1.0))

    # Exit 13: output path in nonexistent directory
    assert subprocess.run([str(binary), str(p), str(tmp_path / "no_such_dir" / "out.bin")]).returncode == 13

    # Exit 15: deterministic short read via /dev/fd/N with non-zero file offset
    fd = os.open(p, os.O_RDONLY)
    os.lseek(fd, 32, os.SEEK_SET)
    try:
        rc15 = subprocess.run([str(binary), f"/dev/fd/{fd}", str(tmp_path / "out15.bin")], pass_fds=(fd,)).returncode
        assert rc15 == 15
    finally:
        os.close(fd)

    # Exit 16: deterministic write failure via RLIMIT_FSIZE=16 with SIGXFSZ ignored
    def _limit_fsize() -> None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (16, 16))

    rc16 = subprocess.run([str(binary), str(p), str(tmp_path / "out16.bin")], preexec_fn=_limit_fsize).returncode
    assert rc16 == 16

    # Exit 30: valid positive prices with zero futures variance -> NaN in beta_ols caught post-compute
    n_obs = 320
    fut_const = np.full(n_obs, 70.0, dtype=np.float64)
    rng = np.random.default_rng(11)
    spot_mat = (72.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n_obs))))[None, :]
    ss_mats = np.array([1.0 / 12.0, 2.0 / 12.0, 3.0 / 12.0, 4.0 / 12.0], dtype=np.float64)
    ss_fut = np.column_stack([70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 64)) + 0.002 * m) for m in range(4)])
    p30 = tmp_path / "const_fut.bin"
    p30.write_bytes(pack_mode1(fut_const, spot_mat, ss_mats, ss_fut, build_ss_grid(2048)[:8], n_boot=16, n_opt_starts=1))
    assert subprocess.run([str(binary), str(p30), str(tmp_path / "out30.bin")]).returncode == 30


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_toctou_free_aliasing_guard_preserves_input(binary: Path, tmp_path: Path) -> None:
    p = tmp_path / "same.bin"
    data = _mini_valid_payload()
    p.write_bytes(data)
    sha_before = hashlib.sha256(data).hexdigest()

    # Direct same path
    assert subprocess.run([str(binary), str(p), str(p)]).returncode == 14
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha_before

    # Symlink alias
    link = tmp_path / "alias_link.bin"
    link.symlink_to(p)
    assert subprocess.run([str(binary), str(p), str(link)]).returncode == 14
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha_before

    # Hard-link alias
    hlink = tmp_path / "alias_hard.bin"
    os.link(p, hlink)
    assert subprocess.run([str(binary), str(p), str(hlink)]).returncode == 14
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha_before


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_bad_header_dims_and_mixed_invalid_order(binary: Path, tmp_path: Path) -> None:
    base = bytearray(_mini_valid_payload())
    outp = tmp_path / "out.bin"

    # Bad magic -> 20
    b1 = bytearray(base); b1[0] ^= 0xFF
    p = tmp_path / "bad_magic.bin"; p.write_bytes(b1)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 20

    # Bad version -> 20
    b2 = bytearray(base); struct.pack_into("<I", b2, 4, 2)
    p = tmp_path / "bad_ver.bin"; p.write_bytes(b2)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 20

    # Bad mode -> 20
    b3 = bytearray(base); struct.pack_into("<I", b3, 8, 9)
    p = tmp_path / "bad_mode.bin"; p.write_bytes(b3)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 20

    # Invalid flags (= 2) -> 20
    b4 = bytearray(base); struct.pack_into("<I", b4, 12, 2)
    p = tmp_path / "bad_flags.bin"; p.write_bytes(b4)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 20

    # Truncated payload size -> 21
    p = tmp_path / "trunc.bin"; p.write_bytes(bytes(base[:-8]))
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 21

    # n_obs < 300 -> 21
    b5 = bytearray(base); struct.pack_into("<I", b5, 16, 100)
    p = tmp_path / "small_n.bin"; p.write_bytes(b5)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 21

    # n_boot not multiple of 8 -> 21
    b6 = bytearray(base); struct.pack_into("<I", b6, 24, 17)
    p = tmp_path / "bad_boot.bin"; p.write_bytes(b6)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 21

    # Mixed invalid canonical order: BOTH truncated size (21) AND NaN lambda (22) -> MUST return 21!
    b_mix1 = bytearray(base[:-8]); struct.pack_into("<d", b_mix1, 48, float("nan"))
    p = tmp_path / "mix_21_22.bin"; p.write_bytes(b_mix1)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 21

    # Mixed invalid canonical order: BOTH negative price (23) AND payload NaN (22) -> MUST return 22!
    b_mix2 = bytearray(base)
    struct.pack_into("<d", b_mix2, 64, -37.63)
    struct.pack_into("<d", b_mix2, 72, float("nan"))
    p = tmp_path / "mix_22_23.bin"; p.write_bytes(b_mix2)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 22


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_nonfinite_and_domain_guards(binary: Path, tmp_path: Path) -> None:
    base = bytearray(_mini_valid_payload())
    outp = tmp_path / "out.bin"

    for name, off, fmt, val, exp_rc in [
        ("nan", 64, "<d", float("nan"), 22),
        ("inf", 64, "<d", float("inf"), 22),
        ("lna", 48, "<d", float("nan"), 22),
        ("neg_wti", 64, "<d", -37.63, 23),
        ("zero_wti", 64, "<d", 0.0, 23),
        ("bad_lam", 48, "<d", 0.9999, 23),
        ("bad_seed", 56, "<Q", 0, 23),
    ]:
        buf = bytearray(base)
        struct.pack_into(fmt, buf, off, val)
        p = tmp_path / f"{name}.bin"
        p.write_bytes(buf)
        assert subprocess.run([str(binary), str(p), str(outp)]).returncode == exp_rc


# ---------------------------------------------------------------------------
# 3. Direct Mode 2 Math Probe (_ln_2d & _exp_2d ULP + Offset-48 & Domain Guards)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_mode2_math_probe_ulp_offset48_and_domain(binary: Path, tmp_path: Path) -> None:
    mpmath.mp.dps = 90
    ln_vals = np.array([
        5e-324, 1e-320, 2.225073858507201e-308, 2.2250738585072014e-308,
        0.5, math.sqrt(0.5), 1.0, 1.01556588845655, math.sqrt(2.0), math.e, 100.0, 1.7976931348623157e308,
    ], dtype=np.float64)
    exp_vals = np.array([
        -745.13, -745.0, -708.3964185322641, -466.86837214007784, -100.0, -1.0, 0.0,
        0.34657359, 1.0, 10.0, 709.0, 709.7827,
    ], dtype=np.float64)
    n = len(ln_vals)
    hdr = struct.pack("<12IdQ", IN_MAGIC, 1, 2, 0, n, 0, 0, 0, 0, 0, 0, 0, 0.0, 0)
    inp = tmp_path / "probe.bin"
    inp.write_bytes(hdr + ln_vals.tobytes() + exp_vals.tobytes())

    outp = tmp_path / f"{binary.name}_probe.bin"
    assert subprocess.run([str(binary), str(inp), str(outp)]).returncode == 0
    arr = np.frombuffer(outp.read_bytes(), dtype=np.float64, offset=64)
    ln_out, exp_out = arr[:n], arr[n:]
    for i in range(n):
        ex_ln = mpmath.log(mpmath.mpf(float(ln_vals[i])))
        u_ln = math.ulp(float(ex_ln)) if float(ex_ln) != 0 else math.ldexp(1.0, -1074)
        assert abs(mpmath.mpf(float(ln_out[i])) - ex_ln) / u_ln < 2.2

        ex_ep = mpmath.exp(mpmath.mpf(float(exp_vals[i])))
        u_ep = math.ulp(float(ex_ep)) if float(ex_ep) != 0 else math.ldexp(1.0, -1074)
        assert abs(mpmath.mpf(float(exp_out[i])) - ex_ep) / u_ep < 2.2

    # Mode 2 offset 48 NaN/±Inf -> 22, non-zero finite -> 23, domain errors -> 23, mixed (domain + NaN) -> 22
    err_out = tmp_path / "err_probe.bin"
    for off48, ln_pair, exp_pair, exp_rc in [
        (float("nan"), (1.0, 2.0), (0.0, 0.0), 22),
        (float("inf"), (1.0, 2.0), (0.0, 0.0), 22),
        (float("-inf"), (1.0, 2.0), (0.0, 0.0), 22),
        (0.5, (1.0, 2.0), (0.0, 0.0), 23),
        (0.0, (0.0, 2.0), (0.0, 0.0), 23),
        (0.0, (-1.0, 2.0), (0.0, 0.0), 23),
        (0.0, (1.0, 2.0), (710.0, 0.0), 23),
        (0.0, (1.0, 2.0), (-746.0, 0.0), 23),
        (0.0, (float("nan"), 2.0), (0.0, 0.0), 22),
        (0.0, (1.0, 2.0), (float("inf"), 0.0), 22),
        # Mixed invalid: element 0 domain error (-1.0) + element 1 NaN -> MUST return 22 identically!
        (0.0, (-1.0, float("nan")), (0.0, 0.0), 22),
    ]:
        h2 = struct.pack("<12IdQ", IN_MAGIC, 1, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0, off48, 0)
        p = tmp_path / "bad_p.bin"
        p.write_bytes(h2 + struct.pack("<4d", ln_pair[0], ln_pair[1], exp_pair[0], exp_pair[1]))
        assert subprocess.run([str(binary), str(p), str(err_out)]).returncode == exp_rc


# ---------------------------------------------------------------------------
# 4. Memory Safety Stress Test (N=300, B=8192, L=21, T=64) & Short-Sample OOS Bounds
# ---------------------------------------------------------------------------

def test_scratch_stress_n300_b8192_and_short_sample_oos_bounds(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n_obs = 300
    fut_p = 70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n_obs)))
    spot_p = 72.0 * np.exp(np.cumsum(rng.normal(0.0, 0.016, n_obs)))
    ss_mats = np.array([1.0 / 12.0, 2.0 / 12.0, 3.0 / 12.0, 4.0 / 12.0], dtype=np.float64)
    ss_fut = np.column_stack([70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, 64)) + 0.002 * m) for m in range(4)])
    payload = pack_mode1(
        fut_p, spot_p[None, :], ss_mats, ss_fut, build_ss_grid(2048)[:8],
        n_boot=8192, block_len=21, n_opt_starts=2,
    )
    inp = tmp_path / "stress.bin"
    inp.write_bytes(payload)

    outs = {}
    for binary in ALL_BINS:
        outp = tmp_path / f"{binary.name}_stress.bin"
        assert subprocess.run([str(binary), str(inp), str(outp)]).returncode == 0
        outs[binary.name] = unpack_mode1(outp.read_bytes())

    # Exact parity across all 3 binaries on N=300, B=8192, L=21, T=64 (<1e-10 abs on level intercept, ~1e-15 on ratios)
    assert np.max(np.abs(outs["oilhedge_arm64"]["ch"] - outs["oilhedge_c_simd"]["ch"])) < 1e-10
    assert np.max(np.abs(outs["oilhedge_arm64"]["ch"] - outs["oilhedge_c"]["ch"])) < 1e-10
    # Verify exact populated short-sample OOS slice bounds (N=300, h=21 -> 7 populated OOS obs) vs Python!
    p_err = verify_causal_numpy_parity(fut_p, spot_p, np.zeros(n_obs, dtype=np.float64), outs["oilhedge_arm64"]["ch"][0])
    assert p_err["max_ols_he_oos_abs_err"] < 1e-12
    assert p_err["max_ewma_he_oos_abs_err"] < 1e-12


# ---------------------------------------------------------------------------
# 5. Strict Causal Zero-Look-Ahead, Gap Filtering (flags=1) & Cross-Binary Parity
# ---------------------------------------------------------------------------

def test_strict_causal_zero_lookahead_and_gap_filter_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(29)
    n_obs = 520
    fut_p = 70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n_obs)))
    spot_p = 72.0 * np.exp(np.cumsum(rng.normal(0.0, 0.016, n_obs)))
    seg_ids = np.zeros(n_obs, dtype=np.float64)
    seg_ids[180:] = 1.0
    seg_ids[380:] = 2.0
    ss_mats = np.array([1.0 / 12.0, 2.0 / 12.0, 3.0 / 12.0, 4.0 / 12.0], dtype=np.float64)
    ss_fut = np.column_stack([70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, 80)) + 0.002 * m) for m in range(4)])

    payload = pack_mode1(
        fut_p, spot_p[None, :], ss_mats, ss_fut, build_ss_grid(2048)[:16],
        n_boot=32, block_len=21, n_opt_starts=2, seg_ids=seg_ids,
    )
    inp = tmp_path / "causal.bin"
    inp.write_bytes(payload)

    outs = {}
    for binary in ALL_BINS:
        outp = tmp_path / f"{binary.name}_causal.bin"
        assert subprocess.run([str(binary), str(inp), str(outp)]).returncode == 0
        outs[binary.name] = unpack_mode1(outp.read_bytes())

    u_arm = outs["oilhedge_arm64"]
    assert np.max(np.abs(u_arm["ch"] - outs["oilhedge_c_simd"]["ch"])) < 1e-10
    assert np.max(np.abs(u_arm["ch"] - outs["oilhedge_c"]["ch"])) < 1e-10
    assert np.max(np.abs(u_arm["ss_gll"] - outs["oilhedge_c_simd"]["ss_gll"])) < 1e-9

    # Verify independent causal Python parity with gap filtering (h=1, 5, 21)
    p_err = verify_causal_numpy_parity(fut_p, spot_p, seg_ids, u_arm["ch"][0])
    assert p_err["max_ols_he_oos_abs_err"] < 1e-12
    assert p_err["max_ewma_he_oos_abs_err"] < 1e-12

    # Verify dense 4x4 NumPy Kalman LL parity at recovered MLE
    ll_dense = dense_4x4_kalman_ll(ss_fut, ss_mats, u_arm["ss_sum"][:8])
    assert abs(float(u_arm["ss_sum"][8]) - ll_dense) / abs(ll_dense) < 1e-11

    # Perturb ONLY the last 5 days of prices -> earlier causal ewma_path[0..n_obs-25] MUST be bit-identical!
    fut_pert = fut_p.copy()
    spot_pert = spot_p.copy()
    fut_pert[-5:] *= 1.35
    spot_pert[-5:] *= 0.72
    inp2 = tmp_path / "causal_pert.bin"
    inp2.write_bytes(pack_mode1(
        fut_pert, spot_pert[None, :], ss_mats, ss_fut, build_ss_grid(2048)[:16],
        n_boot=32, block_len=21, n_opt_starts=2, seg_ids=seg_ids,
    ))
    out2 = tmp_path / "arm_pert.bin"
    assert subprocess.run([str(BIN_ARM64), str(inp2), str(out2)]).returncode == 0
    u2 = unpack_mode1(out2.read_bytes())
    assert np.array_equal(u_arm["ewma_path"][0, :-10], u2["ewma_path"][0, :-10])


# ---------------------------------------------------------------------------
# 6. Empirical Receipts, Converged Schwartz-Smith MLE & Manifest Fail-Closed Checks
# ---------------------------------------------------------------------------

def test_april_20_2020_converged_mle_and_empirical_receipts() -> None:
    r1 = load_series("RCLC1d.xls")
    wti = load_series("DCOILWTICO.csv")
    brent = load_series("DCOILBRENTEU.csv")
    assert abs(r1["2020-04-20"] - (-37.63)) < 1e-6
    assert abs(wti["2020-04-20"] - (-36.98)) < 1e-6
    assert abs(brent["2020-04-20"] - 17.36) < 1e-6

    emp = json.loads((REPO_ROOT / "results" / "empirical_results.json").read_text(encoding="utf-8"))
    assert emp["april_20_2020_event"]["kernel_fail_closed_exit_code"] == 23
    assert emp["primary_panel"]["parity_checks"]["kalman_ll_rel_err"] < 1e-11
    # Verify converged multi-restart Schwartz-Smith MLE on all 3 regimes + positive-definite Hessian SEs
    assert emp["primary_panel"]["schwartz_smith"]["ll_mle"] > 76290.0
    assert emp["regimes"]["pre_2020"]["schwartz_smith"]["ll_mle"] > 66224.0
    assert emp["regimes"]["post_2020_futures"]["schwartz_smith"]["ll_mle"] >= 15520.0
    for ss_obj in [
        emp["primary_panel"]["schwartz_smith"],
        emp["regimes"]["pre_2020"]["schwartz_smith"],
        emp["regimes"]["post_2020_futures"]["schwartz_smith"],
    ]:
        se = ss_obj["standard_errors"]
        assert se["hessian_min_eig"] > 0.0
        assert se["se_kappa"] > 0.0 and se["se_half_life_days_delta"] > 0.0 and se["se_rho"] > 0.0

    # Verify honest naming: DHOILNYH is No. 2 Heating Oil (not ULSD), estimator is RiskMetrics EWMA (not DCC-EWMA)
    assert "No. 2 Heating Oil" in emp["primary_panel"]["cross_hedging"]["DHOILNYH"]["label"]
    assert "ULSD" not in emp["primary_panel"]["cross_hedging"]["DHOILNYH"]["label"]
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "DCC-EWMA" not in readme_txt


def test_fetch_data_verify_fail_closed_mutex_and_cached_timestamps(tmp_path: Path) -> None:
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    res_mx = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify", "--download"],
        capture_output=True, text=True,
    )
    assert res_mx.returncode == 2

    fake_root = tmp_path / "repo"
    (fake_root / "scripts").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "scripts" / "fetch_data.py", fake_root / "scripts" / "fetch_data.py")
    shutil.copytree(REPO_ROOT / "data", fake_root / "data")
    fake_script = fake_root / "scripts" / "fetch_data.py"

    assert subprocess.run([sys.executable, str(fake_script), "--verify"]).returncode == 0

    # Cached --download preserves existing retrieved_utc timestamps!
    before_m = json.loads((fake_root / "data" / "manifest.json").read_text(encoding="utf-8"))
    before_ts = {f["filename"]: f["retrieved_utc"] for f in before_m["files"]}
    assert subprocess.run([sys.executable, str(fake_script), "--download"]).returncode == 0
    after_m = json.loads((fake_root / "data" / "manifest.json").read_text(encoding="utf-8"))
    after_ts = {f["filename"]: f["retrieved_utc"] for f in after_m["files"]}
    assert after_ts == before_ts

    # Extra unexpected file -> fail closed (exit 1)
    extra = fake_root / "data" / "raw" / "rogue.csv"
    extra.write_text("date,val\n2020-01-01,1.0\n", encoding="utf-8")
    assert subprocess.run([sys.executable, str(fake_script), "--verify"]).returncode == 1
    extra.unlink()

    # Tampered file -> fail closed (exit 1)
    one_file = fake_root / "data" / "raw" / sorted(EXPECTED_FILENAMES)[0]
    orig = one_file.read_bytes()
    one_file.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
    assert subprocess.run([sys.executable, str(fake_script), "--verify"]).returncode == 1
    one_file.write_bytes(orig)

    # Missing file -> fail closed (exit 1)
    one_file.unlink()
    assert subprocess.run([sys.executable, str(fake_script), "--verify"]).returncode == 1
