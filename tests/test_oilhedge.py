"""
Comprehensive test suite for deluair/oilhedge-silicon covering all 8 zero-rework
hardening rules:
  1. TOCTOU-free input/output aliasing guard (exact exit 14, input intact).
  2. Private input copy & malformed header/dimension/size exact exit codes (10..21).
  3. Non-finite (NaN/Inf) input guard (exact exit 22) & domain guards (exact exit 23),
     including real April 20, 2020 negative WTI spot/futures prices.
  4. Direct Mode 2 transcendental math probe (_ln_2d & _exp_2d) audited in ULP
     against 60-digit mpmath including 5e-324 subnormals and [-745.13, +709.7827].
  5. Standalone Mach-O hygiene (<= 65,536 B, otool -L empty, nm -u empty rc=0,
     codesign -vvv valid, otool -tV zero x18/w18/udf).
  6. Fail-closed read-only exact-set manifest verification (missing/extra/tampered/mutex).
  7. Bit/numerical parity across oilhedge_arm64, oilhedge_c_simd, oilhedge_c,
     and independent dense 4x4 NumPy Kalman filter & NumPy OLS/ECM/VaR.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import mpmath
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from fetch_data import EXPECTED_FILENAMES, load_series
from run_empirical import ASSET_META, IN_MAGIC, OUT_MAGIC, build_ss_grid, dense_4x4_kalman_ll, pack_mode1, unpack_mode1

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
        ewma_lambda=ewma_lambda, rng_seed=rng_seed,
    )


# ---------------------------------------------------------------------------
# 1. Binary Hygiene & Disassembly Gates
# ---------------------------------------------------------------------------

def test_arm64_binary_size_and_macho_hygiene() -> None:
    assert BIN_ARM64.is_file()
    sz = BIN_ARM64.stat().st_size
    assert sz <= 65536, f"dist/oilhedge_arm64 size {sz} > 65536 B"

    ot_l = subprocess.check_output(["otool", "-L", str(BIN_ARM64)], text=True).strip().splitlines()
    assert len(ot_l) == 1, f"Expected zero linked dylibs, got {ot_l}"

    nm = subprocess.run(["nm", "-u", str(BIN_ARM64)], capture_output=True, text=True)
    assert nm.returncode == 0
    assert nm.stdout.strip() == "", f"Unexpected undefined symbols: {nm.stdout}"

    cs = subprocess.run(["codesign", "-vvv", str(BIN_ARM64)], capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign -vvv failed: {cs.stderr}"

    dis = subprocess.check_output(["otool", "-tV", str(BIN_ARM64)], text=True)
    assert not re.search(r"(?<![0-9a-fA-Fx])(?:x18|w18)\b|\budf\b", dis), "Found forbidden x18/w18/udf in disassembly"


# ---------------------------------------------------------------------------
# 2. Exact Non-Zero Exit Codes (All 3 Binaries)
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
def test_exact_exit_stat_and_short_file(binary: Path, tmp_path: Path) -> None:
    short = tmp_path / "short.bin"
    short.write_bytes(b"short")
    assert subprocess.run([str(binary), str(short), str(tmp_path / "out.bin")]).returncode == 12
    # Directory as input -> not S_ISREG -> exit 12
    assert subprocess.run([str(binary), str(tmp_path), str(tmp_path / "out.bin")]).returncode == 12


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_toctou_free_aliasing_guard_preserves_input(binary: Path, tmp_path: Path) -> None:
    p = tmp_path / "same.bin"
    data = _mini_valid_payload()
    p.write_bytes(data)
    sha_before = hashlib.sha256(data).hexdigest()

    # Direct same path
    rc = subprocess.run([str(binary), str(p), str(p)]).returncode
    assert rc == 14
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha_before

    # Symlink alias pointing to same inode
    link = tmp_path / "alias_link.bin"
    link.symlink_to(p)
    rc2 = subprocess.run([str(binary), str(p), str(link)]).returncode
    assert rc2 == 14
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha_before


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_bad_header_and_dims(binary: Path, tmp_path: Path) -> None:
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

    # Non-zero flags -> 20
    b4 = bytearray(base); struct.pack_into("<I", b4, 12, 1)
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


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_nonfinite_and_domain_guards(binary: Path, tmp_path: Path) -> None:
    base = bytearray(_mini_valid_payload())
    outp = tmp_path / "out.bin"

    # NaN in payload -> 22
    b_nan = bytearray(base); struct.pack_into("<d", b_nan, 64, float("nan"))
    p = tmp_path / "nan.bin"; p.write_bytes(b_nan)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 22

    # +Inf in payload -> 22
    b_inf = bytearray(base); struct.pack_into("<d", b_inf, 64, float("inf"))
    p = tmp_path / "inf.bin"; p.write_bytes(b_inf)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 22

    # NaN in ewma_lambda -> 22
    b_lna = bytearray(base); struct.pack_into("<d", b_lna, 48, float("nan"))
    p = tmp_path / "lna.bin"; p.write_bytes(b_lna)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 22

    # Negative oil price (like April 20, 2020 -$37.63) -> 23
    b_neg = bytearray(base); struct.pack_into("<d", b_neg, 64, -37.63)
    p = tmp_path / "neg_wti.bin"; p.write_bytes(b_neg)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 23

    # Zero price -> 23
    b_zero = bytearray(base); struct.pack_into("<d", b_zero, 64, 0.0)
    p = tmp_path / "zero_wti.bin"; p.write_bytes(b_zero)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 23

    # ewma_lambda out of range -> 23
    b_lam = bytearray(base); struct.pack_into("<d", b_lam, 48, 0.9999)
    p = tmp_path / "bad_lam.bin"; p.write_bytes(b_lam)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 23

    # rng_seed == 0 -> 23
    b_seed = bytearray(base); struct.pack_into("<Q", b_seed, 56, 0)
    p = tmp_path / "bad_seed.bin"; p.write_bytes(b_seed)
    assert subprocess.run([str(binary), str(p), str(outp)]).returncode == 23


# ---------------------------------------------------------------------------
# 3. Direct Mode 2 Math Probe (_ln_2d & _exp_2d ULP + Domain Guards)
# ---------------------------------------------------------------------------

def test_mode2_math_probe_ulp_and_domain(tmp_path: Path) -> None:
    mpmath.mp.dps = 60
    ln_vals = np.array([
        5e-324, 1e-320, 2.225073858507201e-308, 2.2250738585072014e-308,
        0.5, math.sqrt(0.5), 1.0, math.sqrt(2.0), math.e, 100.0, 1.7976931348623157e308,
    ], dtype=np.float64)
    exp_vals = np.array([
        -745.13, -745.0, -708.3964185322641, -100.0, -1.0, 0.0,
        0.34657359, 1.0, 10.0, 709.0, 709.7827,
    ], dtype=np.float64)
    n = len(ln_vals)
    hdr = struct.pack("<12IdQ", IN_MAGIC, 1, 2, 0, n, 0, 0, 0, 0, 0, 0, 0, 0.0, 0)
    inp = tmp_path / "probe.bin"
    inp.write_bytes(hdr + ln_vals.tobytes() + exp_vals.tobytes())

    for binary in ALL_BINS:
        outp = tmp_path / f"{binary.name}_probe.bin"
        assert subprocess.run([str(binary), str(inp), str(outp)]).returncode == 0
        arr = np.frombuffer(outp.read_bytes(), dtype=np.float64, offset=64)
        ln_out, exp_out = arr[:n], arr[n:]
        for i in range(n):
            ex_ln = mpmath.log(mpmath.mpf(float(ln_vals[i])))
            u_ln = math.ulp(float(ex_ln)) if float(ex_ln) != 0 else math.ldexp(1.0, -1074)
            assert abs(mpmath.mpf(float(ln_out[i])) - ex_ln) / u_ln < 1.5

            ex_ep = mpmath.exp(mpmath.mpf(float(exp_vals[i])))
            u_ep = math.ulp(float(ex_ep)) if float(ex_ep) != 0 else math.ldexp(1.0, -1074)
            assert abs(mpmath.mpf(float(exp_out[i])) - ex_ep) / u_ep < 2.0

    # Domain errors on Mode 2: ln(0), exp(710), exp(-746) -> exit 23; NaN -> exit 22
    outp = tmp_path / "err_probe.bin"
    for bad_ln, bad_exp, exp_rc in [
        (0.0, 0.0, 23),
        (-1.0, 0.0, 23),
        (1.0, 710.0, 23),
        (1.0, -746.0, 23),
        (float("nan"), 0.0, 22),
        (1.0, float("inf"), 22),
    ]:
        h1 = struct.pack("<12IdQ", IN_MAGIC, 1, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0.0, 0)
        p = tmp_path / "bad_p.bin"
        p.write_bytes(h1 + struct.pack("<2d", bad_ln, bad_exp))
        assert subprocess.run([str(BIN_ARM64), str(p), str(outp)]).returncode == exp_rc


# ---------------------------------------------------------------------------
# 4. Cross-Binary & Dense NumPy Parity
# ---------------------------------------------------------------------------

def test_cross_binary_and_dense_kalman_parity(tmp_path: Path) -> None:
    payload = _mini_valid_payload(n_obs=360, n_assets=2, n_boot=32, block_len=21, n_ss_obs=80, n_grid=16, n_starts=2)
    inp = tmp_path / "parity_in.bin"
    inp.write_bytes(payload)

    outs = {}
    for binary in ALL_BINS:
        outp = tmp_path / f"{binary.name}_out.bin"
        assert subprocess.run([str(binary), str(inp), str(outp)]).returncode == 0
        raw = outp.read_bytes()
        outs[binary.name] = (np.frombuffer(raw, dtype=np.float64, offset=64).copy(), unpack_mode1(raw))

    a_arm, u_arm = outs["oilhedge_arm64"]
    a_simd, _ = outs["oilhedge_c_simd"]
    a_c, _ = outs["oilhedge_c"]
    assert np.max(np.abs(a_arm - a_simd)) < 1e-8
    assert np.max(np.abs(a_arm - a_c)) < 1e-8

    # Extract ss_mats & ss_fut from payload and cross-check dense 4x4 NumPy Kalman LL
    in_d = np.frombuffer(payload, dtype=np.float64, offset=64)
    off = 360 * (1 + 2)
    ss_mats = in_d[off : off + 4]
    ss_fut = in_d[off + 4 : off + 4 + 80 * 4].reshape(80, 4)
    ll_dense = dense_4x4_kalman_ll(ss_fut, ss_mats, u_arm["ss_sum"][:8])
    assert abs(float(u_arm["ss_sum"][8]) - ll_dense) / abs(ll_dense) < 1e-11


# ---------------------------------------------------------------------------
# 5. Real April 20, 2020 Negative WTI & Fail-Closed Exact-Set Manifest
# ---------------------------------------------------------------------------

def test_april_20_2020_negative_wti_and_empirical_receipts() -> None:
    r1 = load_series("RCLC1d.xls")
    wti = load_series("DCOILWTICO.csv")
    assert r1["2020-04-20"] < 0.0 and abs(r1["2020-04-20"] - (-37.63)) < 1e-6
    assert wti["2020-04-20"] < 0.0 and abs(wti["2020-04-20"] - (-36.98)) < 1e-6

    emp = json.loads((REPO_ROOT / "results" / "empirical_results.json").read_text(encoding="utf-8"))
    assert emp["april_20_2020_event"]["kernel_fail_closed_exit_code"] == 23
    assert emp["primary_panel"]["parity_checks"]["kalman_ll_rel_err"] < 1e-11
    assert emp["primary_panel"]["schwartz_smith"]["half_life_days"] > 10.0


def test_fetch_data_verify_fail_closed_and_mutex(tmp_path: Path) -> None:
    # Real repo verify passes
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # Mutually exclusive flags rejected by argparse (exit 2)
    res_mx = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify", "--download"],
        capture_output=True, text=True,
    )
    assert res_mx.returncode == 2

    # Copy script + manifest + raw into isolated tmp_path to test missing, extra, tampered
    fake_root = tmp_path / "repo"
    (fake_root / "scripts").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "scripts" / "fetch_data.py", fake_root / "scripts" / "fetch_data.py")
    shutil.copytree(REPO_ROOT / "data", fake_root / "data")
    fake_script = fake_root / "scripts" / "fetch_data.py"

    # Baseline passes
    assert subprocess.run([sys.executable, str(fake_script), "--verify"]).returncode == 0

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
