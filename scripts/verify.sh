#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/7] Zero .github / \$0.00 CI Policy Gate ==="
if [ -d ".github" ]; then
    echo "FAIL: .github directory exists (strict \$0.00 local-CI rule)" >&2
    exit 1
fi
echo "OK: zero .github directory"

echo "=== [2/7] Tracked-File Privacy & Repo Hygiene Scan (Incl. verify.sh) ==="
python3 - <<'PY'
import os
import re
import subprocess
from pathlib import Path

# Scan ALL tracked + non-ignored repo files (including scripts/verify.sh itself)
tracked = subprocess.check_output(
    ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], text=True
).split("\0")
tracked = [t for t in tracked if t]

# General privacy leak patterns (ZERO hardcoded personal hostnames or split fragments in repo!)
pat_abs_path = re.compile(r"(?:/[U]sers/[A-Za-z0-9._-]+|/[h]ome/[A-Za-z0-9._-]+|/[V]olumes/[A-Za-z0-9._-]+)")
pat_local_host = re.compile(r"\b[A-Za-z0-9-]+\.local\b")
pat_email = re.compile(r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Optional untracked extra denylist via environment variable (comma-separated literals)
extra_terms = [t.strip() for t in os.environ.get("OILHEDGE_PRIVACY_DENYLIST", "").split(",") if t.strip()]

bad = []
for rel in tracked:
    p = Path(rel)
    if not p.is_file():
        continue
    raw = p.read_bytes()
    # Extract printable ASCII runs for binary files; full UTF-8 text for text files
    if b"\x00" in raw[:4096]:
        txt = "\n".join(m.decode("ascii", errors="ignore") for m in re.findall(rb"[\x20-\x7e]{6,}", raw))
    else:
        txt = raw.decode("utf-8", errors="ignore")

    if pat_abs_path.search(txt):
        bad.append((rel, f"private absolute path ({pat_abs_path.search(txt).group(0)})"))
    if pat_local_host.search(txt):
        bad.append((rel, f"local hostname ({pat_local_host.search(txt).group(0)})"))
    for m in pat_email.finditer(txt):
        # Official U.S. EIA raw workbooks embed public agency contact addresses
        if rel.startswith("data/raw/") and m.group(0).lower().endswith(("@eia.doe.gov", "@eia.gov")):
            continue
        bad.append((rel, f"non-noreply email ({m.group(0)})"))
    for term in extra_terms:
        if re.search(rf"\b{re.escape(term)}\b", txt, flags=re.IGNORECASE):
            bad.append((rel, "matched OILHEDGE_PRIVACY_DENYLIST term"))

if bad:
    for path, reason in bad:
        print(f"PRIVACY FAIL: {path}: {reason}")
    raise SystemExit(1)
print(f"OK: scanned all {len(tracked)} tracked files (including verify.sh); zero private paths, local hosts, or personal emails")
PY

echo "=== [3/7] Pinned Primary EIA/FRED Manifest (Read-Only Fail-Closed) ==="
python3 scripts/fetch_data.py --verify

echo "=== [4/7] Deterministic ARM64 Binary SHA-256 Pin & Portable C Baseline Check ==="
EXP_ARM64="9c2d93d14727b23befb98ad316a7511a5b4f32c56bc9c2ff55bebb0f72914c06"
ACTUAL_ARM64="$(shasum -a 256 dist/oilhedge_arm64 | awk '{print $1}')"
if [ "$ACTUAL_ARM64" != "$EXP_ARM64" ]; then
    echo "FAIL: dist/oilhedge_arm64 SHA-256 mismatch: actual=$ACTUAL_ARM64 expected=$EXP_ARM64" >&2
    exit 1
fi
echo "OK: dist/oilhedge_arm64 pinned sha256=$ACTUAL_ARM64"

# Confirm byte-for-byte deterministic reproduction without mutating dist/
python3 - <<'PY'
import hashlib
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "scripts")
from build_asm import build_kernel, emit_macho

text_b, const_b, _ = build_kernel()
with tempfile.TemporaryDirectory() as td:
    tmp_bin = Path(td) / "oilhedge_arm64"
    emit_macho(text_b, const_b, tmp_bin)
    got = hashlib.sha256(tmp_bin.read_bytes()).hexdigest()
    exp = hashlib.sha256(Path("dist/oilhedge_arm64").read_bytes()).hexdigest()
    assert got == exp, f"Non-deterministic ARM64 rebuild: {got} != {exp}"
print("OK: dist/oilhedge_arm64 reproduces byte-for-byte deterministically (inline SHA-256 LC_CODE_SIGNATURE)")
PY

# C baselines vary by host Clang/SDK version; verify executable, -mcpu=native warning-free compile, & log hashes
for cbin in dist/oilhedge_c dist/oilhedge_c_simd; do
    if [ ! -x "$cbin" ]; then
        echo "FAIL: missing or non-executable C baseline $cbin" >&2
        exit 1
    fi
    CSHA="$(shasum -a 256 "$cbin" | awk '{print $1}')"
    echo "OK: $cbin executable (host Clang sha256=$CSHA)"
done
TMP_CC_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_CC_DIR"' EXIT
clang -O3 -mcpu=native -Wall -Wextra -Werror -fno-tree-vectorize -fno-slp-vectorize c_ref/oilhedge_ref.c -lm -o "$TMP_CC_DIR/oilhedge_c"
clang -O3 -mcpu=native -Wall -Wextra -Werror -DUSE_NEON c_ref/oilhedge_ref.c -lm -o "$TMP_CC_DIR/oilhedge_c_simd"
echo "OK: c_ref/oilhedge_ref.c compiles cleanly with -O3 -mcpu=native -Wall -Wextra -Werror (scalar + NEON-SIMD)"

echo "=== [5/7] Standalone ARM64+NEON Mach-O & Operand-Aware Disassembly Gate ==="
ARM_SZ="$(stat -f%z dist/oilhedge_arm64)"
if [ "$ARM_SZ" -gt 65536 ]; then
    echo "FAIL: dist/oilhedge_arm64 size $ARM_SZ > 65536" >&2
    exit 1
fi
OT_LINES="$(otool -L dist/oilhedge_arm64 | wc -l | tr -d ' ')"
if [ "$OT_LINES" -ne 1 ]; then
    echo "FAIL: dist/oilhedge_arm64 links external dylibs:" >&2
    otool -L dist/oilhedge_arm64 >&2
    exit 1
fi
NM_OUT="$(nm -u dist/oilhedge_arm64 2>/dev/null)"
if [ -n "$NM_OUT" ]; then
    echo "FAIL: dist/oilhedge_arm64 has undefined symbols: $NM_OUT" >&2
    exit 1
fi
codesign -vvv dist/oilhedge_arm64 2>&1 | head -n 2
# Capture full otool -tV output cleanly (NEVER pipe otool into grep -q under pipefail!)
python3 - <<'PY'
import subprocess
import sys

sys.path.insert(0, "scripts")
from build_asm import audit_disassembly

dis = subprocess.check_output(["otool", "-tV", "dist/oilhedge_arm64"], text=True)
total_insns, vec_alu, total_neon = audit_disassembly(dis)
print(f"OK: operand-aware disassembly clean ({total_insns} insns, {total_neon} NEON = {vec_alu} vec ALU/perm + {total_neon - vec_alu} Q-mem, zero x18/w18/udf, legal sp/xzr/wzr, 32B stp q spacing)")
PY

echo "=== [6/7] Receipt, Chart & Programmatic README Consistency Gate ==="
for f in results/empirical_results.json results/benchmark_results.json results/math_ulp_audit.json assets/header.jpg assets/oilhedge_benchmark.png README.md; do
    if [ ! -s "$f" ]; then
        echo "FAIL: missing or empty artifact $f" >&2
        exit 1
    fi
done
python3 - <<'PY'
import json

bench = json.loads(open("results/benchmark_results.json", encoding="utf-8").read())
emp = json.loads(open("results/empirical_results.json", encoding="utf-8").read())
ulp = json.loads(open("results/math_ulp_audit.json", encoding="utf-8").read())

assert bench["speedups"]["arm64_vs_c_scalar"] > 1.8
assert bench["parity"]["arm64_vs_c_simd"]["ch_max_abs"] < 1e-11
assert bench["parity"]["arm64_vs_c_simd"]["ss_gll_max_abs"] < 1e-7
assert bench["parity"]["arm64_vs_c_simd"]["ss_ll_mle_abs"] < 1e-5
assert emp["primary_panel"]["parity_checks"]["kalman_ll_rel_err"] < 1e-11
assert emp["primary_panel"]["parity_checks"]["max_causal_ols_he_oos_abs_err"] < 1e-12
assert emp["primary_panel"]["parity_checks"]["max_causal_ewma_he_oos_abs_err"] < 1e-12
assert emp["april_20_2020_event"]["kernel_fail_closed_exit_code"] == 23
assert emp["primary_panel"]["schwartz_smith"]["ll_mle"] > 76290.0
assert emp["regimes"]["pre_2020"]["schwartz_smith"]["ll_mle"] > 66224.0
assert emp["regimes"]["post_2020_futures"]["schwartz_smith"]["ll_mle"] >= 15520.0
assert ulp["binaries"]["oilhedge_arm64"]["ln_max_ulp"] < 2.2
assert ulp["binaries"]["oilhedge_arm64"]["exp_max_ulp_full_range"] < 2.2
fc = bench["fair_c_reaudit_m5max"]
assert fc["verdict"] == "RECLASSIFIED_PARITY"
assert fc["live_fair_ratio"] <= 1.05
assert fc["parity_fair_vs_arm64"]["nan_mismatch"] == 0
assert fc["parity_fair_vs_arm64"]["max_abs_diff"] < 1e-5
print("OK: all JSON receipts satisfy convergence, parity, causal zero-look-ahead, fair-C re-audit, domain, and ULP bounds")
PY

echo "=== [7/7] Live Pytest Suite (All Exit Codes, FIFO, Stress N=300/B=8192, Causal, Math Probe, Parity, Manifest) ==="
if command -v pytest >/dev/null 2>&1; then
    pytest -v tests/test_oilhedge.py
elif command -v uv >/dev/null 2>&1; then
    uv run --with pytest --with numpy --with mpmath pytest -v tests/test_oilhedge.py
else
    python3 -m pytest -v tests/test_oilhedge.py
fi

echo "=== ALL VERIFICATION GATES PASSED ==="
