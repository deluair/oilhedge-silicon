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

echo "=== [2/7] Privacy & Repo Hygiene Scan ==="
python3 - <<'PY'
import re
from pathlib import Path

root = Path(".")
# Assemble private-literal checks without embedding raw forbidden strings in verify.sh
p_home = "/" + "Users" + "/"
p_tmp = "/" + "tmp" + "/"
p_hosts = [
    "dulal" + "m5",
    "m" + "m4",
    "m" + "4",
    "m" + "s5",
    "agent" + "box",
    "dot" + "files",
]
p_email = re.compile(r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

skip_dirs = {".git", ".pytest_cache", "__pycache__", "data", "dist", "assets"}
text_exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".txt", ".yml", ".yaml", ""}

bad = []
for p in root.rglob("*"):
    if any(part in skip_dirs for part in p.parts):
        continue
    if not p.is_file() or p.suffix not in text_exts:
        continue
    if p.name == "verify.sh":
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if p_home in txt or p_tmp in txt:
        bad.append((str(p), "private absolute path"))
    for h in p_hosts:
        if re.search(rf"\b{re.escape(h)}\b", txt):
            bad.append((str(p), f"private hostname ({h})"))
    for m in p_email.finditer(txt):
        bad.append((str(p), f"non-noreply email ({m.group(0)})"))

if bad:
    for path, reason in bad:
        print(f"PRIVACY FAIL: {path}: {reason}")
    raise SystemExit(1)
print("OK: zero private paths, hostnames, or personal emails")
PY

echo "=== [3/7] Pinned Primary EIA/FRED Manifest (Read-Only Fail-Closed) ==="
python3 scripts/fetch_data.py --verify

echo "=== [4/7] Exact Binary SHA-256 Pin Verification (All 3 Binaries) ==="
EXP_ARM64="b6e9536d08ffdcb775e93fd80f9d9e2038656bc5eb2b2342183ba5b9bd644f7a"
EXP_C="eb21f874d031aa92122201dcce2071ea36b49f7b0cc546e58411d968e058f7b0"
EXP_C_SIMD="dbe5e5d80aaae67dd911b379733933e2a7479c53c2dd63aaef1eedf513743996"

check_sha() {
    local file="$1"
    local expected="$2"
    local actual
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
    if [ "$actual" != "$expected" ]; then
        echo "FAIL: SHA-256 mismatch for $file: actual=$actual expected=$expected" >&2
        exit 1
    fi
    echo "OK: $file sha256=$actual"
}

check_sha "dist/oilhedge_arm64" "$EXP_ARM64"
check_sha "dist/oilhedge_c" "$EXP_C"
check_sha "dist/oilhedge_c_simd" "$EXP_C_SIMD"

echo "=== [5/7] Standalone ARM64+NEON Mach-O Hygiene Gate ==="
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
if otool -tV dist/oilhedge_arm64 | grep -Eq '(^|[^0-9a-fA-Fx])(x18|w18)\b|\budf\b'; then
    echo "FAIL: forbidden x18/w18/udf found in disassembly" >&2
    exit 1
fi
echo "OK: dist/oilhedge_arm64 ($ARM_SZ bytes <= 65536 B, zero dylibs, empty nm -u, valid codesign, clean disassembly)"

echo "=== [6/7] Receipt & Chart Completeness Gate ==="
for f in results/empirical_results.json results/benchmark_results.json results/math_ulp_audit.json assets/header.jpg assets/oilhedge_benchmark.png; do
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
assert bench["speedups"]["arm64_vs_c_simd"] > 1.0, "ARM64 kernel must beat NEON-C baseline"
assert bench["speedups"]["arm64_vs_c_scalar"] > 2.0
assert bench["parity"]["max_abs_diff_arm64_vs_c_simd"] < 1e-7
assert emp["primary_panel"]["parity_checks"]["kalman_ll_rel_err"] < 1e-11
assert emp["april_20_2020_event"]["kernel_fail_closed_exit_code"] == 23
assert ulp["binaries"]["oilhedge_arm64"]["ln_max_ulp"] < 1.5
assert ulp["binaries"]["oilhedge_arm64"]["exp_max_ulp_full_range"] < 2.0
print("OK: all JSON receipts satisfy speedup, parity, domain, and ULP bounds")
PY

echo "=== [7/7] Pytest Suite (Exact Exit Codes, Alias Guard, Math Probe, Parity, Manifest) ==="
pytest -v tests/test_oilhedge.py

echo "=== ALL VERIFICATION GATES PASSED ==="
