![oilhedge-silicon banner](assets/header.jpg)

# oilhedge-silicon

**Crude Oil Basis Risk, Dynamic Minimum-Variance Cross-Hedging (OLS / ECM / Rolling-252d / DCC-EWMA), Tail-Risk Reduction (Historical & Cornish-Fisher VaR/ES), and Schwartz-Smith (2000) Two-Factor Spot/Futures Kalman Filter MLE — in Raw Apple Silicon ARM64 + NEON.**

A standalone **33,104-byte (`32.3 KB`)** ad-hoc codesigned macOS ARM64 Mach-O binary (`dist/oilhedge_arm64`) with **zero libc, zero libm, and zero dynamic library imports** (`otool -L` empty, `nm -u` empty `rc=0`), written directly in ARM64 + NEON machine code (`886` NEON instructions) and benchmarked against fair, unhandicapped `-O3 -mcpu=native` scalar C (`oilhedge_c`) and `<arm_neon.h>` NEON-C (`oilhedge_c_simd`) baselines on identical public U.S. EIA and FRED energy commodity data.

---

## Empirical & Apple Silicon Benchmark Overview

![Empirical results and Apple Silicon benchmark](assets/oilhedge_benchmark.png)

All numbers in this document and chart are read directly from committed JSON receipts:
- [`results/empirical_results.json`](results/empirical_results.json)
- [`results/benchmark_results.json`](results/benchmark_results.json)
- [`results/math_ulp_audit.json`](results/math_ulp_audit.json)

---

## 1. Primary Public Energy Commodity Data (Zero Mock Data)

All raw datasets are 100% public primary series fetched directly from the U.S. Energy Information Administration (EIA) and FRED (Federal Reserve Bank of St. Louis, redistributing EIA daily spot benchmarks), pinned by exact byte length and SHA-256 in [`data/manifest.json`](data/manifest.json) and verified read-only via `python3 scripts/fetch_data.py --verify`:

| File | Series | Source | Span | Raw Obs | Min | Max |
|---|---|---|---|---:|---:|---:|
| `RCLC1d.xls` | NYMEX WTI Futures Contract 1 (`F1`, $/bbl) | U.S. EIA | `1983-04-04` – `2024-04-05` | 10,183 | `-37.63` | `145.29` |
| `RCLC2d.xls` | NYMEX WTI Futures Contract 2 (`F2`, $/bbl) | U.S. EIA | `1985-01-02` – `2024-04-05` | 9,594 | `10.54` | `145.86` |
| `RCLC3d.xls` | NYMEX WTI Futures Contract 3 (`F3`, $/bbl) | U.S. EIA | `1983-03-30` – `2024-04-05` | 10,219 | `10.58` | `146.13` |
| `RCLC4d.xls` | NYMEX WTI Futures Contract 4 (`F4`, $/bbl) | U.S. EIA | `1985-01-02` – `2024-04-05` | 9,551 | `10.71` | `146.43` |
| `DCOILWTICO.csv` | WTI Cushing Spot ($/bbl) | FRED / EIA | `1986-01-02` – `2026-12-22` | 9,571 | `-36.98` | `145.31` |
| `DCOILBRENTEU.csv` | Europe Brent Spot ($/bbl) | FRED / EIA | `1987-05-20` – `2026-12-22` | 9,157 | `9.10` | `143.95` |
| `DHOILNYH.csv` | NY Harbor No. 2 Heating Oil / ULSD ($/gal → ×42 $/bbl) | FRED / EIA | `1986-06-02` – `2026-12-22` | 8,854 | `0.28` | `5.16` |
| `DJFUELUSGULF.csv` | U.S. Gulf Coast Jet Fuel ($/gal → ×42 $/bbl) | FRED / EIA | `1990-04-02` – `2026-12-22` | 8,105 | `0.28` | `5.07` |
| `DGASUSGULF.csv` | U.S. Gulf Coast Gasoline ($/gal → ×42 $/bbl) | FRED / EIA | `1986-06-02` – `2026-12-22` | 9,266 | `0.28` | `4.87` |

**Vintage & Calendar Disclosure:**
- U.S. EIA halted daily updates to legacy `RCLC1d.xls`–`RCLC4d.xls` NYMEX futures workbooks on **`2024-04-05`**, whereas FRED/EIA spot series continue live through **`2026-12-22`**. Rather than forward-filling or fabricating futures prices after April 2024, we evaluate:
  1. **Primary Futures-Hedged Panel (`1990-04-02` – `2024-04-05`, `N = 5,582` strictly aligned positive trading days):** NYMEX WTI `F1` hedging all 5 spot benchmarks.
  2. **Primary Schwartz-Smith Term-Structure Panel (`2000-01-04` – `2024-04-05`, `N = 5,856` positive trading days):** Full 4-maturity NYMEX WTI futures curve (`F1..F4`, $T_m = m/12$ yr).
  3. **Regime Comparisons:** Pre-2020 (`2000–2019`, `N = 3,682` cross-hedge / `4,812` curve days) vs. Post-2020 (`2020-05–2024-04`, `N = 964` / `986` days), plus a labelled **2024–2026 Live Spot Continuation (`2024-04-08` – `2026-12-22`, `N = 667` days)** using `DCOILWTICO` WTI Spot as the live benchmark.

### Handling of the Historic April 20, 2020 Negative WTI Event
On **`2020-04-20`**, Cushing storage exhaustion drove **WTI Cushing Spot to `-$36.98/bbl`** and **NYMEX WTI Front-Month (`F1`) to `-$37.63/bbl`** (while `F2` settled at `+$20.43/bbl` and Brent Spot at `+$17.32/bbl`).
- **Fail-Closed Kernel Domain Guard:** Passing raw April 20, 2020 prices directly into `dist/oilhedge_arm64` immediately fails closed with **`EXIT_DOMAIN = 23`** before any logarithm or state-space evaluation — zero silent `NaN` propagation (verified in both `scripts/run_empirical.py` and `tests/test_oilhedge.py`).
- **Empirical Treatment:** The single non-positive trading day (`2020-04-20`) is excluded from log-return and log-futures panels (`5,583 → 5,582` and `5,857 → 5,856`), and we report Pre-2020 (`2000–2019`) vs. Post-2020 (`2020-05–2024-04`) regimes separately to isolate the post-pandemic structural shift cleanly.

---

## 2. Empirical Findings

### 2.1 Multi-Horizon Cross-Hedging & Tail-Risk Reduction (`1990–2024`, `N = 5,582`, NYMEX WTI `F1` Hedge)

Out-of-sample (OOS) metrics are evaluated strictly on the trailing 40% holdout window (`N_oos = 2,233` days at $h=1$) with zero look-ahead for static OLS/ECM (trained on first 60%), Rolling-252d, and DCC-EWMA ($\lambda = 0.94$). Confidence intervals are 95% circular block bootstrap ($B = 2{,}000$, block length $L = 21$ trading days).

| Spot Benchmark | Horizon | $\beta^*_{\text{OLS}}$ [95% Block Boot CI] | $\beta^*_{\text{ECM}}$ ($\delta$ speed) | OOS HE: OLS / ECM / Roll-252 / **EWMA** | Hist 95% VaR Red. (EWMA) | Hist 95% ES Red. (EWMA) | Hist 99% VaR Red. (EWMA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **WTI Cushing Spot** | `h = 1d` | `0.989` [`0.946, 1.027`] | `0.993` (`-0.385`) | `89.0% / 89.1% / 89.9% /` **`89.9%`** | **88.0%** | **76.3%** | **74.9%** |
| | `h = 5d` | `1.021` [`0.994, 1.049`] | `1.011` (`-0.883`) | `92.4% / 92.4% / 92.6% /` **`92.7%`** | **87.7%** | **78.2%** | **82.4%** |
| | `h = 21d` | `1.017` [`1.002, 1.037`] | `1.015` (`-0.910`) | `98.0% / 98.0% / 98.0% /` **`98.1%`** | **94.3%** | **90.9%** | **93.1%** |
| **Europe Brent Spot** | `h = 1d` | `0.794` [`0.719, 0.860`] | `0.798` (`-0.055`) | `65.2% / 65.3% / 64.0% /` **`62.6%`** | **40.7%** | **36.1%** | **39.3%** |
| | `h = 5d` | `0.937` [`0.890, 0.982`] | `0.946` (`-0.121`) | `82.1% / 82.1% / 81.8% /` **`81.8%`** | **60.1%** | **60.5%** | **58.9%** |
| | `h = 21d` | `1.006` [`0.956, 1.046`] | `1.014` (`-0.266`) | `91.5% / 91.5% / 91.6% /` **`93.0%`** | **66.0%** | **75.3%** | **80.5%** |
| **NYH ULSD Heating Oil** | `h = 1d` | `0.691` [`0.597, 0.793`] | `0.692` (`-0.030`) | `40.9% / 40.9% / 47.2% /` **`48.6%`** | **31.6%** | **25.0%** | **19.8%** |
| | `h = 5d` | `0.759` [`0.681, 0.845`] | `0.758` (`-0.109`) | `54.0% / 54.1% / 58.1% /` **`60.8%`** | **45.8%** | **34.3%** | **28.4%** |
| | `h = 21d` | `0.809` [`0.707, 0.932`] | `0.812` (`-0.277`) | `55.5% / 55.9% / 63.9% /` **`71.5%`** | **53.7%** | **45.3%** | **41.9%** |
| **USGC Jet Fuel** | `h = 1d` | `0.711` [`0.647, 0.782`] | `0.712` (`-0.033`) | `48.1% / 48.1% / 49.2% /` **`49.1%`** | **29.1%** | **23.2%** | **9.8%** |
| | `h = 5d` | `0.793` [`0.720, 0.868`] | `0.791` (`-0.137`) | `52.4% / 52.4% / 53.5% /` **`55.3%`** | **33.9%** | **29.2%** | **26.4%** |
| | `h = 21d` | `0.884` [`0.829, 0.934`] | `0.880` (`-0.307`) | `68.8% / 69.0% / 70.0% /` **`74.3%`** | **48.7%** | **48.7%** | **44.5%** |
| **USGC Gasoline** | `h = 1d` | `0.740` [`0.681, 0.807`] | `0.745` (`-0.034`) | `41.2% / 41.1% / 41.3% /` **`39.9%`** | **26.8%** | **24.1%** | **19.1%** |
| | `h = 5d` | `0.813` [`0.730, 0.902`] | `0.838` (`-0.148`) | `46.6% / 46.2% / 46.5% /` **`49.2%`** | **29.9%** | **33.1%** | **30.8%** |
| | `h = 21d` | `0.917` [`0.814, 1.022`] | `0.967` (`-0.428`) | `64.9% / 64.4% / 63.3% /` **`71.5%`** | **49.7%** | **55.4%** | **47.9%** |

**Key Economic Takeaways:**
1. **Horizon Effect & Non-Synchronous Settlement Noise:** Daily cross-hedging of Europe Brent with NYMEX WTI achieves only `65.2%` OOS variance reduction ($\beta = 0.794$) due to London/New York closing-time asynchronicity; extending to monthly (`h = 21d`) removes timing microstructure noise and lifts hedge effectiveness to **`93.0%`** ($\beta = 1.006$).
2. **Dynamic DCC-EWMA Beats Static OLS on Crack-Spread Regimes:** For NY Harbor ULSD Heating Oil, DCC-EWMA improves OOS variance reduction by **+7.7 pp** daily (`40.9% → 48.6%`) and **+16.0 pp** monthly (`55.5% → 71.5%`), tracking refining-margin regime shifts (2008, 2020, 2022) that static OLS misses.
3. **Basis Mean-Reversion Speed ($\delta$):** ECM error-correction speed on WTI Spot vs. WTI `F1` is `-0.385` per day (`-0.910` per month), confirming rapid physical arbitrage at Cushing, versus `-0.030` to `-0.055` per day for cross-product crack spreads.
4. **Live 2024–2026 Continuation (`2024-04-08` – `2026-12-22`, `N = 667`, WTI Spot benchmark):** Monthly (`h = 21d`) DCC-EWMA OOS hedge effectiveness remains strong for Brent (`81.7%`), NYH ULSD (`80.5%`), and USGC Jet Fuel (`81.8%`), while USGC Gasoline reflects seasonal blending-spread dispersion (`59.1%`).

### 2.2 Schwartz-Smith (2000) Two-Factor Spot/Futures Kalman Filter MLE

State-space decomposition $\ln S_t = \chi_t + \xi_t$ (mean-reverting short-term deviation $\chi_t$ + long-run equilibrium Brownian motion $\xi_t$) estimated via exact 2×2 Woodbury Kalman filter log-likelihood across NYMEX `F1..F4` (`2,048`-point profile-likelihood grid + `8`-start unconstrained Nelder-Mead MLE):

| Regime | Sample Span (`N`) | $\hat{\kappa}$ (yr⁻¹) | Half-Life $t_{1/2}$ | $\hat{\sigma}_\chi$ | $\hat{\sigma}_\xi$ | $\hat{\rho}_{\chi\xi}$ | $\hat{\sigma}_{\text{meas}}$ | Log-Lik $\ell(\hat{\theta})$ | Curve RMSE (log / $/bbl `F1..F4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Sample** | `2000-01-04` – `2024-04-05` (`5,856`) | **`3.8744`** | **`45.1 d`** (`0.179 yr`) | `32.9%` | `34.1%` | `+0.193` | `0.433%` | `76,283.16` | **`0.333%`** (`$0.14 / $0.19 / $0.11 / $0.16`) |
| **Pre-2020** | `2000-01-04` – `2019-12-31` (`4,812`) | **`3.1217`** | **`56.0 d`** (`0.222 yr`) | `26.7%` | `30.8%` | `+0.078` | `0.346%` | `66,218.86` | **`0.267%`** (`$0.14 / $0.17 / $0.09 / $0.13`) |
| **Post-2020** | `2020-05-01` – `2024-04-05` (`986`) | **`0.7169`** | **`243.6 d`** (`0.967 yr`) | `52.6%` | `40.6%` | `-0.595` | `0.164%` | `15,487.07` | **`0.124%`** (`$0.08 / $0.09 / $0.05 / $0.07`) |

- **Independent Dense 4×4 NumPy Kalman Parity:** At the recovered full-sample MLE, `dist/oilhedge_arm64` matches an independent dense $4\times 4$ `np.linalg.slogdet` / `np.linalg.solve` Kalman filter to **`5.36e-14` relative error** (`76283.15568135` vs. `76283.15568135`).
- **Structural Regime Shift:** Post-2020 oil markets (`2020-05` – `2024-04`, spanning pandemic reopening, OPEC+ supply discipline, and the 2022 European energy crisis) exhibit nearly twice the short-term volatility (`52.6%` vs. `26.7%`), a negative short/long correlation (`-0.595`), and a **4.4× longer short-term mean-reversion half-life** (`243.6` trading days vs. `56.0` pre-2020).

---

## 3. Apple Silicon M5 Max Benchmarks & Math ULP Audit

### 3.1 Compute Performance (Full Workload, Identical Inputs & Algorithms)

Workload: `5` spot assets × `3` horizons × `5,582` days (`OLS + ECM + Rolling-252d + DCC-EWMA + VaR/ES + B = 2,000 circular block bootstrap, L = 21`) + Schwartz-Smith `2,048`-point profile-likelihood grid + `8`-start `150`-iter Nelder-Mead MLE over `5,856` daily 4-maturity curve observations (`42,232` output `f64` values). Measured on **Apple M5 Max** (`macOS 26.5`, `arm64`) across 7 warm trials using matched hardware `CNTVCT_EL0` / `CNTFRQ_EL0` timer boundaries:

| Implementation | Build / Architecture | Binary Size | Hardware Compute (Median) | Wall-Clock (Median) | Bootstrap (`B=2,000`) | SS Grid (`2,048`) | SS Nelder-Mead + CH | Speedup vs Scalar C | Speedup vs Fair NEON-C |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dist/oilhedge_arm64`** | **Raw ARM64+NEON Mach-O (Zero libc/libm, 886 NEON insns)** | **33,104 B** | **`138.33 ms`** | **`141.35 ms`** | `37.92 ms` | `28.63 ms` | `72.65 ms` | **`2.56×`** | **`1.19×`** |
| `dist/oilhedge_c_simd` | Fair NEON-C (`clang -O3 -mcpu=native -DUSE_NEON`) | 50,864 B | `164.55 ms` | `167.41 ms` | `42.69 ms` | `33.59 ms` | `88.48 ms` | `2.15×` | `1.00×` |
| `dist/oilhedge_c` | Scalar C (`clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`) | 50,744 B | `353.83 ms` | `357.17 ms` | `142.71 ms` | `107.88 ms` | `103.31 ms` | `1.00×` | `0.47×` |
| Python / NumPy | Scaled sub-run extrapolation (200/30k boot + 4/3,728 dense 4×4 KF) | — | `~229,725 ms` (est.) | — | — | — | — | `~1,661×` (ARM64) | — |

- **Cross-Binary Parity:** Max absolute difference across all `42,232` output doubles (including `ll_mle ≈ 76,283` and `AIC ≈ -152,550`): **`5.62e-09`** vs. `oilhedge_c_simd` and **`5.58e-09`** vs. `oilhedge_c` (`< 4e-14` relative error).
- **Why `oilhedge_arm64` Beats Fair `-O3 -mcpu=native` NEON-C (`1.19×`):**
  1. **Zero-Spill Interleaved Dual-Stream (`2 × .2d`) Kalman Filter:** Clang's `-O3` NEON-C spills registers to the stack `256` times inside `ss_kalman_ll_4pt_neon` (`1,012` instructions). Our raw ARM64+NEON kernel keeps all 12 state vectors (`chi, xi, p11, p12, p22, acc` for groups A & B) permanently in `v0..v11`, issues **all four `fdiv.2d`** (`1/delA, 1/delB, tA, tB`) simultaneously *before* the 4-maturity innovation block to hide 100% of divide latency, and evaluates dual-stream Estrin `ln(del)` interleaved with state updates.
  2. **4-Chain Unrolled 2-Block-Paired Block Bootstrap + Branchless `umulh` Barrett Remainder:** Eliminates inner-loop branches and scalar tail latency stalls on `L = 21`, and replaces 8 million `udiv` remainders in `xorshift64* % n_ret` with bit-exact 64-bit `umulh` reciprocal arithmetic.

### 3.2 Direct Transcendental Math ULP Audit (`Mode 2` vs. 60-Digit `mpmath`, `N = 2,048`)

| Routine | Implementation | Tested Domain | Mean ULP | Max ULP | Edge Probe Verification |
|---|---|---|---:|---:|---|
| `_ln_2d` | Branchless `2^54` subnormal normalization + 8-term Estrin minimax | `[5e-324, 1.79769e308]` | `0.006` | **`1.052`** | `ln(5e-324) = -744.4400719213812` (`0.389 ULP`); `ln(DBL_MAX)` (`0.208 ULP`) |
| `_exp_2d` | Cody-Waite Hi/Lo reduction + degree-13 Estrin + split-$k$ scaling | `[-745.13, +709.7827]` | `0.461` | **`1.791`** | `exp(-745.13) = 5e-324` (`0.498 ULP`); `exp(709.7827) = 1.79767e308` (`0.369 ULP`) |

---

## 4. Security, Hardening & Exact Exit-Code Contract

`dist/oilhedge_arm64`, `dist/oilhedge_c`, and `dist/oilhedge_c_simd` enforce identical fail-closed hardening:

| Exit Code | Condition | Hardening Mechanism |
|---:|---|---|
| `0` | Success | Valid output written after full post-compute finiteness sweep |
| `10` | Bad `argc != 3` | CLI expects exactly `<in.bin> <out.bin>` |
| `11` | Input `open()` failed | Non-existent or unreadable input path |
| `12` | Input `fstat64` / size invalid | Rejects non-regular files (directories/FIFOs), `< 64 B`, or `> 64 MB` |
| `13` | Output `open()` / `fstat64` failed | Output opened `O_WRONLY \| O_CREAT` (**no `O_TRUNC`**) |
| `14` | Input/output aliasing | `(st_dev, st_ino)` match detected **before** `ftruncate`; input stays 100% intact |
| `15` | `mmap` / `read()` failed or concurrent resize | Full `read()` loop into private `MAP_PRIVATE \| MAP_ANON` buffer + EOF check |
| `16` | `ftruncate` / `write()` failed | Complete write loop checking short writes & syscall carry flag |
| `17` | `close(out_fd)` failed | Explicit `SYS_CLOSE` return-code check |
| `20` | Malformed header | Checks magic `OILH`, version `1`, mode `1\|2`, flags `0` |
| `21` | Dimension / byte-size mismatch | Bounds-checks every dimension and exact payload byte length |
| `22` | Non-finite input (`NaN` / `±Inf`) | Sweeps IEEE-754 exponent mask `0x7FF0000000000000` on every input `f64` |
| `23` | Domain violation | Rejects `price <= 0` (incl. April 20, 2020 `-$37.63`), invalid `lambda`, `rho`, `kappa`, `sigma`, `rng_seed == 0`, or out-of-range Mode 2 probe inputs |
| `30` | Non-finite output (`NaN` / `±Inf`) | Post-compute `0x7FF` sweep on **every** output scalar & array before write |

---

## 5. Reproduction & Verification

```bash
# 1. Verify pinned primary EIA/FRED raw data (read-only, fail-closed)
python3 scripts/fetch_data.py --verify

# 2. Rebuild raw ARM64+NEON Mach-O binary & C baselines (optional; prebuilt pinned in dist/)
python3 scripts/build_asm.py
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize c_ref/oilhedge_ref.c -lm -o dist/oilhedge_c
clang -O3 -mcpu=native -DUSE_NEON c_ref/oilhedge_ref.c -lm -o dist/oilhedge_c_simd

# 3. Run full end-to-end verification gate (privacy, zero .github, SHA-256, Mach-O, receipts, 23 pytests)
./scripts/verify.sh
```

---

## 6. Scope, Limitations & Where We Lose

Candid engineering & econometric boundaries:
1. **Where We Lose to C Compilers & Higher-Level Libraries:**
   - **Portability:** `dist/oilhedge_arm64` targets macOS Apple Silicon (`arm64` Darwin syscalls + Mach-O `LC_MAIN`) exclusively. Linux `aarch64` or `x86_64` requires `c_ref/oilhedge_ref.c`.
   - **Small-Batch Startup / Maintainability:** On tiny inputs (`< 1 ms` compute), process launch (`~3 ms`) dominates and raw assembly offers zero practical advantage over `-O3` NEON-C (`oilhedge_c_simd`). Maintaining raw machine-code encoders is far costlier than C intrinsics when algorithms change frequently.
   - **Single-Core Scope:** All three binaries execute single-threaded to keep the comparison cleanly controlled; multi-core GCD/pthreads or GPU dispatch would beat single-core `138 ms` on much larger `N > 100k` grids.
2. **Econometric Model Limitations:**
   - **Isotropic Diagonal Measurement Noise ($H = \sigma_{\text{meas}}^2 I_4$):** The exact 2×2 Woodbury reduction assumes common diagonal measurement variance across `F1..F4`. Heteroscedastic per-maturity measurement errors $\text{diag}(\sigma_1^2, \dots, \sigma_4^2)$ would require a weighted Gram matrix $Z' H^{-1} Z$ (straightforward extension, not implemented here).
   - **Log-Price Domain & Negative Oil Prices:** Standard log-return cross-hedging and Schwartz-Smith (2000) log-affine futures pricing are undefined at $P_t \le 0$ (April 20, 2020). Dollar-change ($\Delta S, \Delta F$) or Bachelier/shifted-log models are required if negative-price days must remain inside a continuous state-space likelihood.
   - **EIA Futures Coverage Cutoff (`2024-04-05`):** Because EIA discontinued daily `RCLC1..4` updates on April 5, 2024, our `2024-04` – `2026-12` continuation uses WTI Spot (`DCOILWTICO`) as the hedge benchmark rather than live NYMEX futures settlements.
   - **Nelder-Mead Local Convergence:** Multi-start Nelder-Mead (`8` starts × `150` iterations from a `2,048`-point grid) is derivative-free and robust, though analytic Kalman score / L-BFGS could tighten high-dimensional parameter standard errors further.

---

## License & Author

MIT License — Copyright (c) 2026 **Md Deluair Hossen** (`deluair@users.noreply.github.com`).
