![oilhedge-silicon banner](assets/header.jpg)

# oilhedge-silicon

**Crude Oil Basis Risk, Zero-Look-Ahead Dynamic Minimum-Variance Cross-Hedging (OLS / ECM / Rolling-252d / RiskMetrics EWMA), Tail-Risk Reduction (Historical & Cornish-Fisher VaR/ES), and Converged Schwartz-Smith (2000) Two-Factor Spot/Futures Kalman Filter MLE — in Raw Apple Silicon ARM64 + NEON.**

A standalone **33,152-byte (`32.4 KB`)** deterministic inline-signed macOS ARM64 Mach-O binary (`dist/oilhedge_arm64`, SHA-256 `9c2d93d14727b23befb98ad316a7511a5b4f32c56bc9c2ff55bebb0f72914c06`) with **zero libc, zero libm, and zero dynamic library imports** (`otool -L` empty, `nm -u` empty `rc=0`), written directly in ARM64 + NEON machine code (`3,864` instructions; `896` NEON/SIMD instructions = `595` vector ALU/perm + `301` 128-bit Q load/store) and benchmarked against 100% algorithmically matched `-O3 -mcpu=native` scalar C (`oilhedge_c`) and `<arm_neon.h>` NEON-C (`oilhedge_c_simd`) baselines on real public U.S. EIA and FRED energy commodity data.

---

## Empirical & Apple Silicon Benchmark Overview

![Empirical results and Apple Silicon benchmark](assets/oilhedge_benchmark.png)

Every number in this document and chart is generated programmatically (`scripts/generate_readme.py`, `scripts/make_charts.py`) directly from committed JSON receipts:
- [`data/manifest.json`](data/manifest.json)
- [`results/empirical_results.json`](results/empirical_results.json)
- [`results/benchmark_results.json`](results/benchmark_results.json)
- [`results/math_ulp_audit.json`](results/math_ulp_audit.json)

---

## 1. Primary Public Energy Commodity Data & Calendar Conventions

All raw datasets are 100% public primary series fetched directly from the U.S. Energy Information Administration (EIA) and FRED (Federal Reserve Bank of St. Louis, redistributing EIA daily spot benchmarks), pinned by exact byte length and SHA-256 in [`data/manifest.json`](data/manifest.json) and verified read-only via `python3 scripts/fetch_data.py --verify`. Note that **`DHOILNYH`** measures **NY Harbor No. 2 Heating Oil** (distinct from FRED's ULSD series `DDFUELNYH`).

| File | Series | Source | Span | Raw Obs | Min | Max |
|---|---|---|---|---:|---:|---:|
| `RCLC1d.xls` | Cushing, OK Crude Oil Future Contract 1 (Daily, $/bbl) | U.S. Energy Information Administration (EIA) | `1983-04-04` – `2024-04-05` | 10,183 | `-37.63` | `145.29` |
| `RCLC2d.xls` | Cushing, OK Crude Oil Future Contract 2 (Daily, $/bbl) | U.S. Energy Information Administration (EIA) | `1985-01-02` – `2024-04-05` | 9,594 | `10.54` | `145.86` |
| `RCLC3d.xls` | Cushing, OK Crude Oil Future Contract 3 (Daily, $/bbl) | U.S. Energy Information Administration (EIA) | `1983-03-30` – `2024-04-05` | 10,219 | `10.58` | `146.13` |
| `RCLC4d.xls` | Cushing, OK Crude Oil Future Contract 4 (Daily, $/bbl) | U.S. Energy Information Administration (EIA) | `1985-01-02` – `2024-04-05` | 9,551 | `10.71` | `146.43` |
| `DCOILWTICO.csv` | Crude Oil Prices: West Texas Intermediate (WTI) - Cushing, Oklahoma (Daily, $/bbl) | FRED / U.S. EIA | `1986-01-02` – `2026-12-22` | 9,571 | `-36.98` | `145.31` |
| `DCOILBRENTEU.csv` | Crude Oil Prices: Brent - Europe (Daily, $/bbl) | FRED / U.S. EIA | `1987-05-20` – `2026-12-22` | 9,157 | `9.10` | `143.95` |
| `DHOILNYH.csv` | No. 2 Heating Oil Prices: New York Harbor (Daily, $/gal) [×42 → $/bbl] | FRED / U.S. EIA | `1986-06-02` – `2026-12-22` | 8,854 | `0.28` | `5.16` |
| `DJFUELUSGULF.csv` | Kerosene-Type Jet Fuel Prices: U.S. Gulf Coast (Daily, $/gal) [×42 → $/bbl] | FRED / U.S. EIA | `1990-04-02` – `2026-12-22` | 8,105 | `0.28` | `5.07` |
| `DGASUSGULF.csv` | Conventional Gasoline Prices: U.S. Gulf Coast (Daily, $/gal) [×42 → $/bbl] | FRED / U.S. EIA | `1986-06-02` – `2026-12-22` | 9,266 | `0.28` | `4.87` |

### Per-Asset Alignment, Calendar Gaps & Front-Contract Roll Disclosure
- **No Six-Way Intersection Distortion:** Intersecting all 6 daily series drops ~3,300 weekdays and introduces multi-month gaps (up to 97 days). Instead, each spot/product benchmark is aligned **individually** against NYMEX WTI `F1` (`RCLC1d.xls`), and an explicit monotonically non-decreasing segment-ID vector (`flags = 1`) is passed natively into `dist/oilhedge_arm64`.
- **Gap-Crossing Returns Dropped Natively:** Any horizon-$h$ return spanning a calendar gap **`> 5` calendar days** OR crossing the excluded **`2020-04-20`** negative-WTI break (so `2020-04-17` is **never** bridged to `2020-04-21`) is dropped inside the kernel before OLS, ECM, Rolling-252d, RiskMetrics EWMA, VaR/ES, and block bootstrap calculations.
- **EIA Front-Contract Roll Convention:** EIA `RCLC1`–`RCLC4` are unadjusted rolling nearby NYMEX WTI futures series (rolling shortly before delivery expiration per EIA contract definitions), modeled in the Schwartz-Smith state space with fixed nominal maturities $T_m = m/12$ yr. In the `2000-01-04` – `2024-04-05` curve panel (`N = 5,856`), there are `10` gaps `> 5` calendar days (all in 2000–2006, max `11` days; zero gaps `> 5` days after July 2006) plus the 1-day `2020-04-20` exclusion.
- **EIA Futures Coverage Cutoff (`2024-04-05`):** U.S. EIA halted daily updates to legacy `RCLC1d.xls`–`RCLC4d.xls` workbooks on `2024-04-05`, while FRED/EIA spot series continue through `2026-12-22`. Rather than forward-filling futures, we evaluate per-asset `RCLC1` panels through `2024-04-05` and report a separate `2024-04-08` – `2026-12-22` spot-proxy continuation using `DCOILWTICO`.

| Per-Asset `RCLC1` Panel | Span | Positive Aligned Obs | Gaps `> 5d` (Max) | Valid Returns (`h=1 / 5 / 21`) | Dropped Gap Returns (`h=1 / 5 / 21`) |
|---|---|---:|---:|---:|---:|
| **WTI Cushing Spot** (`DCOILWTICO`) | `1986-01-03` – `2024-04-05` | 8,750 | 69 (`max 14d`) | `8,679` / `8,446` / `7,924` | `70` / `299` / `805` |
| **Europe Brent Spot** (`DCOILBRENTEU`) | `1987-05-20` – `2024-04-05` | 8,223 | 109 (`max 14d`) | `8,112` / `7,736` / `6,895` | `110` / `482` / `1307` |
| **NY Harbor No. 2 Heating Oil** (`DHOILNYH`) | `1986-06-02` – `2024-04-05` | 8,064 | 145 (`max 21d`) | `7,917` / `7,498` / `6,799` | `146` / `561` / `1244` |
| **U.S. Gulf Coast Jet Fuel** (`DJFUELUSGULF`) | `1990-04-02` – `2024-04-05` | 7,353 | 110 (`max 18d`) | `7,241` / `6,894` / `6,095` | `111` / `454` / `1237` |
| **U.S. Gulf Coast Gasoline** (`DGASUSGULF`) | `1986-06-02` – `2024-04-05` | 8,470 | 64 (`max 25d`) | `8,404` / `8,164` / `7,459` | `65` / `301` / `990` |

### Handling of the Historic April 20, 2020 Negative WTI Event
On **`2020-04-20`**, Cushing storage exhaustion drove **WTI Cushing Spot to `-$36.98/bbl`** and **NYMEX WTI `F1` to `-$37.63/bbl`** (while `F2` settled at `+$20.43/bbl` and Europe Brent Spot at `+$17.36/bbl`).
- **Fail-Closed Kernel Domain Guard:** Passing raw April 20, 2020 prices directly into `dist/oilhedge_arm64`, `dist/oilhedge_c`, or `dist/oilhedge_c_simd` fails closed with **`EXIT_DOMAIN = 23`** before any logarithm or state-space evaluation.
- **Empirical Treatment:** `2020-04-20` is excluded from log-return and log-futures panels (1 trading day), and an explicit segment break separates `2020-04-17` from `2020-04-21` so zero returns bridge the event.

---

## 2. Empirical Findings (Strict Zero Look-Ahead)

### 2.1 Multi-Horizon Cross-Hedging & Tail-Risk Reduction (Per-Asset Panels vs. NYMEX WTI `F1`)

**Strict Causal Information Set:** For horizon $h \in \{1, 5, 21\}$, return $r_i = \ln(P_{i+h} / P_i)$ spans $[i, i+h]$ and is **not observed until day $i+h$**. At initiation day $t = \text{orig\_i}[v]$:
- Rolling-252d and **RiskMetrics EWMA** ($\lambda = 0.94$ covariance ratio; not DCC) incorporate **only** returns $u$ with $\text{orig\_i}[u] + h \le t$ (an exact $h-1$ lag on contiguous daily observations).
- Static OLS and ECM training sets end strictly at $\text{orig\_i}[j] + h \le \text{orig\_i}[\text{oos\_start}]$ (zero overlap with the trailing 40% OOS holdout).
- Confidence intervals are 95% circular block bootstrap ($B = 2{,}000$): $L = 21$ trading days for $h \in \{1, 5\}$, and †$L = 42 = 2h$ trading days for overlapping monthly $h = 21$ returns (because $L = 21$ equals the $h = 21$ overlap window and understates serial dependence; $L \ge 2h$ is required).

| Spot Benchmark | Horizon | $\beta^*_{\text{OLS}}$ [95% Block Boot CI] | $\beta^*_{\text{ECM}}$ ($\delta$ speed) | OOS HE: OLS / ECM / Roll-252 / EWMA | Hist 95% VaR Red. (OLS / EWMA) | Hist 95% ES Red. (OLS / EWMA) |
|---|---:|---:|---:|---:|---:|---:|
| **WTI Cushing Spot** | `h = 1d` | `0.955` [`0.929, 0.980`] | `0.964` (`-0.408`) | `88.2%` / `88.4%` / **`88.9%`** / `88.8%` | `86.9%` / `88.4%` | `76.5%` / `76.6%` |
|  | `h = 5d` | `1.008` [`0.988, 1.033`] | `1.000` (`-0.927`) | `92.4%` / `92.5%` / **`92.5%`** / `92.3%` | `91.0%` / `88.2%` | `80.9%` / `77.8%` |
|  | `h = 21d` | `1.018` [`1.002, 1.037`]† | `1.013` (`-0.806`) | **`98.9%`** / `98.9%` / `98.8%` / `98.8%` | `94.9%` / `93.1%` | `91.0%` / `88.8%` |
| **Europe Brent Spot** | `h = 1d` | `0.667` [`0.626, 0.702`] | `0.674` (`-0.054`) | `54.9%` / `55.2%` / **`56.2%`** / `54.8%` | `38.3%` / `39.3%` | `34.4%` / `34.9%` |
|  | `h = 5d` | `0.882` [`0.842, 0.918`] | `0.896` (`-0.118`) | `77.7%` / **`77.9%`** / `77.6%` / `76.9%` | `55.3%` / `55.3%` | `55.2%` / `53.8%` |
|  | `h = 21d` | `0.995` [`0.941, 1.040`]† | `1.010` (`-0.239`) | `90.3%` / **`90.3%`** / `88.2%` / `88.8%` | `63.1%` / `61.1%` | `70.0%` / `66.6%` |
| **NY Harbor No. 2 Heating Oil** | `h = 1d` | `0.678` [`0.611, 0.744`] | `0.681` (`-0.023`) | `41.8%` / `41.7%` / `44.4%` / **`45.9%`** | `35.7%` / `34.0%` | `19.9%` / `24.0%` |
|  | `h = 5d` | `0.722` [`0.659, 0.789`] | `0.731` (`-0.093`) | `54.1%` / `54.0%` / **`56.4%`** / `54.8%` | `43.5%` / `43.0%` | `28.6%` / `31.6%` |
|  | `h = 21d` | `0.759` [`0.675, 0.861`]† | `0.776` (`-0.274`) | `60.7%` / `60.2%` / **`61.9%`** / `50.6%` | `48.0%` / `36.6%` | `32.2%` / `31.2%` |
| **U.S. Gulf Coast Jet Fuel** | `h = 1d` | `0.703` [`0.644, 0.764`] | `0.706` (`-0.029`) | `44.1%` / `44.1%` / `44.9%` / **`45.5%`** | `33.9%` / `32.1%` | `19.3%` / `22.3%` |
|  | `h = 5d` | `0.760` [`0.688, 0.835`] | `0.763` (`-0.122`) | **`51.0%`** / `51.0%` / `50.9%` / `48.8%` | `37.7%` / `37.0%` | `23.8%` / `22.9%` |
|  | `h = 21d` | `0.866` [`0.819, 0.914`]† | `0.861` (`-0.295`) | `70.8%` / **`70.9%`** / `68.7%` / `61.8%` | `45.0%` / `31.5%` | `44.3%` / `35.7%` |
| **U.S. Gulf Coast Gasoline** | `h = 1d` | `0.726` [`0.674, 0.777`] | `0.732` (`-0.027`) | **`36.7%`** / `36.6%` / `36.6%` / `35.5%` | `29.3%` / `27.5%` | `22.7%` / `22.5%` |
|  | `h = 5d` | `0.777` [`0.711, 0.847`] | `0.802` (`-0.126`) | `45.4%` / **`45.4%`** / `44.0%` / `39.6%` | `27.1%` / `23.9%` | `26.2%` / `24.5%` |
|  | `h = 21d` | `0.926` [`0.829, 1.012`]† | `0.980` (`-0.369`) | `68.1%` / **`68.3%`** / `61.6%` / `52.8%` | `41.7%` / `29.9%` | `43.6%` / `27.4%` |

**Honest Economic Takeaways (Zero Look-Ahead):**
1. **Static OLS Beats RiskMetrics EWMA at `h = 21d` Across All Five Benchmarks:** Once the multi-horizon look-ahead lag ($h - 1 = 20$ days) is strictly enforced, RiskMetrics EWMA ($\lambda = 0.94$) **underperforms** static OLS at the monthly (`h = 21d`) horizon on every asset: WTI (`98.8%` vs. `98.9%`), Brent (`88.8%` vs. `90.3%`), NY Harbor No. 2 Heating Oil (`50.6%` vs. `60.7%`), USGC Jet Fuel (`61.8%` vs. `70.8%`), and USGC Gasoline (`52.8%` vs. `68.1%`). Fast-decaying daily EWMA weights ($\lambda = 0.94$) overreact to 21-day lagged shocks and chase stale monthly regimes.
2. **Where Dynamic RiskMetrics EWMA Actually Wins (`h = 1d`):** At the daily (`h = 1d`) horizon — where returns are observed immediately with zero multi-day lag — RiskMetrics EWMA beats static OLS on WTI (`88.8%` vs. `88.2%`) and NY Harbor No. 2 Heating Oil (`45.9%` vs. `41.8%`), while static OLS/ECM still slightly edge EWMA on Europe Brent (`54.9%` vs. `54.8%`) and USGC Gasoline (`36.7%` vs. `35.5%`).
3. **Horizon Effect on Non-Synchronous Settlement Noise:** Comparing apples-to-apples **static OLS** across horizons, Europe Brent OOS hedge effectiveness rises from `54.9%` daily (`h = 1d`, $\beta = 0.667$) to **`90.3%`** monthly (`h = 21d`, $\beta = 0.995$) as London/New York closing-time asynchronicity averages out.
4. **Basis Mean-Reversion Speed ($\delta$):** On gap-filtered daily returns (`h = 1d`), WTI Spot vs. NYMEX `F1` exhibits rapid physical-arbitrage error correction (`delta = -0.408`), versus much slower basis reversion (`-0.023` to `-0.054`) for Brent and refined-product crack spreads.
5. **Live 2024–2026 Spot Continuation (`DCOILWTICO` Proxy Benchmark, Zero Look-Ahead):**

| Spot Benchmark | Continuation Span | `h = 1d` OOS HE (OLS / EWMA) | `h = 21d` OOS HE (OLS / EWMA) | `h = 21d` Hist 95% VaR Red. (OLS / EWMA) |
|---|---|---:|---:|---:|
| **Europe Brent Spot** | `2024-04-08` – `2026-12-22` (`N=667`) | `52.9%` / `52.2%` | `80.1%` / `78.9%` | `54.0%` / `41.5%` |
| **NY Harbor No. 2 Heating Oil** | `2024-04-08` – `2026-12-22` (`N=677`) | `38.9%` / `40.9%` | `74.3%` / `67.0%` | `43.2%` / `27.2%` |
| **U.S. Gulf Coast Jet Fuel** | `2024-04-08` – `2026-12-22` (`N=677`) | `33.9%` / `35.7%` | `76.7%` / `72.1%` | `41.3%` / `28.7%` |
| **U.S. Gulf Coast Gasoline** | `2024-04-08` – `2026-12-22` (`N=677`) | `25.2%` / `23.7%` | `50.6%` / `0.0%` | `3.0%` / `-29.8%` |

### 2.2 Converged Schwartz-Smith (2000) Two-Factor Kalman Filter MLE & Hessian Standard Errors

State-space decomposition $\ln S_t = \chi_t + \xi_t$ estimated via exact 2×2 Woodbury Kalman filter log-likelihood across NYMEX `F1..F4` (`2,048`-point profile-likelihood grid + `8`-start Nelder-Mead + up to `10` adaptive multi-restart polishing passes with explicit function-spread `< 1e-8` and simplex $L_\infty$ diameter `< 1e-5` convergence checks). Standard errors are computed from the inverted observed Fisher information matrix $I(\hat{\theta}) = -\nabla^2 \ell(\hat{\theta})$ (verified strictly positive-definite in all three regimes) with delta-method SEs for half-life $t_{1/2} = 252 \ln 2 / \hat{\kappa}$.

| Regime | Sample Span (`N`) | $\hat{\kappa}$ ± SE (yr⁻¹) | Half-Life $t_{1/2}$ ± SE | $\hat{\sigma}_\chi$ | $\hat{\sigma}_\xi$ | $\hat{\rho}_{\chi\xi}$ ± SE | $\hat{\sigma}_{\text{meas}}$ | Log-Lik $\ell(\hat{\theta})$ | Curve RMSE (log / $/bbl `F1..F4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Sample** | `2000-01-04 – 2024-04-05` (`5,856`) | `3.8395` ± `0.0409` | **`45.5` ± `0.5 d`** | `33.8%` | `33.4%` | `+0.166` ± `0.017` | `0.429%` | `76,290.62` | `0.331%` ($0.14 / $0.19 / $0.11 / $0.16) |
| **Pre-2020** | `2000-01-04 – 2019-12-31` (`4,787`) | `3.1024` ± `0.0420` | **`56.3` ± `0.8 d`** | `26.3%` | `30.9%` | `+0.051` ± `0.020` | `0.345%` | `66,224.94` | `0.267%` ($0.14 / $0.17 / $0.09 / $0.13) |
| **Post-2020** | `2020-05-01 – 2024-04-05` (`987`) | `0.3744` ± `0.0467` | **`466.6` ± `58.2 d`** | `93.8%` | `74.6%` | `-0.898` ± `0.028` | `0.163%` | `15,520.36` | `0.123%` ($0.08 / $0.09 / $0.05 / $0.06) |

- **Independent Dense 4×4 NumPy Kalman Parity:** At the converged full-sample MLE, `dist/oilhedge_arm64` matches an independent dense $4\times 4$ `np.linalg.slogdet` / `np.linalg.solve` Kalman filter to **`5.15e-15` relative error** (Pre-2020: `4.48e-14`; Post-2020: `7.93e-12`).
- **Post-2020 Structural Regime Shift (With Uncertainty):** Post-2020 crude oil futures (`2020-05-01` – `2024-04-05`, `N = 987`) converge to $\ell = 15,520.36$ (`min_eig(-H) = 12.2`), showing sharply slower short-term mean reversion ($t_{1/2} = 466.6 \pm 58.2$ trading days vs. `56.3 ± 0.8` pre-2020, ~`8.3×` ratio with a wide post-2020 95% delta-method CI of `[352d, 581d]`) and strongly negative short/long factor correlation ($\hat{\rho} = -0.898 \pm 0.028$).

---

## 3. Apple Silicon Benchmarks & Expanded Math ULP Audit

### 3.1 Fair, 100% Algorithmically Matched Compute Performance

All three binaries run the **exact same algorithms**: 4-chain 2-block `L = 21` NEON bootstrap (in SIMD builds), branchless `umulh` Barrett PRNG remainder, identical 8-term minimax `ln` in Mode 2 and inside the Kalman loop, batched 4-point initial Nelder-Mead simplex, 10-round adaptive multi-restart polishing, and symmetric 4 KB page pre-touch outside the timed region.

Workload: `5` spot assets × `3` horizons × `5,582` days (`flags = 1`, `B = 2,000`, `L = 21`) + Schwartz-Smith `2,048`-point grid + `8`-start + multi-restart MLE over `5,856` 4-maturity curve days (`42,234` output `f64` values). Measured on **Apple M5 Max** (`macOS 27.3.1`, `arm64`) across `7` warm trials via `CNTVCT_EL0 / CNTFRQ_EL0`.
- **Hardware Timer Scaling Disclosure:** `dist/oilhedge_arm64` targets macOS 14 (`LC_BUILD_VERSION`) for M1–M5 portability, where XNU exposes the `24 MHz` compatibility counter (`cntfrq_hz = 24,000,000`), whereas native Clang SDK builds receive the `1000 MHz` counter (`cntfrq_hz = 1,000,000,000`); both convert `elapsed_ticks / cntfrq_hz` identically to milliseconds, confirmed by wall-clock timings below.

| Implementation | Build / Architecture | Binary Size | Hardware Compute (Median) | Wall-Clock (Median) | Bootstrap (`B=2,000`)† | SS Grid (`2,048`)† | Multi-Restart MLE + CH† | Speedup vs Scalar C | Speedup vs Matched NEON-C |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dist/oilhedge_arm64`** | **Raw ARM64+NEON Mach-O (`896` NEON insns)** | **33,152 B** | **`213.59 ms`** | **`217.09 ms`** | `37.49 ms` | `32.52 ms` | `143.58 ms` | **`2.15×`** | `1.20×` (orig C) |
| `dist/oilhedge_c_simd` (orig published) | Original NEON-C (`clang -O3 -mcpu=native -DUSE_NEON`, serial Group A/B Kalman) | 50,816 B | `257.00 ms` | `261.07 ms` | `34.18 ms` | `39.79 ms` | `183.02 ms` | `1.79×` | `1.00×` |
| **`dist/oilhedge_c_simd` (fair-C re-audit)** | **Updated fair NEON-C (`clang -O3 -mcpu=native -Wall -Wextra -Werror -DUSE_NEON`, interleaved 4-`fdiv`)** | **50,816 B** | **`197.93 ms`** (vs `197.76 ms` ARM64) | `1.002×` wall ratio | — | — | — | — | **`1.001×` (`RECLASSIFIED_PARITY`)** |
| `dist/oilhedge_c` | Scalar C (`clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`) | 50,712 B | `459.63 ms` | `463.12 ms` | `134.80 ms` | `117.54 ms` | `207.30 ms` | `1.00×` | `0.56×` |
| Python / NumPy | Scaled sub-run extrapolation (200/30k boot + 4/4,848 dense 4×4 KF) | — | `~308,584.7 ms` (est.) | — | — | — | — | `~1,445×` (ARM64) | — |

*†Non-confounded component isolation: Bootstrap isolated via `B=2,000` vs `B=16` with identical SS grid & MLE; Grid isolated via `2,048`-pt grid vs a `16`-pt grid holding the exact same top-8 starting points (verified identical converged `ll_mle` within `1e-5`).*

- **Section-by-Section Cross-Binary Parity (`oilhedge_arm64` vs. original / fair `oilhedge_c_simd` / `oilhedge_c`, `42,234` doubles):**
  - Cross-hedging (`ch`, 540 doubles): max abs diff **`4.62e-14`** / **`4.62e-14`** / **`4.66e-14`**
  - Daily EWMA path (`ewma_path`, 27,910 doubles): max abs diff **`5.82e-14`** / **`5.82e-14`** / **`5.82e-14`**
  - Schwartz-Smith 2,048-point grid (`ss_gll`): max abs diff **`5.70e-09`** / **`1.51e-09`** / **`5.58e-09`** (`< 1e-13` rel)
  - Converged MLE log-likelihood (`ll_mle`): abs diff **`2.86e-08`** / **`2.94e-09`** / **`2.86e-08`**; overall max abs across all `42,234` doubles: **`9.11e-06`** for fair NEON-C (`2.3×` tighter than original `2.10e-05`; single `2.40e-01` max rel on a near-zero `~1e-5` component from 8D Nelder-Mead stopping sensitivity; `nan_mismatch = 0`)
- **Fair-C Re-Audit Root Cause (`1.20×` → `1.001×`, `RECLASSIFIED_PARITY`):**
  Component timings already showed `oilhedge_c_simd` beating `oilhedge_arm64` on block bootstrap (`34.18` vs `37.49 ms`). 100% of the published `1.20×` gap (`239.65` vs `197.76 ms` = `1.212×` in live M5 Max interleaved re-runs) came from **`FDIV_LATENCY_HIDING_AND_INTERLEAVING`** inside `ss_kalman_ll_4pt_neon`: the original C baseline ran Group A completely serially (innovations → `delA` → blocking `vdivq_f64(1/delA)` → blocking `ln_2d_neon_normal`), then Group B serially, whereas `scripts/build_asm.py` (`_ss4_t_loop`) interleaved Group A+B and issued all four `fdiv.2d` (`1/delA, 1/delB, tA, tB`) + `kf*LN2` folding *before* the 4-maturity innovation block. Updating `c_ref/oilhedge_ref.c` to match that exact schedule in pure strict IEEE-754 `<arm_neon.h>` C (zero `-ffast-math`, zero inline compute asm, `-O3 -mcpu=native -Wall -Wextra -Werror`) brings fair NEON-C to **`197.93 ms` vs. `197.76 ms` (`1.001×` dead parity)** on Apple M5 Max (and **`236.13 ms` vs. `228.54 ms` = `1.033×`** live on Apple M4).

### 3.2 Expanded Transcendental Math ULP Audit (`Mode 2` vs. 90-Digit `mpmath`, `N = 4,096`)

Audited across `4,096` points including IEEE-754 subnormals (`5e-324`), `DBL_MAX`, `[-745.13, +709.7827]`, known worst-case stress points (`1.01556588845655`, `-466.86837214007784`), and `2,576` dense near-`1.0` samples (`[0.5, 2.0]` and `[0.98, 1.02]`) where `ln` rounding error peaks. Identical 8-term minimax `ln` is used in Mode 2 and inside the Kalman filter across all 3 binaries.

| Routine | Tested Domain | ARM64 Max ULP | NEON-C Max ULP | Scalar-C Max ULP | ARM64 Mean ULP (All / Near-1.0) | Edge Probes |
|---|---|---:|---:|---:|---:|---|
| `_ln_2d` | `[5e-324, 1.79769e308]` | **`1.958`** | `1.958` | `1.958` | `0.264` / `0.415` | `ln(5e-324)` = `0.389` ULP; `ln(DBL_MAX)` = `0.208` ULP |
| `_exp_2d` | `[-745.13, +709.7827]` | **`2.113`** | `2.113` | `2.113` | `0.463` (normal max `2.113`) | `exp(-745.13)` = `0.498` ULP; `exp(709.7827)` = `0.369` ULP |

---

## 4. Security, Hardening & Exact Exit-Code Contract

`dist/oilhedge_arm64`, `dist/oilhedge_c`, and `dist/oilhedge_c_simd` enforce identical fail-closed hardening and identical canonical validation ordering (`20 → 21 → 22 → 23 → 30`), so mixed-invalid inputs return identical exit codes across all 3 binaries:

| Exit Code | Condition | Hardening Mechanism |
|---:|---|---|
| `0` | Success | Valid output written after full post-compute finiteness sweep |
| `10` | Bad `argc != 3` | CLI expects exactly `<in.bin> <out.bin>` |
| `11` | Input `open()` failed | Opened `O_RDONLY \| O_NONBLOCK` (never blocks on FIFOs) |
| `12` | Input `fstat64` / size invalid | Rejects non-regular files (directories/FIFOs), `< 64 B`, or `> 64 MB` |
| `13` | Output `open()` / `fstat64` failed | Output opened `O_WRONLY \| O_CREAT \| O_NONBLOCK` (**no `O_TRUNC`**) |
| `14` | Input/output aliasing | `(st_dev, st_ino)` match detected **before** `ftruncate`; input stays 100% intact |
| `15` | `mmap` / `read()` failed or concurrent resize | Full `read()` loop into private `MAP_PRIVATE \| MAP_ANON` buffer + EOF check |
| `16` | `ftruncate` / `write()` failed | Complete write loop checking short writes & syscall carry flag |
| `17` | `close(out_fd)` failed | Explicit `SYS_CLOSE` return-code check |
| `20` | Malformed header | Checks magic `OILH`, version `1`, mode `1` (`flags in {0,1}`) or mode `2` (`flags == 0`) |
| `21` | Dimension / byte-size mismatch | Bounds-checks every dimension and exact payload byte length before finiteness/domain |
| `22` | Non-finite input (`NaN` / `±Inf`) | Sweeps IEEE-754 `0x7FF` exponent mask on header offset 48 (both Mode 1 & Mode 2) and every payload `f64` |
| `23` | Domain violation | Rejects `price <= 0` (incl. April 20, 2020), invalid `lambda`, `rho`, `kappa`, `sigma`, `rng_seed == 0`, non-zero Mode 2 offset 48, non-monotonic `seg_ids`, or out-of-range Mode 2 probe inputs |
| `30` | Non-finite output (`NaN` / `±Inf`) | Post-compute `0x7FF` sweep on **every** output scalar & array before write |

---

## 5. Reproduction & Verification

```bash
# 1. Verify pinned primary EIA/FRED raw data (read-only, fail-closed)
python3 scripts/fetch_data.py --verify

# 2. Rebuild raw ARM64+NEON Mach-O binary (byte-for-byte deterministic inline SHA-256 signature) & C baselines
python3 scripts/build_asm.py
clang -O3 -mcpu=native -Wall -Wextra -Werror -fno-tree-vectorize -fno-slp-vectorize c_ref/oilhedge_ref.c -lm -o dist/oilhedge_c
clang -O3 -mcpu=native -Wall -Wextra -Werror -DUSE_NEON c_ref/oilhedge_ref.c -lm -o dist/oilhedge_c_simd

# 3. Regenerate receipts, charts, and README (optional; committed in results/, assets/, README.md)
python3 scripts/run_empirical.py
python3 scripts/run_benchmarks.py
python3 scripts/make_charts.py
python3 scripts/generate_readme.py

# 4. Run full portable verification gate (zero .github, tracked-file privacy scan, deterministic rebuild check,
#    operand-aware disassembly audit, receipts, and full pytest suite)
./scripts/verify.sh
```

---

## 6. Scope, Limitations & Where We Lose

Candid engineering & econometric boundaries:
1. **Where Dynamic RiskMetrics EWMA Loses to Static OLS:**
   - **Every `h = 21d` Monthly Benchmark:** Under strict zero look-ahead ($h - 1 = 20$ observation lag), RiskMetrics EWMA ($\lambda = 0.94$) **loses to static OLS on all 5 assets** (e.g., NY Harbor No. 2 Heating Oil `50.6%` vs. `60.7%`, USGC Jet `61.8%` vs. `70.8%`, USGC Gasoline `52.8%` vs. `68.1%`, Europe Brent `88.8%` vs. `90.3%`).
   - **Daily (`h = 1d`) Brent & Gasoline:** Even at `h = 1d`, static OLS slightly outperforms RiskMetrics EWMA on Europe Brent (`54.9%` vs. `54.8%`) and USGC Gasoline (`36.7%` vs. `35.5%`).
   - **2024–2026 Gasoline Continuation:** At `h = 21d` in `2024-04` – `2026-12`, lagged RiskMetrics EWMA delivers `0.0%` OOS variance reduction and `-29.8%` VaR95 reduction vs. static OLS (`50.6%` HE, `3.0%` VaR95).
   - **No True DCC Recursion:** The dynamic hedge estimator is a RiskMetrics EWMA covariance ratio ($\lambda = 0.94$), not Engle's two-stage DCC-GARCH.
2. **Where Raw ARM64 Assembly Loses to C Compilers & Higher-Level Libraries:**
   - **Portability:** `dist/oilhedge_arm64` targets macOS Apple Silicon (`arm64` Darwin syscalls + Mach-O `LC_MAIN`) exclusively. Linux `aarch64` or `x86_64` requires `c_ref/oilhedge_ref.c`.
   - **Small-Batch Startup & Maintenance Cost:** On tiny inputs (`< 1 ms` compute), process launch (`~3 ms`) dominates, and maintaining raw machine-code encoders is far more expensive than `<arm_neon.h>` C intrinsics when algorithms evolve.
   - **Single-Core Scope:** All three binaries run single-threaded to isolate instruction-level efficiency; multi-core pthreads/GCD or GPU dispatch would beat single-core `214 ms` on larger parameter grids.
3. **Econometric Model Limitations:**
   - **Isotropic Diagonal Measurement Noise ($H = \sigma_{\text{meas}}^2 I_4$):** The exact 2×2 Woodbury reduction assumes common diagonal measurement variance across `F1..F4`; heteroscedastic per-maturity measurement errors require a weighted Gram matrix $Z' H^{-1} Z$.
   - **Fixed Nominal Maturities & Unadjusted Rolling Contracts:** EIA `RCLC1..4` are unadjusted rolling nearby series modeled with fixed $T_m = m/12$ yr rather than exact days-to-expiry per contract roll date.
   - **Log-Price Domain & April 20, 2020:** Log-return and log-affine state-space models are undefined at $P_t \le 0$; dollar-change or Bachelier/shifted-log specifications are required to keep negative-price days inside a continuous likelihood.
   - **Bootstrap Block Length at `h = 21d`:** Because `h = 21d` returns overlap by 20 trading days, `L = 21` equals the overlap window and produces overly narrow CIs; we therefore report `L = 42` (`>= 2h`) CIs in Table 2.1 for `h = 21d`.
   - **Post-2020 Parameter Uncertainty:** While Post-2020 Nelder-Mead converges cleanly to $\ell = 15,520.36$ (`min_eig(-H) > 0`), the 4-year sample (`N = 987`) leaves substantial uncertainty around slow mean-reversion speed ($t_{1/2} = 466.6 \pm 58.2$ days).

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (`oilhedge-silicon` — `RECLASSIFIED_PARITY`):** **No for raw compute speed (`1.001×` dead parity against fair `-O3 -mcpu=native` NEON-C on Apple M5 Max); yes only if you explicitly want a `33.2 KiB` zero-libc/libm standalone Mach-O.** The original published `1.20×` (`213.59 ms` vs. `257.00 ms`; live pre-fix `239.65 ms` = `1.212×`) stemmed entirely from **`FDIV_LATENCY_HIDING_AND_INTERLEAVING`** in the original `ss_kalman_ll_4pt_neon` baseline (serial Group A then Group B with blocking `vdivq_f64` calls), not an LLVM codegen ceiling. Once `c_ref/oilhedge_ref.c` interleaves Group A+B and issues all four `vdivq_f64` + `kf*LN2` folding ahead of the 4-maturity innovation block (strict IEEE-754, zero `-ffast-math`, zero inline compute asm), fair NEON-C achieves **`197.93 ms` vs. `197.76 ms` ARM64 (`1.001×`)** on Apple M5 Max (verified parity across `42,234` doubles: `max_abs = 9.11e-06` — `2.3×` tighter than original `2.10e-05` — and `max_rel = 2.40e-01` on a single near-zero `~1e-5` 8D Nelder-Mead stopping component; `int_fields_exact = true`, `nan_mismatch = 0`) and **`236.13 ms` vs. `228.54 ms` (`1.033×`)** live on Apple M4. For production, cross-platform (`x86_64`/Linux), multi-threaded, or team-maintained deployments, zero-dependency C (`<arm_neon.h>`) or Rust (`std::arch::aarch64`) delivers identical throughput with full portability and maintainability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Original Published Run** (`M5 Max`, 7 trials, serial Group A/B C baseline) | `213.59 ms` (`1.00×`) | `257.00 ms` (`1.20×` orig C) | `459.63 ms` (`2.15×`) | `~308,585 ms` est. (`~1,445×` vs Python NumPy) |
| **Fair-C Re-Audit (`RECLASSIFIED_PARITY`)** (`M5 Max`, 5 interleaved reps, updated `c_ref/oilhedge_ref.c`, interleaved 4-`fdiv` NEON-C) | **`197.76 ms`** (`1.000×`) | **`197.93 ms` (`1.001×`)** *(pre-fix live `239.65 ms` = `1.212×`; parity `max_abs=9.11e-06`, `max_rel=2.40e-01`; M4 live `228.54` vs `236.13 ms` = `1.033×`)* | *(unchanged)* | *(unchanged)* |
| **Binary Footprint & Imports** | **`33,152 B`**, `896` NEON/Q ops, **`0` libc/libm imports** | `50,816 B` (`clang`/LLVM; same backend as `rustc`) | `50,712 B` (`libSystem`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* after live Track 5 fair-C re-auditing of all 9 previously published `>= 1.20×` clear wins (strict IEEE-754 `-O3 -mcpu=native`, zero `-ffast-math`, zero inline compute asm), **`0 / 9` clear wins survive above `1.05×`**, moving the suite median from `1.005×` → **`0.990×`**, geometric mean from `1.025×` → **`0.957×`**, IQR from `[0.925×, 1.113×]` → **`[0.910×, 1.030×]`**, `>= 1.20×` clear wins from **`9` → `0`**, `1.10×–1.19×` modest wins `10`, `0.95×–1.09×` ties `23` → **`28`**, and `< 0.95×` LLVM wins `20` → **`24`**. Across the program, **95%+ of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which LLVM (C or Rust) captures with full portability and parity.

---

## License & Author

MIT License — Copyright (c) 2026 **Md Deluair Hossen** (`deluair@users.noreply.github.com`).
