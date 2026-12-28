# cecl-macro-stress-engine

Quantitative **US GAAP CECL (ASC 326)** and **IFRS 9** Macroeconomic Stress Testing, Provisioning, ACL Roll-Forward, P&L / CET1 Capital Sensitivity, and **Model Risk Management (MRM) Validation** engine in Python.

**Tech Stack:** Python 3.12+ | `numpy` | `pandas` | `scipy` | `statsmodels` | `scikit-learn` | `duckdb` | `pyarrow` | `streamlit` | `plotly` | `pytest` (28 tests) | `ruff`

> **Interactive Overview:** [https://totopalacios.github.io/cecl-macro-stress-engine/](https://totopalacios.github.io/cecl-macro-stress-engine/)
>
> Inspect the calibrated 5,000-loan (\$255.02M) benchmark in 60 seconds directly in your browser: switch across **Weighted (50/35/15)**, **Base**, **Adverse**, and **Severe** macro scenarios to review the **CECL vs. IFRS 9 reserve gap**, **IFRS 9 SICR cliff**, **12-quarter ACL roll-forward and CET1 capital trajectory** vs. the 7.0% Basel III minimum + CCB floor, **9/9 PASS econometric MRM scorecard**, **OAT Tornado sensitivity drivers**, and **28-test pytest coverage**. All figures are precomputed directly from the Python engine (`scripts/export_showcase_data.py`).

---

## Executive Highlights

- **Dual-Standard Provisioning Engine (CECL vs. IFRS 9):** Computes loan-level EIR-discounted Expected Credit Losses across **Base**, **Adverse**, **Severe**, custom macro shock overlays, and probability-weighted scenarios (50% / 35% / 15% default), explicitly quantifying the **IFRS 9 Stage 1 -> Stage 2 SICR cliff effect** and Day-1 CECL reserve premium.
- **Econometric Satellite Suite (`statsmodels`):** Fits 9 segment-level logit-OLS regressions linking unemployment, unemployment YoY velocity, Fed Funds policy rate, and CPI inflation to Point-in-Time (PIT) PD, downturn collateral LGD, and Stage 2-to-1 cure rates.
- **Credit Risk Term Structures & Markov Staging:** Vectorized quarterly marginal/cumulative PIT PDs with vintage seasoning, rating cyclical betas (`R1`-`R7`), and ASC 326 straight-line R&S reversion; downturn collateral LGD haircuts; EAD schedules with level-payment amortization, rate-sensitive CPR prepayments, and stage/macro-sensitive revolving CCFs; plus stochastic 3x3 IFRS 9 transition matrices.
- **Reconciled ACL Roll-Forward & Bank P&L / Capital Impact:** Projects quarterly `Beginning ACL + Provision Expense - Gross Charge-Offs + Recoveries = Ending ACL`, floating/fixed asset yield repricing, deposit-beta funding costs, Stage 3 non-accrual interest suspension drag, NIM compression, PPNR, Pre-Tax Income, ROA, and CET1 capital ratio trajectories against the 7.0% Basel III minimum + CCB benchmark.
- **Model Validation & Tornado Sensitivity Suite (`validation.py`):** Inspired by foundational MRM principles (originally articulated in **SR 11-7**, which was formally superseded by interagency **SR 26-2** on April 17, 2026). Performs chronological Out-of-Time (OOT) holdout backtesting (44Q train / 16Q holdout), full-sample econometric residual & collinearity diagnostics (Durbin-Watson, VIF, Jarque-Bera, Breusch-Pagan) with configurable RAG status thresholds (`PASS` / `WATCH` / `FAIL`), and One-at-a-Time (OAT) Tornado sensitivity analysis across 6 standardized macro, credit, behavioral, and funding shocks.
- **Executive Dark Mode Simulator:** Cached 4-tab Streamlit + Plotly web application styled in a unified Liquid Glass dark palette (`#08080A` obsidian canvas, translucent glass surfaces, `#DC2626` crimson and `#F4F4F5` metallic silver accents) with live macro shock sliders, Title Case formatted financial tables, and one-click CSV/Parquet report exports.

---

## Calibrated Benchmark Snapshot (5,000 Loans, \$255.02M Drawn Balance, Seed 42)

Reproducible via `PortfolioConfig(n_loans=5000, seed=42)`, `PnLConfig(rollforward_quarters=12)` (11.50% starting CET1), `ScenarioWeights(0.50, 0.35, 0.15)`, and `ModelValidationSuite()` (default historical panel `seed=123`).

### CECL vs. IFRS 9 Provisioning & 12-Quarter P&L / Capital Impact

| Scenario | CECL ECL (Cov.) | IFRS 9 ECL (Cov.) | CECL - IFRS 9 Gap | IFRS 9 SICR Cliff | 12Q Avg. NIM | 12Q Pre-Tax (CECL / IFRS 9) | Trough CET1 (CECL / IFRS 9) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TTC Baseline** | \$7.47M (2.93%) | \$5.02M (1.97%) | +\$2.45M (+96.2 bps) | \$0.00 | - | - | - |
| **Base** | \$8.08M (3.17%) | \$6.00M (2.35%) | +\$2.08M (+81.7 bps) | +\$0.52M | 6.93% | +\$22.24M / +\$19.99M | 12.20% / 11.95% |
| **Adverse** | \$16.90M (6.63%) | \$16.58M (6.50%) | +\$0.32M (+12.7 bps) | +\$4.56M | 6.72% | +\$11.20M / +\$8.77M | 9.04% / 8.28% |
| **Severe** | \$25.26M (9.90%) | \$24.94M (9.78%) | +\$0.32M (+12.4 bps) | +\$6.92M | 6.51% | +\$0.49M / -\$1.95M | 6.07% / 5.32% |
| **Weighted (50/35/15)** | **\$13.75M (5.39%)** | **\$12.54M (4.92%)** | **+\$1.20M (+47.1 bps)** | **+\$2.89M** | **6.80%** | **+\$15.11M / +\$12.77M** | **10.16% / 9.66%** |

### Model Validation Scorecard & Top Tornado Drivers
- **Satellite Diagnostic Scorecard:** **9/9 PASS** across all 3 segments (`Consumer Unsecured`, `Auto`, `SME Commercial`) x 3 targets (`PD`, `LGD`, `Cure`) under configured `ValidationConfig` thresholds:
  - *Chronological 16Q OOT Holdout (fitted strictly on 44Q train):* OOT MAPE `0.92%`-`9.52%`, OOT/IS RMSE ratio `0.71x`-`1.29x`, OOT Directional Accuracy `60.0%`-`80.0%`.
  - *Full-Sample 60Q Deployed OLS Diagnostics:* Durbin-Watson `1.61`-`2.38`, Jarque-Bera `p >= 0.095`, Breusch-Pagan `p >= 0.211`, Macro VIFs `1.17` (Unemployment), `4.78` (Fed Funds), `4.44` (CPI) - all `< 5.0`.
- **Top Weighted CECL ECL Sensitivity Drivers (OAT Tornado):** Peak Unemployment (+/-150 bps: **\$9.20M / 360.8 bps** swing), Downturn LGD Haircut (+/-10 pp: **\$5.17M / 202.7 bps**), Fed Funds Rate (+/-150 bps: **\$4.57M / 179.3 bps**).
- **Top Severe Trough CET1 Sensitivity Drivers (OAT Tornado):** Peak Unemployment (+/-150 bps: **584.5 bps** swing), Fed Funds Rate (+/-150 bps: **287.3 bps**), Downturn LGD Haircut (+/-10 pp: **178.6 bps**).

---

## Accounting Methodology (ASC 326 vs. IFRS 9)

| Dimension | US GAAP CECL (ASC 326) | IFRS 9 |
| :--- | :--- | :--- |
| **Loss Horizon (Performing / Stage 1)** | Lifetime Expected Credit Loss from Day 1 | 12-Month Expected Credit Loss |
| **Loss Horizon (Deteriorated / Stage 2)** | Lifetime Expected Credit Loss | Lifetime Expected Credit Loss (triggered by SICR) |
| **Loss Horizon (Impaired / Stage 3)** | Lifetime Expected Credit Loss (`PD = 100%`) | Lifetime Expected Credit Loss (`PD = 100%`, non-accrual) |
| **SICR Cliff Effect** | None (front-loaded lifetime reserves) | Material jump (`Lifetime - 12m ECL`) on Stage 1 -> Stage 2 migration |
| **Beyond R&S Forecast Horizon** | Straight-line reversion (4Q default) to neutral TTC parameters | Straight-line reversion to long-run macro equilibrium |
| **Discounting** | Quarterly expected losses discounted at loan Effective Interest Rate (APR) | Quarterly expected losses discounted at loan Effective Interest Rate (APR) |

---

## Regulatory Context, Validation Design & Scope Boundaries

- **Supervisory Framework Evolution (SR 11-7 -> SR 26-2):** On **April 17, 2026**, the Federal Reserve, OCC (Bulletin 2026-13), and FDIC (FIL-15-2026) jointly issued **SR 26-2 (*Revised Guidance on Model Risk Management*)**, formally superseding and replacing **SR 11-7** (2011) and SR 21-8. SR 26-2 retains core technical expectations around conceptual soundness, outcomes analysis, backtesting, and sensitivity testing while shifting from rigid annual review cycles toward risk-based, materiality-proportionate governance (most relevant to banking organizations above \$30B in total assets).
- **No Claim of Regulatory Compliance:** This repository is a quantitative modeling and educational/portfolio engineering project. It implements technical validation diagnostics inspired by foundational MRM principles, **not** formal compliance with SR 26-2, US GAAP ASC 326, IFRS 9, or Basel III/CCAR. Institutional SR 26-2 governance requires organizational controls outside code (model inventory, materiality tiering, independent second-line effective challenge, and formal change management).
- **OOT Backtesting & Synthetic Data Caveats:**
  - `run_oot_backtest_and_diagnostics` runs a **single chronological 44Q train / 16Q OOT holdout split** (not iterative expanding-window refitting). OOT RMSE, MAE, MAPE, and Directional Accuracy are strictly out-of-time; residual diagnostics (`Durbin-Watson`, `VIF`, `Jarque-Bera`, `Breusch-Pagan`) are evaluated on the full 60Q deployed OLS model.
  - Because the default 60Q panel is generated from a stationary synthetic logit-linear DGP (`generate_historical_macro_panel`), the **9/9 PASS** scorecard verifies parameter estimation stability and absence of overfitting under a known functional form rather than empirical resilience to real-world structural breaks.
  - **Configured RAG Gates (`ValidationConfig`):** A model receives `PASS` only if all 6 gated checks pass simultaneously (`DW in [1.35, 2.65]`, `Max VIF <= 5.0`, `JB p >= 0.05`, `BP p >= 0.05`, `OOT MAPE <= 20%`, `OOT/IS RMSE <= 2.2x`); any single `WATCH` breach prevents a `PASS`. In a production bank portfolio, these gates would be further tailored by target (e.g., absolute LGD RMSE thresholds rather than uniform relative MAPE, tighter OOT/IS stability ratios, loan-level Gini/AUROC and calibration tests, ADF stationarity checks, and challenger model benchmarks).

---

## Interactive Dashboard (4 Executive Tabs)

Styled with the **Liquid Glass Dark Mode** visual system (`.streamlit/config.toml` + shared `theme.py` CSS + `theme=None` Plotly layouts), cached via `@st.cache_data` and `@st.cache_resource` for sub-second reruns:

1. **CECL vs. IFRS 9 Overview:** Executive KPI strip with live CET1 buffer & SICR status badges, scenario reserve comparison bars, TTC-to-CECL attribution waterfall, and formatted segment attribution table (`Consumer Unsecured`, `Auto`, `SME Commercial`).
2. **Macro Paths & Stage Migration:** Synchronized multi-quarter trajectories for Unemployment, Fed Funds, and CPI Inflation reflecting custom shock overlays, stacked IFRS 9 stage mix across scenarios, and interactive Markov Stage 1/2/3 migration area forecasts.
3. **ACL Roll-Forward & P&L / CET1:** Filterable quarterly ACL roll-forward schedule (`Beginning ACL + Provision - Gross Charge-Offs + Recoveries = Ending ACL`), PPNR vs. Credit Provisions bars, CET1 capital trajectory with 7.0% Basel III minimum + CCB benchmark, and cumulative executive P&L summary.
4. **Model Validation & Export:** Automated MRM diagnostic status badges, macro VIF diagnostics, full 9-model Validation Scorecard, interactive 60-quarter Actual vs. Predicted chronological OOT holdout backtest chart (with shaded 16Q holdout window), dual OAT Tornado sensitivity charts (Weighted CECL ECL & Severe Trough CET1), and one-click CSV/Parquet exports.

---

## Repository Structure

```text
.github/workflows/
  pages.yml            # GitHub Actions workflow deploying docs/ to GitHub Pages
.streamlit/
  config.toml          # Dark mode theme, Windows poll watcher, telemetry off
docs/                  # Static GitHub Pages showcase (zero-backend, precomputed JSON)
  index.html
  styles.css
  app.js
  data/showcase_snapshot.json
scripts/
  export_showcase_data.py  # Reproducible snapshot exporter from the Python engine
src/cecl_macro_stress_engine/
  __init__.py          # Public package exports
  data_generator.py    # Synthetic loan tape generator + DuckDB/Parquet PortfolioStore
  macro_scenarios.py   # Base/Adverse/Severe macro generator + statsmodels satellite suite
  credit_models.py     # PIT PD, downturn LGD, EAD (amort/CPR/CCF), SICR & Markov matrices
  acl_engine.py        # Discounted CECL vs. IFRS 9 calculator + segment/stage attribution
  pnl_rollforward.py   # Multi-quarter ACL roll-forward + NII, PPNR, ROA, CET1 sensitivity
  validation.py        # Chronological OOT backtesting, residual diagnostics, and OAT Tornado suite
  dashboard/
    app.py             # Interactive 4-tab Liquid Glass dark mode Streamlit + Plotly simulator
    theme.py           # Shared Liquid Glass palette, SVG wave background, and Plotly layout
    launcher.py        # Packaged CLI launcher for cecl-dashboard
tests/                 # 28 automated unit & Streamlit AppTest checks
  test_smoke.py
  test_data_generator.py
  test_macro_scenarios.py
  test_credit_models.py
  test_acl_engine.py
  test_pnl_rollforward.py
  test_validation.py
```

---

## Quickstart

### 1. Install Environment

```powershell
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev,dashboard]"
```

### 2. Run Full Test Suite (28 Tests) & Linter

```powershell
# Windows PowerShell:
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check .

# macOS / Linux (inside active venv):
# pytest -v && ruff check .
```

### 3. Run the Python Engine Programmatically

```python
from cecl_macro_stress_engine import (
    ModelValidationSuite,
    PnLConfig,
    PnLRollForwardEngine,
    PortfolioConfig,
    ScenarioWeights,
    generate_loan_portfolio,
)

loans = generate_loan_portfolio(PortfolioConfig(n_loans=5000, seed=42))
engine = PnLRollForwardEngine(
    pnl_config=PnLConfig(rollforward_quarters=12),
    weights=ScenarioWeights(base=0.50, adverse=0.35, severe=0.15),
)
result = engine.run(loans, horizon_quarters=20)
print(result.acl_engine_result.scenario_summary)
print(result.executive_summary)

validation = ModelValidationSuite().run(loans)
print(validation.scorecard[["segment", "target", "oot_mape_pct", "durbin_watson", "max_vif", "rag_status"]])
print(validation.cecl_tornado[["driver", "low_delta", "high_delta", "swing", "swing_bps"]])
```

### 4. Launch the Interactive CFO / Risk Manager Dashboard

```powershell
# Easy launch (Windows / macOS / Linux - auto-detects .venv):
python launch.py

# Windows one-click launcher (double-click or run in terminal):
.\launch_dashboard.bat

# Installed CLI command (after pip install -e ".[dev,dashboard]"):
cecl-dashboard

# Direct Streamlit command (headless mode, no auto browser popup):
python -m streamlit run src/cecl_macro_stress_engine/dashboard/app.py --server.headless true
```

Note: The very first launch after a fresh install on Windows may take 5-15 seconds while Python compiles Plotly bytecode caches (`.pyc`); subsequent launches and cached slider reruns complete in under a second.
