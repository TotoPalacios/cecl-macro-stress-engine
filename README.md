# cecl-macro-stress-engine

Institutional-grade **US GAAP CECL (ASC 326)** and **IFRS 9** Macroeconomic Stress Testing, Provisioning, ACL Roll-Forward, P&L / CET1 Capital Sensitivity, and **Federal Reserve SR 11-7 Model Validation** engine in Python.

**Tech Stack:** Python 3.12+ | `numpy` | `pandas` | `scipy` | `statsmodels` | `scikit-learn` | `duckdb` | `pyarrow` | `streamlit` | `plotly` | `pytest` (28 tests) | `ruff`

---

## Executive Highlights

- **Dual-Standard Provisioning Engine (CECL vs. IFRS 9):** Computes loan-level EIR-discounted Expected Credit Losses across **Base**, **Adverse**, **Severe**, custom macro shock overlays, and probability-weighted scenarios (50% / 35% / 15% default), explicitly quantifying the **IFRS 9 Stage 1 -> Stage 2 SICR cliff effect** and Day-1 CECL reserve premium.
- **Econometric Satellite Suite (`statsmodels`):** Fits 9 segment-level logit-OLS regressions linking unemployment, unemployment YoY velocity, Fed Funds policy rate, and CPI inflation to Point-in-Time (PIT) PD, downturn collateral LGD, and Stage 2-to-1 cure rates.
- **Credit Risk Term Structures & Markov Staging:** Vectorized quarterly marginal/cumulative PIT PDs with vintage seasoning, rating cyclical betas (`R1`-`R7`), and ASC 326 straight-line R&S reversion; downturn collateral LGD haircuts; EAD schedules with level-payment amortization, rate-sensitive CPR prepayments, and stage/macro-sensitive revolving CCFs; plus stochastic 3x3 IFRS 9 transition matrices.
- **Reconciled ACL Roll-Forward & Bank P&L / Capital Impact:** Projects quarterly `Beginning ACL + Provision Expense - Gross Charge-Offs + Recoveries = Ending ACL`, floating/fixed asset yield repricing, deposit-beta funding costs, Stage 3 non-accrual interest suspension drag, NIM compression, PPNR, Pre-Tax Income, ROA, and CET1 capital ratio trajectories against the 7.0% Basel III minimum + CCB buffer.
- **Federal Reserve SR 11-7 Model Validation & Tornado Sensitivity:** Runs walk-forward Out-of-Time (OOT) backtesting (44Q train / 16Q holdout), residual & stability diagnostics (Durbin-Watson, macro VIF, Jarque-Bera, Breusch-Pagan) with automated RAG statuses (`PASS` / `WATCH` / `FAIL`), and One-at-a-Time (OAT) Tornado sensitivity analysis across 6 standardized macro, credit, behavioral, and funding shocks.
- **Executive CARP Dark Mode Simulator:** Cached 4-tab Streamlit + Plotly web application styled in a unified dark charcoal/rich-black palette (`#111111` canvas, `#262524` surfaces, `#E2211C` CARP Red / `#74ACDF` Sky Blue / `#6AA746` Green / `#F6B40E` Yellow accents) with live macro shock sliders, Title Case formatted financial tables, and one-click CSV/Parquet report exports.

---

## Calibrated Benchmark Snapshot (5,000 Loans, \$255.02M Drawn Balance, Seed 42)

### CECL vs. IFRS 9 Provisioning & 12-Quarter P&L / Capital Impact (Starting CET1: 11.50%)

| Scenario | CECL ECL (Cov.) | IFRS 9 ECL (Cov.) | CECL - IFRS 9 Gap | IFRS 9 SICR Cliff | 12Q Avg. NIM | 12Q Pre-Tax (CECL / IFRS 9) | Trough CET1 (CECL / IFRS 9) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TTC Baseline** | \$7.47M (2.93%) | \$5.02M (1.97%) | +\$2.45M (+96.2 bps) | \$0.00 | - | - | - |
| **Base** | \$8.08M (3.17%) | \$6.00M (2.35%) | +\$2.08M (+81.7 bps) | +\$0.52M | 6.93% | +\$22.24M / +\$19.99M | 12.20% / 11.95% |
| **Adverse** | \$16.90M (6.63%) | \$16.58M (6.50%) | +\$0.32M (+12.7 bps) | +\$4.56M | 6.72% | +\$11.20M / +\$8.77M | 9.04% / 8.28% |
| **Severe** | \$25.26M (9.90%) | \$24.94M (9.78%) | +\$0.32M (+12.4 bps) | +\$6.92M | 6.51% | +\$0.49M / -\$1.95M | 6.07% / 5.32% |
| **Weighted (50/35/15)** | **\$13.75M (5.39%)** | **\$12.54M (4.92%)** | **+\$1.20M (+47.1 bps)** | **+\$2.89M** | **6.80%** | **+\$15.11M / +\$12.77M** | **10.16% / 9.66%** |

### SR 11-7 Validation & Top Tornado Drivers
- **Satellite Validation Scorecard:** **9/9 PASS** across all segment x target (`PD`, `LGD`, `Cure`) models (44Q train / 16Q OOT holdout MAPE `0.92%`-`9.52%`, Directional Accuracy `60.0%`-`80.0%`, Durbin-Watson `1.61`-`2.38`, Macro VIFs `1.17`-`4.78` all `< 5.0`).
- **Top Weighted CECL ECL Sensitivity Drivers (OAT Tornado):** Peak Unemployment (+/-150 bps: **\$9.20M / 360.8 bps** swing), Downturn LGD Haircut (+/-10 pp: **\$5.17M / 202.7 bps**), Fed Funds Rate (+/-150 bps: **\$4.57M / 179.3 bps**).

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

## Interactive Dashboard (4 Executive Tabs)

Styled with the **CARP Dark Mode** visual system (`.streamlit/config.toml` + custom CSS + `theme=None` Plotly layouts), cached via `@st.cache_data` and `@st.cache_resource` for sub-second reruns:

1. **CECL vs. IFRS 9 Overview:** Executive KPI strip with live CET1 buffer & SICR status badges, scenario reserve comparison bars, TTC-to-CECL attribution waterfall, and formatted segment attribution table (`Consumer Unsecured`, `Auto`, `SME Commercial`).
2. **Macro Paths & Stage Migration:** Synchronized multi-quarter trajectories for Unemployment, Fed Funds, and CPI Inflation reflecting custom shock overlays, stacked IFRS 9 stage mix across scenarios, and interactive Markov Stage 1/2/3 migration area forecasts.
3. **ACL Roll-Forward & P&L / CET1:** Filterable quarterly ACL roll-forward schedule (`Beginning ACL + Provision - Gross Charge-Offs + Recoveries = Ending ACL`), PPNR vs. Credit Provisions bars, CET1 capital trajectory with 7.0% Basel III minimum + CCB threshold, and cumulative executive P&L summary.
4. **SR 11-7 Validation & Export:** Automated RAG governance badges, macro VIF diagnostics, full 9-model SR 11-7 Validation Scorecard, interactive 60-quarter Actual vs. Predicted OOT backtest chart (with shaded 16Q holdout window), dual OAT Tornado sensitivity charts (Weighted CECL ECL & Severe Trough CET1), and one-click CSV/Parquet exports.

---

## Repository Structure

```text
.streamlit/
  config.toml          # CARP Dark Mode theme, Windows poll watcher, telemetry off
src/cecl_macro_stress_engine/
  __init__.py          # Public package exports
  data_generator.py    # Synthetic loan tape generator + DuckDB/Parquet PortfolioStore
  macro_scenarios.py   # Base/Adverse/Severe macro generator + statsmodels satellite suite
  credit_models.py     # PIT PD, downturn LGD, EAD (amort/CPR/CCF), SICR & Markov matrices
  acl_engine.py        # Discounted CECL vs. IFRS 9 calculator + segment/stage attribution
  pnl_rollforward.py   # Multi-quarter ACL roll-forward + NII, PPNR, ROA, CET1 sensitivity
  validation.py        # SR 11-7 OOT backtesting, residual diagnostics, and OAT Tornado suite
  dashboard/
    app.py             # Interactive 4-tab CARP Dark Mode Streamlit + Plotly simulator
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
# Windows PowerShell (standard local browser launch):
.\.venv\Scripts\python.exe -m streamlit run src/cecl_macro_stress_engine/dashboard/app.py

# Windows PowerShell (headless mode, no auto browser popup):
.\.venv\Scripts\python.exe -m streamlit run src/cecl_macro_stress_engine/dashboard/app.py --server.headless true
```

```bash
# macOS / Linux:
python -m streamlit run src/cecl_macro_stress_engine/dashboard/app.py
```

Note: The very first launch after a fresh install on Windows may take 5-15 seconds while Python compiles Plotly bytecode caches (`.pyc`); subsequent launches and cached slider reruns complete in under a second.
