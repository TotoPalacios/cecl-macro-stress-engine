# cecl-macro-stress-engine

Institutional-grade **US GAAP CECL (ASC 326)** and **IFRS 9** Macroeconomic Stress Testing, Provisioning, ACL Roll-Forward, and P&L / Capital Sensitivity Engine in Python.

## Overview

`cecl-macro-stress-engine` models loan-level credit risk and financial statement impacts across multi-quarter macroeconomic scenarios (**Base**, **Adverse**, **Severe**, plus custom shock overlays and probability-weighted views):

- **Synthetic Multi-Segment Loan Tape (`data_generator.py`):** Generates realistic retail (`consumer_unsecured`), `auto`, and `sme_commercial` portfolios across amortizing installment loans and revolving credit lines with origination vintages, FICO/internal rating migration (`R1`-`R7`), APRs, LTVs, and initial IFRS 9 staging, backed by DuckDB and Parquet (`PortfolioStore`).
- **Macro Scenarios & Econometric Satellites (`macro_scenarios.py`):** Generates multi-quarter trajectories for Fed Funds rate, unemployment, and CPI inflation with smooth custom shock overrides (`MacroShockSpec`). Fits 9 segment-level `statsmodels` logit-OLS satellite regressions projecting PD, downturn LGD, and Stage 2-to-1 cure multipliers and log-odds shifts.
- **Credit Risk Term-Structure Models (`credit_models.py`):** Computes vectorized quarterly marginal and cumulative Point-in-Time (PIT) PDs with vintage seasoning, rating cyclical betas, and ASC 326 straight-line R&S reversion; downturn-adjusted collateral LGD curves; EAD schedules with amortization, rate-sensitive CPR prepayment, and stage/macro-sensitive revolving CCFs; plus IFRS 9 SICR staging and 3x3 stochastic Markov transition matrices.
- **CECL vs. IFRS 9 Provisioning Engine (`acl_engine.py`):** Discounts quarterly expected losses at each loan's Effective Interest Rate (EIR/APR), comparing **US GAAP CECL** (Lifetime ECL for all loans) against **IFRS 9** (Stage 1 = 12-month ECL; Stage 2 & 3 = Lifetime ECL) with exact segment and stage attribution isolating macro parameter shocks and the IFRS 9 SICR cliff effect.
- **ACL Roll-Forward & P&L / Capital Sensitivity (`pnl_rollforward.py`):** Reconciles quarterly `Beginning ACL + Provision Expense - Gross Charge-Offs + Recoveries = Ending ACL` alongside Net Interest Income (NII), deposit-beta funding repricing, non-accrual interest suspension drag, PPNR, Pre-Tax Income, ROA, and CET1 capital ratio impact (bps).
- **Federal Reserve SR 11-7 Model Validation Suite (`validation.py`):** Runs walk-forward Out-of-Time (OOT) backtesting (44Q train / 16Q holdout), econometric residual & stability diagnostics (Durbin-Watson, VIF, Jarque-Bera, Breusch-Pagan) with automated RAG governance badges (`PASS` / `WATCH` / `FAIL`), and One-at-a-Time (OAT) Tornado sensitivity analysis on Weighted CECL ECL and Severe Trough CET1.
- **Executive Interactive Simulator (`dashboard/app.py`):** CARP Dark Mode Streamlit + Plotly CFO / Risk Manager interface for live macro shock sliders, scenario weight tuning, stage migration visualizations, ACL roll-forward inspection, SR 11-7 backtesting & Tornado sensitivity charts, and CSV/Parquet report exports.

## Accounting Methodology Notes (ASC 326 vs. IFRS 9)

| Dimension | US GAAP CECL (ASC 326) | IFRS 9 |
| :--- | :--- | :--- |
| **Loss Horizon (Performing / Stage 1)** | Lifetime Expected Credit Loss from Day 1 | 12-Month Expected Credit Loss |
| **Loss Horizon (Deteriorated / Stage 2)** | Lifetime Expected Credit Loss | Lifetime Expected Credit Loss (triggered by SICR) |
| **Loss Horizon (Impaired / Stage 3)** | Lifetime Expected Credit Loss (`PD = 100%`) | Lifetime Expected Credit Loss (`PD = 100%`, non-accrual) |
| **SICR Cliff Effect** | None (front-loaded lifetime reserves) | Material jump (`Lifetime - 12m ECL`) when loans migrate Stage 1 -> Stage 2 |
| **Beyond R&S Forecast Horizon** | Straight-line reversion (4Q default) to neutral TTC parameters | Straight-line reversion to long-run macro equilibrium |

## Repository Structure

```text
src/cecl_macro_stress_engine/
  __init__.py          # Public package exports
  data_generator.py    # Synthetic loan tape generator + DuckDB/Parquet PortfolioStore
  macro_scenarios.py   # Base/Adverse/Severe macro generator + statsmodels satellite suite
  credit_models.py     # PIT PD, downturn LGD, EAD (amort/CPR/CCF), SICR & Markov matrices
  acl_engine.py        # Discounted CECL vs. IFRS 9 calculator + segment/stage attribution
  pnl_rollforward.py   # Multi-quarter ACL roll-forward + NII, PPNR, ROA, CET1 sensitivity
  validation.py        # SR 11-7 OOT backtesting, residual diagnostics, and OAT Tornado suite
  dashboard/
    app.py             # Interactive CARP Dark Mode Streamlit + Plotly simulator
tests/
  test_smoke.py
  test_data_generator.py
  test_macro_scenarios.py
  test_credit_models.py
  test_acl_engine.py
  test_pnl_rollforward.py
  test_validation.py
```

## Quickstart

### 1. Install Environment

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev,dashboard]"
```

### 2. Run Unit Tests & Linter

```bash
pytest -v
ruff check .
```

### 3. Run the Python Engine Programmatically

```python
from cecl_macro_stress_engine import (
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
```

### 4. Run Federal Reserve SR 11-7 Model Validation & Tornado Sensitivity

```python
from cecl_macro_stress_engine import ModelValidationSuite

validation = ModelValidationSuite().run(loans)
print(validation.scorecard[["segment", "target", "oot_mape_pct", "durbin_watson", "max_vif", "rag_status"]])
print(validation.cecl_tornado[["driver", "low_delta", "high_delta", "swing", "swing_bps"]])
```

### 5. Launch the Interactive CFO / Risk Manager Dashboard

The repository includes `.streamlit/config.toml` configured with `gatherUsageStats = false` (skipping first-run email prompts) and `fileWatcherType = "poll"` for reliable Windows startup.

```powershell
# Windows PowerShell (standard local browser launch):
.\.venv\Scripts\python.exe -m streamlit run src/cecl_macro_stress_engine/dashboard/app.py

# Headless mode (no automatic browser popup):
.\.venv\Scripts\python.exe -m streamlit run src/cecl_macro_stress_engine/dashboard/app.py --server.headless true
```

```bash
# macOS / Linux:
python -m streamlit run src/cecl_macro_stress_engine/dashboard/app.py
```

Note: The very first launch after a fresh install on Windows may take 5-15 seconds while Python compiles Plotly bytecode caches (`.pyc`); subsequent launches and cached slider updates run in under a second.
