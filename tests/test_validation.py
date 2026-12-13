"""Unit tests for Federal Reserve SR 11-7 Model Validation, OOT Backtesting & Tornado Suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cecl_macro_stress_engine.data_generator import (
    VALID_SEGMENTS,
    PortfolioConfig,
    generate_loan_portfolio,
)
from cecl_macro_stress_engine.macro_scenarios import (
    VALID_TARGETS,
    MacroSatelliteSuite,
    generate_historical_macro_panel,
)
from cecl_macro_stress_engine.pnl_rollforward import PnLConfig
from cecl_macro_stress_engine.validation import (
    ModelValidationSuite,
    ValidationConfig,
    _evaluate_rag,
    compute_macro_vif_table,
    run_oot_backtest_and_diagnostics,
    run_tornado_sensitivity,
)


def test_oot_backtest_splits_metrics_and_diagnostics() -> None:
    panel = generate_historical_macro_panel(n_quarters=60, seed=123)
    cfg = ValidationConfig(oot_quarters=16)
    scorecard, series, vif_df = run_oot_backtest_and_diagnostics(
        historical_df=panel,
        config=cfg,
    )

    # All 9 segment x target satellite models evaluated with exact 44Q train / 16Q OOT split.
    assert len(scorecard) == len(VALID_SEGMENTS) * len(VALID_TARGETS)
    assert (scorecard["n_train"] == 44).all()
    assert (scorecard["n_oot"] == 16).all()

    # Econometric diagnostics are finite and within valid statistical ranges.
    assert ((scorecard["durbin_watson"] >= 0.0) & (scorecard["durbin_watson"] <= 4.0)).all()
    assert (scorecard["max_vif"] >= 1.0).all()
    assert ((scorecard["jb_pvalue"] >= 0.0) & (scorecard["jb_pvalue"] <= 1.0)).all()
    assert ((scorecard["bp_pvalue"] >= 0.0) & (scorecard["bp_pvalue"] <= 1.0)).all()
    assert (scorecard["oot_rmse"] >= 0.0).all()
    assert (scorecard["oot_mae"] >= 0.0).all()
    assert (scorecard["oot_mape_pct"] >= 0.0).all()
    assert (
        (scorecard["oot_directional_acc_pct"] >= 0.0)
        & (scorecard["oot_directional_acc_pct"] <= 100.0)
    ).all()
    assert set(scorecard["rag_status"]).issubset({"PASS", "WATCH", "FAIL"})

    # Core macro predictor VIF table covers unemployment, Fed Funds, and CPI cleanly.
    assert list(vif_df["feature"]) == ["unemployment_rate", "fed_funds_rate", "cpi_yoy"]
    assert (vif_df["vif"] >= 1.0).all()
    assert (vif_df["vif"] < 10.0).all()

    # Backtest series covers all 60 quarters per model with exact residual identity.
    assert len(series) == 60 * len(VALID_SEGMENTS) * len(VALID_TARGETS)
    assert set(series["split"]) == {"in_sample", "out_of_time"}
    assert np.allclose(series["actual"] - series["predicted"], series["residual"], atol=1e-5)


def test_sr11_7_rag_threshold_logic() -> None:
    cfg = ValidationConfig()

    status_pass, _ = _evaluate_rag(
        dw_stat=2.0,
        max_vif=2.1,
        jb_pval=0.45,
        bp_pval=0.30,
        oot_mape_pct=8.5,
        rmse_ratio=1.2,
        cfg=cfg,
    )
    assert status_pass == "PASS"

    status_watch, note_watch = _evaluate_rag(
        dw_stat=1.20,
        max_vif=2.5,
        jb_pval=0.35,
        bp_pval=0.25,
        oot_mape_pct=12.0,
        rmse_ratio=1.3,
        cfg=cfg,
    )
    assert status_watch == "WATCH"
    assert "DW=" in note_watch

    status_fail, note_fail = _evaluate_rag(
        dw_stat=2.0,
        max_vif=14.2,
        jb_pval=0.002,
        bp_pval=0.25,
        oot_mape_pct=42.0,
        rmse_ratio=1.5,
        cfg=cfg,
    )
    assert status_fail == "FAIL"
    assert "VIF=" in note_fail and "OOT MAPE=" in note_fail


def test_tornado_sensitivity_ordering_and_economic_direction() -> None:
    loans = generate_loan_portfolio(PortfolioConfig(n_loans=1200, seed=42))
    suite = MacroSatelliteSuite.fit(seed=123)

    cecl_t, cet1_t = run_tornado_sensitivity(
        loans_df=loans,
        satellite_suite=suite,
        pnl_config=PnLConfig(rollforward_quarters=12),
    )

    expected_drivers = {
        "Peak Unemployment Rate",
        "Fed Funds Policy Rate",
        "CPI Inflation",
        "Downturn LGD Haircut",
        "Prepayment Speed (CPR)",
        "Deposit Repricing Beta",
    }
    assert set(cecl_t["driver"]) == expected_drivers
    assert set(cet1_t["driver"]) == expected_drivers

    # Sorted strictly non-increasing by total swing.
    assert (np.diff(cecl_t["swing"].to_numpy()) <= 1e-9).all()
    assert (np.diff(cet1_t["swing"].to_numpy()) <= 1e-9).all()

    # Exact delta and swing identities.
    for df in (cecl_t, cet1_t):
        assert np.allclose(df["high_value"] - df["base_value"], df["high_delta"], atol=1e-3)
        assert np.allclose(df["low_value"] - df["base_value"], df["low_delta"], atol=1e-3)
        assert np.allclose(np.abs(df["high_value"] - df["low_value"]), df["swing"], atol=1e-3)

    # Economic direction checks on Weighted CECL ECL:
    # Higher unemployment and higher LGD strictly increase ECL; faster CPR reduces ECL.
    cecl_idx = cecl_t.set_index("driver")
    assert cecl_idx.loc["Peak Unemployment Rate", "high_value"] > cecl_idx.loc[
        "Peak Unemployment Rate", "low_value"
    ]
    assert cecl_idx.loc["Downturn LGD Haircut", "high_value"] > cecl_idx.loc[
        "Downturn LGD Haircut", "low_value"
    ]
    assert cecl_idx.loc["CPI Inflation", "high_delta"] > 0.0
    assert cecl_idx.loc["CPI Inflation", "low_delta"] < 0.0
    assert cecl_idx.loc["Prepayment Speed (CPR)", "high_value"] < cecl_idx.loc[
        "Prepayment Speed (CPR)", "low_value"
    ]

    # Economic direction checks on Severe Trough CET1 Ratio:
    # Higher unemployment and higher LGD strictly reduce Severe Trough CET1.
    cet1_idx = cet1_t.set_index("driver")
    assert cet1_idx.loc["Peak Unemployment Rate", "high_value"] < cet1_idx.loc[
        "Peak Unemployment Rate", "low_value"
    ]
    assert cet1_idx.loc["Downturn LGD Haircut", "high_value"] < cet1_idx.loc[
        "Downturn LGD Haircut", "low_value"
    ]


def test_model_validation_suite_facade_and_dashboard_validation_tab() -> None:
    loans = generate_loan_portfolio(PortfolioConfig(n_loans=800, seed=42))
    val_suite = ModelValidationSuite(pnl_config=PnLConfig(rollforward_quarters=8))
    res = val_suite.run(loans)

    assert len(res.scorecard) == 9
    assert len(res.cecl_tornado) == 6
    assert len(res.cet1_tornado) == 6
    assert len(res.vif_table) == 3

    # Verify VIF helper directly and validation config guards.
    panel = generate_historical_macro_panel(n_quarters=40, seed=123)
    vif = compute_macro_vif_table(panel)
    assert len(vif) == 3
    with pytest.raises(ValueError, match="oot_quarters"):
        ValidationConfig(oot_quarters=2)

    # Verify the upgraded Streamlit dashboard renders the SR 11-7 validation tab with 0 errors.
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    app_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "cecl_macro_stress_engine"
        / "dashboard"
        / "app.py"
    )
    at = streamlit_testing.AppTest.from_file(str(app_path), default_timeout=90)
    at.run()
    assert len(at.exception) == 0
    assert len(at.metric) == 5
