"""Unit tests for multi-quarter ACL roll-forward, NII/PPNR P&L sensitivity, and CET1 capital."""

from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np
import pytest

from cecl_macro_stress_engine.data_generator import PortfolioConfig, generate_loan_portfolio
from cecl_macro_stress_engine.macro_scenarios import (
    VALID_SCENARIOS,
    MacroSatelliteSuite,
    MacroShockSpec,
    ScenarioWeights,
    generate_all_scenarios,
)
from cecl_macro_stress_engine.pnl_rollforward import PnLConfig, PnLRollForwardEngine


@pytest.fixture(scope="module")
def phase3_bundle():
    loans = generate_loan_portfolio(PortfolioConfig(n_loans=1500, seed=42))
    suite = MacroSatelliteSuite.fit(seed=123)
    weights = ScenarioWeights(base=0.50, adverse=0.35, severe=0.15)
    pnl_cfg = PnLConfig(rollforward_quarters=12)
    engine = PnLRollForwardEngine(
        satellite_suite=suite,
        pnl_config=pnl_cfg,
        weights=weights,
    )
    res = engine.run(loans, horizon_quarters=20)
    return loans, suite, res


def test_acl_rollforward_exact_accounting_identity(phase3_bundle: tuple) -> None:
    _, _, res = phase3_bundle
    rf = res.acl_rollforward

    # Beginning ACL + Provision Expense - Gross Charge-Offs + Recoveries == Ending ACL.
    lhs = (
        rf["beginning_acl"]
        + rf["provision_expense"]
        - rf["gross_charge_offs"]
        + rf["recoveries"]
    )
    assert np.allclose(lhs, rf["ending_acl"], atol=0.05)

    # Net Charge-Offs == Gross Charge-Offs - Recoveries, and Reserve Build == End - Beg.
    assert np.allclose(rf["gross_charge_offs"] - rf["recoveries"], rf["net_charge_offs"], atol=0.05)
    assert np.allclose(rf["ending_acl"] - rf["beginning_acl"], rf["reserve_build_release"], atol=0.05)
    assert (rf["gross_charge_offs"] >= rf["net_charge_offs"] - 1e-6).all()
    assert (rf["recoveries"] >= 0.0).all()

    # Exact quarter-over-quarter continuity: Beginning_ACL[q] == Ending_ACL[q-1].
    for scen in (*VALID_SCENARIOS, "weighted"):
        for regime in ("cecl", "ifrs9"):
            sub = rf.loc[(rf["scenario"] == scen) & (rf["regime"] == regime)].sort_values(
                "quarter_index"
            )
            assert len(sub) == 12
            beg = sub["beginning_acl"].to_numpy()[1:]
            prev_end = sub["ending_acl"].to_numpy()[:-1]
            assert np.allclose(beg, prev_end, atol=0.05)

    # Ending CECL ACL is always >= Ending IFRS 9 ACL in every scenario and quarter.
    cecl_end = rf.loc[rf["regime"] == "cecl"].sort_values(["scenario", "quarter_index"])[
        "ending_acl"
    ]
    ifrs9_end = rf.loc[rf["regime"] == "ifrs9"].sort_values(["scenario", "quarter_index"])[
        "ending_acl"
    ]
    assert (cecl_end.to_numpy() + 0.05 >= ifrs9_end.to_numpy()).all()


def test_pnl_waterfall_and_capital_sensitivity(phase3_bundle: tuple) -> None:
    _, _, res = phase3_bundle
    pnl = res.pnl_schedule
    exec_sum = res.executive_summary.set_index("scenario")

    # P&L accounting identities hold across all scenarios and quarters.
    assert np.allclose(pnl["interest_income"] - pnl["interest_expense"], pnl["nii"], atol=0.05)
    assert np.allclose(
        pnl["nii"] + pnl["non_interest_income"] - pnl["non_interest_expense"],
        pnl["ppnr"],
        atol=0.05,
    )
    assert np.allclose(
        pnl["ppnr"] - pnl["provision_cecl"], pnl["pre_tax_income_cecl"], atol=0.05
    )
    assert np.allclose(
        pnl["ppnr"] - pnl["provision_ifrs9"], pnl["pre_tax_income_ifrs9"], atol=0.05
    )

    # Severity ordering: Severe has higher cumulative provisions, higher non-accrual drag,
    # lower cumulative Pre-Tax Income, and lower trough CET1 than Base.
    assert exec_sum.loc["base", "cum_provision_cecl"] < exec_sum.loc["adverse", "cum_provision_cecl"]
    assert exec_sum.loc["adverse", "cum_provision_cecl"] < exec_sum.loc["severe", "cum_provision_cecl"]
    assert exec_sum.loc["severe", "cum_non_accrual_drag"] > exec_sum.loc["base", "cum_non_accrual_drag"]
    assert exec_sum.loc["severe", "cum_pre_tax_cecl"] < exec_sum.loc["base", "cum_pre_tax_cecl"]
    assert exec_sum.loc["severe", "trough_cet1_cecl_pct"] < exec_sum.loc["base", "trough_cet1_cecl_pct"]

    # Weighted executive P&L flows match exact 50/35/15 probability weighting.
    w = res.acl_engine_result.weights.as_dict()
    for col in ("cum_nii", "cum_ppnr", "cum_nco", "cum_provision_cecl", "cum_pre_tax_cecl"):
        expected = sum(w[s] * float(exec_sum.loc[s, col]) for s in VALID_SCENARIOS)
        assert np.isclose(float(exec_sum.loc["weighted", col]), expected, rtol=1e-4)


def test_funding_beta_rate_shock_compresses_nim(phase3_bundle: tuple) -> None:
    loans, suite, _ = phase3_bundle
    rate_hike_shock = MacroShockSpec(fed_funds_shock_pp=3.0, peak_quarter=2, half_life_quarters=8.0)
    scenarios = generate_all_scenarios(
        horizon_quarters=16,
        custom_shocks={"base": rate_hike_shock, "adverse": rate_hike_shock, "severe": rate_hike_shock},
    )

    low_beta_res = PnLRollForwardEngine(
        satellite_suite=suite,
        pnl_config=PnLConfig(deposit_beta=0.20, rollforward_quarters=8),
    ).run(loans, scenarios=scenarios, horizon_quarters=16)

    high_beta_res = PnLRollForwardEngine(
        satellite_suite=suite,
        pnl_config=PnLConfig(deposit_beta=0.80, rollforward_quarters=8),
    ).run(loans, scenarios=scenarios, horizon_quarters=16)

    low_nim = float(
        low_beta_res.executive_summary.set_index("scenario").loc["base", "avg_nim_pct"]
    )
    high_nim = float(
        high_beta_res.executive_summary.set_index("scenario").loc["base", "avg_nim_pct"]
    )
    assert high_nim < low_nim


def test_pnl_config_validation_and_dashboard_compiles() -> None:
    with pytest.raises(ValueError, match="deposit_beta"):
        PnLConfig(deposit_beta=-0.1)
    with pytest.raises(ValueError, match="initial_cet1_ratio"):
        PnLConfig(initial_cet1_ratio=0.01)

    app_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "cecl_macro_stress_engine"
        / "dashboard"
        / "app.py"
    )
    assert app_path.exists()
    py_compile.compile(str(app_path), doraise=True)

    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    at = streamlit_testing.AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert len(at.exception) == 0
    assert len(at.metric) == 5
