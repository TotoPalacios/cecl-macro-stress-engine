"""unit tests for the US GAAP CECL vs. IFRS 9 ACL provisioning engine."""

from __future__ import annotations

import numpy as np
import pytest

from cecl_macro_stress_engine.acl_engine import ACLEngine
from cecl_macro_stress_engine.data_generator import (
    VALID_SEGMENTS,
    PortfolioConfig,
    generate_loan_portfolio,
)
from cecl_macro_stress_engine.macro_scenarios import (
    VALID_SCENARIOS,
    MacroSatelliteSuite,
    ScenarioWeights,
)


@pytest.fixture(scope="module")
def acl_result():
    loans = generate_loan_portfolio(PortfolioConfig(n_loans=1500, seed=42))
    suite = MacroSatelliteSuite.fit(seed=123)
    weights = ScenarioWeights(base=0.50, adverse=0.35, severe=0.15)
    engine = ACLEngine(satellite_suite=suite, weights=weights)
    return loans, engine.run(loans, horizon_quarters=20)


def test_cecl_vs_ifrs9_accounting_identities(acl_result: tuple) -> None:
    _, result = acl_result

    for scen in ("ttc_baseline", "base", "adverse", "severe", "weighted"):
        loan_df = result.loan_level_results[scen]
        # CECL (lifetime ECL) is always >= IFRS 9 ECL on every loan.
        assert (loan_df["cecl_ecl"] + 0.02 >= loan_df["ifrs9_ecl"]).all()
        assert (loan_df["cecl_ecl"] >= 0.0).all()
        assert (loan_df["ifrs9_ecl"] >= 0.0).all()

    # for stage 2 & stage 3 loans, CECL and IFRS 9 both recognize lifetime ECL identically.
    for scen in ("base", "adverse", "severe"):
        loan_df = result.loan_level_results[scen]
        s23 = loan_df.loc[loan_df["stressed_stage"].isin([2, 3])]
        assert np.allclose(s23["cecl_ecl"], s23["ifrs9_ecl"], atol=1e-2)

        # stage 1 loans drive the CECL vs. IFRS 9 reserve gap.
        s1 = loan_df.loc[loan_df["stressed_stage"] == 1]
        assert (s1["cecl_ecl"] > s1["ifrs9_ecl"]).any()


def test_monotonic_severity_and_probability_weighting(acl_result: tuple) -> None:
    _, result = acl_result
    summary = result.scenario_summary.set_index("scenario")

    assert summary.loc["base", "cecl_ecl"] < summary.loc["adverse", "cecl_ecl"]
    assert summary.loc["adverse", "cecl_ecl"] < summary.loc["severe", "cecl_ecl"]

    assert summary.loc["base", "ifrs9_ecl"] < summary.loc["adverse", "ifrs9_ecl"]
    assert summary.loc["adverse", "ifrs9_ecl"] < summary.loc["severe", "ifrs9_ecl"]

    # severe stress generates a materially larger IFRS 9 cliff effect than base.
    assert summary.loc["severe", "ifrs9_cliff_impact"] > summary.loc["base", "ifrs9_cliff_impact"]
    assert summary.loc["severe", "ifrs9_cliff_impact"] > 0.0

    # weighted ECL matches exact 50/35/15 linear combination of base/adverse/severe.
    w = result.weights.as_dict()
    expected_w_cecl = sum(w[s] * summary.loc[s, "cecl_ecl"] for s in VALID_SCENARIOS)
    expected_w_ifrs9 = sum(w[s] * summary.loc[s, "ifrs9_ecl"] for s in VALID_SCENARIOS)
    assert np.isclose(summary.loc["weighted", "cecl_ecl"], expected_w_cecl, rtol=1e-4)
    assert np.isclose(summary.loc["weighted", "ifrs9_ecl"], expected_w_ifrs9, rtol=1e-4)


def test_exact_attribution_reconciliation(acl_result: tuple) -> None:
    _, result = acl_result
    summary = result.scenario_summary.set_index("scenario")

    ttc_cecl = float(summary.loc["ttc_baseline", "cecl_ecl"])
    ttc_ifrs9 = float(summary.loc["ttc_baseline", "ifrs9_ecl"])

    for scen in ("base", "adverse", "severe", "weighted"):
        # CECL = TTC baseline + macro stress impact.
        cecl_recon = ttc_cecl + float(summary.loc[scen, "macro_stress_impact_cecl"])
        assert np.isclose(cecl_recon, float(summary.loc[scen, "cecl_ecl"]), atol=1.0)

        # IFRS 9 = TTC baseline + macro parameter impact + stage migration cliff impact.
        ifrs9_recon = (
            ttc_ifrs9
            + float(summary.loc[scen, "macro_param_impact_ifrs9"])
            + float(summary.loc[scen, "ifrs9_cliff_impact"])
        )
        assert np.isclose(ifrs9_recon, float(summary.loc[scen, "ifrs9_ecl"]), atol=1.0)

        # segment attribution sums reconcile to portfolio totals.
        seg_sub = result.segment_attribution.loc[result.segment_attribution["scenario"] == scen]
        assert set(seg_sub["segment"]) == set(VALID_SEGMENTS)
        assert np.isclose(seg_sub["cecl_ecl"].sum(), summary.loc[scen, "cecl_ecl"], atol=1.0)
        assert np.isclose(seg_sub["ifrs9_ecl"].sum(), summary.loc[scen, "ifrs9_ecl"], atol=1.0)

    # stage attribution sums reconcile to portfolio totals for discrete scenarios.
    for scen in ("base", "adverse", "severe"):
        stg_sub = result.stage_attribution.loc[result.stage_attribution["scenario"] == scen]
        assert np.isclose(stg_sub["cecl_ecl"].sum(), summary.loc[scen, "cecl_ecl"], atol=1.0)
        assert np.isclose(stg_sub["ifrs9_ecl"].sum(), summary.loc[scen, "ifrs9_ecl"], atol=1.0)
        # stage 2 & 3 have zero CECL-vs-IFRS 9 gap.
        s23_gap = stg_sub.loc[stg_sub["stressed_stage"].isin([2, 3]), "cecl_vs_ifrs9_gap"].sum()
        assert np.isclose(s23_gap, 0.0, atol=1.0)


def test_eir_discounting_reduces_ecl_relative_to_undiscounted(acl_result: tuple) -> None:
    _, result = acl_result
    for scen in VALID_SCENARIOS:
        q_df = result.quarterly_expected_losses[scen]
        assert len(q_df) == 20 * len(VALID_SEGMENTS)
        assert q_df["expected_loss_discounted"].sum() < q_df["expected_loss_undiscounted"].sum()
