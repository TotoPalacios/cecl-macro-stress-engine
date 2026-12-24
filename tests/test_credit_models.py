"""unit tests for PIT PD, downturn LGD, EAD schedules, and IFRS 9 stage migration."""

from __future__ import annotations

import numpy as np
import pytest

from cecl_macro_stress_engine.credit_models import (
    CreditModelConfig,
    compute_stage_transition_matrices,
    evaluate_sicr_staging,
    project_ead_term_structure,
    project_lgd_term_structure,
    project_pd_term_structure,
    project_stage_distribution,
    seasoning_multiplier,
)
from cecl_macro_stress_engine.data_generator import (
    VALID_SEGMENTS,
    PortfolioConfig,
    generate_loan_portfolio,
)
from cecl_macro_stress_engine.macro_scenarios import (
    MacroSatelliteSuite,
    MacroShockSpec,
    generate_all_scenarios,
    generate_macro_scenario,
)


@pytest.fixture(scope="module")
def sample_context() -> tuple:
    loans = generate_loan_portfolio(PortfolioConfig(n_loans=1000, seed=42))
    suite = MacroSatelliteSuite.fit(seed=123)
    scenarios = generate_all_scenarios(horizon_quarters=20)
    proj = {name: suite.project_scenario(df) for name, df in scenarios.items()}
    return loans, suite, scenarios, proj


def test_seasoning_multiplier_hump_shape() -> None:
    ages = np.arange(0, 32)
    for seg in VALID_SEGMENTS:
        mult = seasoning_multiplier(ages, seg)
        assert (mult >= 0.50).all()
        assert (mult <= 1.35).all()
        # early-to-mid life peak exceeds mature seasoned tail.
        assert mult.max() > mult[-1]


def test_pd_term_structure_identities_and_stress_monotonicity(sample_context: tuple) -> None:
    loans, _, _, proj = sample_context

    pd_base = project_pd_term_structure(loans, proj["base"])
    pd_adv = project_pd_term_structure(loans, proj["adverse"])
    pd_sev = project_pd_term_structure(loans, proj["severe"])

    # sum of marginal PDs equals final cumulative PD for every loan.
    for ts in (pd_base, pd_adv, pd_sev):
        assert np.allclose(ts.marginal_pd.sum(axis=1), ts.pd_lifetime_pit, atol=1e-10)
        assert (ts.marginal_pd >= 0.0).all()
        assert ((ts.cumulative_pd >= 0.0) & (ts.cumulative_pd <= 1.0)).all()
        # cumulative PD is non-decreasing across quarters.
        assert (np.diff(ts.cumulative_pd, axis=1) >= -1e-12).all()
        # inactive quarters beyond remaining term have zero marginal PD.
        assert np.all(ts.marginal_pd[~ts.active_mask] == 0.0)

    # stage 3 loans recognize 100% PD immediately in Q1.
    stage3_mask = loans["ifrs9_stage"].to_numpy() == 3
    assert stage3_mask.any()
    assert np.allclose(pd_base.marginal_pd[stage3_mask, 0], 1.0)
    assert np.allclose(pd_base.marginal_pd[stage3_mask, 1:], 0.0)

    # performing loans exhibit strictly higher lifetime PDs under adverse and severe stress.
    perf_mask = ~stage3_mask
    assert pd_base.pd_lifetime_pit[perf_mask].mean() < pd_adv.pd_lifetime_pit[perf_mask].mean()
    assert pd_adv.pd_lifetime_pit[perf_mask].mean() < pd_sev.pd_lifetime_pit[perf_mask].mean()


def test_downturn_lgd_bounds_and_stress_monotonicity(sample_context: tuple) -> None:
    loans, _, _, proj = sample_context

    lgd_base = project_lgd_term_structure(loans, proj["base"])
    lgd_adv = project_lgd_term_structure(loans, proj["adverse"])
    lgd_sev = project_lgd_term_structure(loans, proj["severe"])

    for mat in (lgd_base, lgd_adv, lgd_sev):
        assert ((mat >= 0.05) & (mat <= 0.98)).all()

    # peak horizon LGD rises monotonically across macro stress regimes.
    assert lgd_base[:, :20].mean() < lgd_adv[:, :20].mean() < lgd_sev[:, :20].mean()


def test_ead_amortization_cpr_and_revolving_ccf(sample_context: tuple) -> None:
    loans, suite, _, proj = sample_context

    ead_base = project_ead_term_structure(loans, proj["base"])
    ead_sev = project_ead_term_structure(loans, proj["severe"])

    assert (ead_base >= 0.0).all()

    # installment loans amortize and prepay smoothly downward, hitting 0 after remaining term.
    inst_idx = np.where(
        (loans["facility_type"].to_numpy() == "installment")
        & (loans["ifrs9_stage"].to_numpy() == 1)
        & (loans["remaining_term_quarters"].to_numpy() >= 8)
    )[0]
    assert len(inst_idx) > 0
    assert np.allclose(ead_base[inst_idx, 0], loans["current_balance"].to_numpy()[inst_idx])
    assert (np.diff(ead_base[inst_idx, :8], axis=1) < 0.0).all()

    # lower interest rates speed up CPR prepayment on installment loans (lower surviving EAD).
    low_rate_scen = generate_macro_scenario(
        "base",
        horizon_quarters=20,
        shock=MacroShockSpec(fed_funds_shock_pp=-2.0, peak_quarter=2, half_life_quarters=8.0),
    )
    high_rate_scen = generate_macro_scenario(
        "base",
        horizon_quarters=20,
        shock=MacroShockSpec(fed_funds_shock_pp=2.0, peak_quarter=2, half_life_quarters=8.0),
    )
    ead_low_rate = project_ead_term_structure(loans, suite.project_scenario(low_rate_scen))
    ead_high_rate = project_ead_term_structure(loans, suite.project_scenario(high_rate_scen))
    assert ead_low_rate[inst_idx, 6].mean() < ead_high_rate[inst_idx, 6].mean()

    # revolving lines include drawn balance + CCF * undrawn commitment and rise under stress.
    rev_idx = np.where(
        (loans["facility_type"].to_numpy() == "revolving")
        & (loans["undrawn_commitment"].to_numpy() > 0.0)
    )[0]
    assert len(rev_idx) > 0
    drawn_rev = loans["current_balance"].to_numpy()[rev_idx]
    limit_rev = loans["credit_limit"].to_numpy()[rev_idx]
    assert (ead_base[rev_idx, 0] > drawn_rev).all()
    assert (ead_base[rev_idx, 0] <= limit_rev + 1e-6).all()
    assert ead_sev[rev_idx, 4].mean() > ead_base[rev_idx, 4].mean()


def test_sicr_staging_and_markov_transition_matrices(sample_context: tuple) -> None:
    loans, _, _, proj = sample_context

    pd_base = project_pd_term_structure(loans, proj["base"])
    pd_adv = project_pd_term_structure(loans, proj["adverse"])
    pd_sev = project_pd_term_structure(loans, proj["severe"])

    stg_base = evaluate_sicr_staging(loans, pd_base)
    stg_adv = evaluate_sicr_staging(loans, pd_adv)
    stg_sev = evaluate_sicr_staging(loans, pd_sev)

    # more stage 1 loans trigger SICR migration into stage 2 as stress intensifies.
    mig_base = int(stg_base["migrated_1_to_2"].sum())
    mig_adv = int(stg_adv["migrated_1_to_2"].sum())
    mig_sev = int(stg_sev["migrated_1_to_2"].sum())
    assert mig_base <= mig_adv < mig_sev
    assert mig_sev > 0

    # stage 3 loans always remain stage 3.
    init_s3 = loans["ifrs9_stage"].to_numpy() == 3
    assert (stg_sev.loc[init_s3, "stressed_stage"] == 3).all()

    # transition matrices are valid stochastic matrices across every segment and quarter.
    tm_base = compute_stage_transition_matrices(proj["base"])
    tm_sev = compute_stage_transition_matrices(proj["severe"])

    for tm in (tm_base, tm_sev):
        r1 = tm["p_11"] + tm["p_12"] + tm["p_13"]
        r2 = tm["p_21"] + tm["p_22"] + tm["p_23"]
        r3 = tm["p_31"] + tm["p_32"] + tm["p_33"]
        assert np.allclose(r1, 1.0, atol=1e-4)
        assert np.allclose(r2, 1.0, atol=1e-4)
        assert np.allclose(r3, 1.0, atol=1e-4)

    # under severe stress, S1->S2 migration jumps and S2->S1 cure drops relative to base.
    assert tm_sev["p_12"].max() > tm_base["p_12"].max()
    assert tm_sev["p_21"].min() < tm_base["p_21"].min()

    # multi-quarter Markov stage distribution sums to 1.0 and builds stage 2/3 under stress.
    dist_base = project_stage_distribution((0.88, 0.10, 0.02), tm_base, "consumer_unsecured")
    dist_sev = project_stage_distribution((0.88, 0.10, 0.02), tm_sev, "consumer_unsecured")
    totals = dist_sev["stage_1_share"] + dist_sev["stage_2_share"] + dist_sev["stage_3_share"]
    assert np.allclose(totals, 1.0, atol=1e-4)
    assert dist_sev["stage_1_share"].iloc[-1] < dist_base["stage_1_share"].iloc[-1]
    assert dist_sev["stage_3_share"].iloc[-1] > dist_base["stage_3_share"].iloc[-1]


def test_credit_model_config_validation() -> None:
    with pytest.raises(ValueError, match="sicr_pd_ratio_threshold"):
        CreditModelConfig(sicr_pd_ratio_threshold=1.0)
    with pytest.raises(ValueError, match="reversion_quarters"):
        CreditModelConfig(reversion_quarters=0)
