"""unit tests for multi-quarter macro scenarios and statsmodels satellite models."""

from __future__ import annotations

import numpy as np
import pytest

from cecl_macro_stress_engine.data_generator import VALID_SEGMENTS
from cecl_macro_stress_engine.macro_scenarios import (
    VALID_SCENARIOS,
    MacroSatelliteSuite,
    MacroShockSpec,
    MacroStartingPoint,
    ScenarioWeights,
    generate_all_scenarios,
    generate_historical_macro_panel,
    generate_macro_scenario,
)


def test_scenario_ordering_and_horizon_geometry() -> None:
    scenarios = generate_all_scenarios(horizon_quarters=20, start_quarter="2027Q1")
    assert set(scenarios.keys()) == set(VALID_SCENARIOS)

    for name, df in scenarios.items():
        assert len(df) == 20
        assert df["quarter"].iloc[0] == "2027Q1"
        assert df["quarter"].iloc[-1] == "2031Q4"
        assert (df["scenario"] == name).all()
        assert (df["fed_funds_rate"] >= 0.10).all()
        assert (df["unemployment_rate"] >= 2.50).all()

    base_peak_u = scenarios["base"]["unemployment_rate"].max()
    adv_peak_u = scenarios["adverse"]["unemployment_rate"].max()
    sev_peak_u = scenarios["severe"]["unemployment_rate"].max()

    assert base_peak_u < adv_peak_u < sev_peak_u
    assert sev_peak_u >= 9.0


def test_custom_shock_override_shifts_macro_path() -> None:
    base = generate_macro_scenario("base", horizon_quarters=16)
    shocked = generate_macro_scenario(
        "base",
        horizon_quarters=16,
        shock=MacroShockSpec(
            unemployment_shock_pp=2.5,
            fed_funds_shock_pp=1.25,
            cpi_shock_pp=1.5,
            peak_quarter=4,
            half_life_quarters=6.0,
        ),
    )

    u_diff = shocked["unemployment_rate"] - base["unemployment_rate"]
    ff_diff = shocked["fed_funds_rate"] - base["fed_funds_rate"]
    cpi_diff = shocked["cpi_yoy"] - base["cpi_yoy"]

    assert np.isclose(u_diff.iloc[3], 2.5, atol=1e-2)
    assert np.isclose(ff_diff.iloc[3], 1.25, atol=1e-2)
    assert np.isclose(cpi_diff.iloc[3], 1.5, atol=1e-2)
    # shock decays smoothly after peak quarter.
    assert u_diff.iloc[-1] < u_diff.iloc[3]


def test_satellite_suite_econometric_fit_and_monotonic_stress() -> None:
    panel = generate_historical_macro_panel(n_quarters=60, seed=123)
    assert len(panel) == 60 * len(VALID_SEGMENTS)

    suite = MacroSatelliteSuite.fit(historical_df=panel)
    diag = suite.diagnostics_summary()
    assert len(diag) == len(VALID_SEGMENTS) * 3

    # verify high explanatory power and economically correct signs for unemployment.
    for seg in VALID_SEGMENTS:
        pd_mod = suite.get_model(seg, "pd")
        lgd_mod = suite.get_model(seg, "lgd")
        cure_mod = suite.get_model(seg, "cure")

        assert pd_mod.r_squared > 0.75
        assert lgd_mod.r_squared > 0.65
        assert cure_mod.r_squared > 0.65

        assert pd_mod.model.params["unemployment_rate"] > 0.0
        assert lgd_mod.model.params["unemployment_rate"] > 0.0
        assert cure_mod.model.params["unemployment_rate"] < 0.0

        coef_tbl = pd_mod.coefficients_table()
        assert {"feature", "coef", "std_err", "t_stat", "p_value"} == set(coef_tbl.columns)

    scenarios = generate_all_scenarios(horizon_quarters=20)
    proj_base = suite.project_scenario(scenarios["base"])
    proj_adv = suite.project_scenario(scenarios["adverse"])
    proj_sev = suite.project_scenario(scenarios["severe"])

    for seg in VALID_SEGMENTS:
        b = proj_base.loc[proj_base["segment"] == seg]
        a = proj_adv.loc[proj_adv["segment"] == seg]
        s = proj_sev.loc[proj_sev["segment"] == seg]

        # peak PD and LGD multipliers must strictly increase with scenario severity.
        assert b["pd_multiplier"].max() < a["pd_multiplier"].max() < s["pd_multiplier"].max()
        assert b["lgd_multiplier"].max() < a["lgd_multiplier"].max() < s["lgd_multiplier"].max()

        # trough cure multiplier must strictly decrease with scenario severity.
        assert s["cure_multiplier"].min() < a["cure_multiplier"].min() < b["cure_multiplier"].min()

        # predicted probabilities remain strictly bounded in (0, 1).
        for df_seg in (b, a, s):
            assert ((df_seg["predicted_quarterly_pd"] > 0.0) & (df_seg["predicted_quarterly_pd"] < 1.0)).all()
            assert ((df_seg["predicted_lgd"] > 0.0) & (df_seg["predicted_lgd"] < 1.0)).all()
            assert ((df_seg["predicted_cure_rate"] > 0.0) & (df_seg["predicted_cure_rate"] < 1.0)).all()


def test_validation_guards() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        ScenarioWeights(base=0.5, adverse=0.5, severe=0.2)
    with pytest.raises(ValueError, match="negative"):
        ScenarioWeights(base=-0.1, adverse=0.6, severe=0.5)
    with pytest.raises(ValueError, match="negative"):
        MacroStartingPoint(fed_funds_rate=-1.0)
    with pytest.raises(ValueError, match="Unknown scenario"):
        generate_macro_scenario("hyperinflation")  # type: ignore[arg-type]
