"""Macroeconomic scenario generator and statsmodels econometric satellite models.

Generates multi-quarter trajectories for interest rates (Fed Funds), unemployment,
and CPI inflation under Base, Adverse, and Severe scenarios with custom shock overrides.
Fits logit-transformed OLS satellite regressions via statsmodels to translate macro
paths into segment-level PD, LGD, and cure rate multipliers and logit shifts.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit, logit

from cecl_macro_stress_engine.data_generator import (
    VALID_SEGMENTS,
    SegmentName,
    _parse_quarter,
    _shift_quarter,
)

ScenarioName = Literal["base", "adverse", "severe"]
SatelliteTarget = Literal["pd", "lgd", "cure"]

VALID_SCENARIOS: tuple[ScenarioName, ...] = ("base", "adverse", "severe")
VALID_TARGETS: tuple[SatelliteTarget, ...] = ("pd", "lgd", "cure")

PD_FEATURES: tuple[str, ...] = (
    "unemployment_rate",
    "unemployment_change_yoy",
    "fed_funds_rate",
    "cpi_yoy",
)
LGD_FEATURES: tuple[str, ...] = (
    "unemployment_rate",
    "fed_funds_rate",
)
CURE_FEATURES: tuple[str, ...] = (
    "unemployment_rate",
    "cpi_yoy",
    "fed_funds_rate",
)

TARGET_FEATURES: dict[SatelliteTarget, tuple[str, ...]] = {
    "pd": PD_FEATURES,
    "lgd": LGD_FEATURES,
    "cure": CURE_FEATURES,
}

TARGET_COLUMN_MAP: dict[SatelliteTarget, str] = {
    "pd": "quarterly_default_rate",
    "lgd": "realized_lgd",
    "cure": "cure_rate",
}


@dataclass(frozen=True)
class MacroStartingPoint:
    """Initial macroeconomic state at the reporting date (t = 0), in percentage points."""

    fed_funds_rate: float = 4.25
    unemployment_rate: float = 4.10
    cpi_yoy: float = 2.40

    def __post_init__(self) -> None:
        if self.fed_funds_rate < 0.0:
            raise ValueError("fed_funds_rate cannot be negative.")
        if not (0.5 <= self.unemployment_rate <= 25.0):
            raise ValueError("unemployment_rate must be between 0.5 and 25.0 percentage points.")
        if not (-5.0 <= self.cpi_yoy <= 25.0):
            raise ValueError("cpi_yoy must be between -5.0 and 25.0 percentage points.")


@dataclass(frozen=True)
class MacroShockSpec:
    """Optional additive macro shock overlay with smooth ramp-up and mean reversion.

    Designed for sensitivity analysis and interactive CFO/Risk Manager sliders.
    """

    unemployment_shock_pp: float = 0.0
    fed_funds_shock_pp: float = 0.0
    cpi_shock_pp: float = 0.0
    peak_quarter: int = 4
    half_life_quarters: float = 6.0

    def __post_init__(self) -> None:
        if self.peak_quarter < 1:
            raise ValueError("peak_quarter must be >= 1.")
        if self.half_life_quarters <= 0.0:
            raise ValueError("half_life_quarters must be positive.")


@dataclass(frozen=True)
class ScenarioWeights:
    """Probability weights across Base, Adverse, and Severe macro scenarios."""

    base: float = 0.50
    adverse: float = 0.35
    severe: float = 0.15

    def __post_init__(self) -> None:
        weights = (self.base, self.adverse, self.severe)
        if any(w < 0.0 for w in weights):
            raise ValueError("Scenario weights cannot be negative.")
        total = sum(weights)
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"Scenario weights must sum to 1.0, got {total:.6f}.")

    def as_dict(self) -> dict[ScenarioName, float]:
        """Return scenario weights as a typed dictionary."""
        return {
            "base": self.base,
            "adverse": self.adverse,
            "severe": self.severe,
        }


def _impulse_profile(
    horizon_quarters: int,
    peak_quarter: int,
    half_life_quarters: float,
) -> np.ndarray:
    """Build a smooth hump-shaped macro impulse curve peaking at 1.0 on ``peak_quarter``."""
    t = np.arange(1, horizon_quarters + 1, dtype=float)
    ramp = np.sin(0.5 * np.pi * np.minimum(t, peak_quarter) / float(peak_quarter))
    decay = np.power(0.5, np.maximum(t - peak_quarter, 0.0) / float(half_life_quarters))
    return np.where(t <= peak_quarter, ramp, decay)


def _enrich_macro_features(
    df: pd.DataFrame,
    starting_point: MacroStartingPoint,
) -> pd.DataFrame:
    """Add derived macro velocity and real-rate features to a quarterly macro DataFrame."""
    enriched = df.copy()
    unemp = enriched["unemployment_rate"].to_numpy(dtype=float)
    ff = enriched["fed_funds_rate"].to_numpy(dtype=float)

    unemp_lag4 = np.empty_like(unemp)
    ff_lag4 = np.empty_like(ff)
    for i in range(len(unemp)):
        unemp_lag4[i] = unemp[i - 4] if i >= 4 else starting_point.unemployment_rate
        ff_lag4[i] = ff[i - 4] if i >= 4 else starting_point.fed_funds_rate

    enriched["unemployment_change_yoy"] = np.round(unemp - unemp_lag4, 4)
    enriched["fed_funds_change_yoy"] = np.round(ff - ff_lag4, 4)
    enriched["real_rate"] = np.round(
        enriched["fed_funds_rate"] - enriched["cpi_yoy"],
        4,
    )
    enriched["cpi_gap"] = np.round(enriched["cpi_yoy"] - 2.0, 4)
    return enriched


def generate_macro_scenario(
    scenario: ScenarioName = "base",
    horizon_quarters: int = 20,
    start_quarter: str = "2027Q1",
    starting_point: MacroStartingPoint | None = None,
    shock: MacroShockSpec | None = None,
) -> pd.DataFrame:
    """Generate a multi-quarter macroeconomic scenario trajectory.

    Args:
        scenario: One of ``"base"``, ``"adverse"``, or ``"severe"``.
        horizon_quarters: Number of forecast quarters (default 20 quarters / 5 years).
        start_quarter: First forecast quarter in ``YYYYQn`` format.
        starting_point: Optional starting macro conditions at t = 0.
        shock: Optional additive custom shock overlay applied on top of the scenario.

    Returns:
        DataFrame with quarterly macro drivers and derived stress features.
    """
    if scenario not in VALID_SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {VALID_SCENARIOS}.")
    if horizon_quarters < 1:
        raise ValueError("horizon_quarters must be >= 1.")
    _parse_quarter(start_quarter)

    start = starting_point or MacroStartingPoint()
    t = np.arange(1, horizon_quarters + 1, dtype=float)
    quarters = [_shift_quarter(start_quarter, i) for i in range(horizon_quarters)]

    # Smooth convergence path toward neutral long-run equilibrium.
    neutral_unemp = 4.20
    neutral_ff = 3.25
    neutral_cpi = 2.10
    conv = 1.0 - np.exp(-t / 6.0)

    base_unemp = start.unemployment_rate + (neutral_unemp - start.unemployment_rate) * conv
    base_ff = start.fed_funds_rate + (neutral_ff - start.fed_funds_rate) * conv
    base_cpi = start.cpi_yoy + (neutral_cpi - start.cpi_yoy) * conv

    if scenario == "base":
        unemp = base_unemp
        ff = base_ff
        cpi = base_cpi
    elif scenario == "adverse":
        # Moderate stagflationary downturn: unemployment +2.9 pp peak, sticky inflation,
        # higher-for-longer rates before easing.
        u_imp = _impulse_profile(horizon_quarters, peak_quarter=5, half_life_quarters=7.0)
        cpi_imp = _impulse_profile(horizon_quarters, peak_quarter=3, half_life_quarters=4.5)
        ff_tight = _impulse_profile(horizon_quarters, peak_quarter=3, half_life_quarters=4.0)
        ff_ease = _impulse_profile(horizon_quarters, peak_quarter=9, half_life_quarters=6.0)

        unemp = base_unemp + 2.90 * u_imp
        cpi = base_cpi + 1.85 * cpi_imp - 0.35 * _impulse_profile(
            horizon_quarters, peak_quarter=10, half_life_quarters=6.0
        )
        ff = base_ff + 1.50 * ff_tight - 1.15 * ff_ease
    else:  # severe
        # Severely adverse DFAST-style recession: unemployment +5.6 pp peak (~9.8%),
        # sharp initial inflation & rate spike followed by deep recessionary disinflation
        # and emergency rate cuts.
        u_imp = _impulse_profile(horizon_quarters, peak_quarter=6, half_life_quarters=8.0)
        cpi_spike = _impulse_profile(horizon_quarters, peak_quarter=2, half_life_quarters=3.0)
        cpi_slump = _impulse_profile(horizon_quarters, peak_quarter=8, half_life_quarters=6.0)
        ff_spike = _impulse_profile(horizon_quarters, peak_quarter=2, half_life_quarters=2.5)
        ff_cut = _impulse_profile(horizon_quarters, peak_quarter=7, half_life_quarters=7.5)

        unemp = base_unemp + 5.60 * u_imp
        cpi = base_cpi + 2.60 * cpi_spike - 1.40 * cpi_slump
        ff = base_ff + 2.25 * ff_spike - 2.60 * ff_cut

    if shock is not None:
        custom_imp = _impulse_profile(
            horizon_quarters,
            peak_quarter=shock.peak_quarter,
            half_life_quarters=shock.half_life_quarters,
        )
        unemp = unemp + shock.unemployment_shock_pp * custom_imp
        ff = ff + shock.fed_funds_shock_pp * custom_imp
        cpi = cpi + shock.cpi_shock_pp * custom_imp

    df = pd.DataFrame(
        {
            "quarter_index": np.arange(1, horizon_quarters + 1, dtype=int),
            "quarter": quarters,
            "scenario": scenario,
            "fed_funds_rate": np.round(np.clip(ff, 0.10, 18.0), 4),
            "unemployment_rate": np.round(np.clip(unemp, 2.50, 18.0), 4),
            "cpi_yoy": np.round(np.clip(cpi, -2.00, 15.0), 4),
        }
    )
    return _enrich_macro_features(df, start)


def generate_all_scenarios(
    horizon_quarters: int = 20,
    start_quarter: str = "2027Q1",
    starting_point: MacroStartingPoint | None = None,
    custom_shocks: dict[ScenarioName, MacroShockSpec] | None = None,
) -> dict[ScenarioName, pd.DataFrame]:
    """Generate Base, Adverse, and Severe scenario DataFrames as a dictionary."""
    shocks = custom_shocks or {}
    return {
        name: generate_macro_scenario(
            scenario=name,
            horizon_quarters=horizon_quarters,
            start_quarter=start_quarter,
            starting_point=starting_point,
            shock=shocks.get(name),
        )
        for name in VALID_SCENARIOS
    }


def generate_historical_macro_panel(
    n_quarters: int = 60,
    end_quarter: str = "2026Q4",
    seed: int = 123,
) -> pd.DataFrame:
    """Generate a realistic historical macro-credit panel for satellite model calibration.

    Spans ``n_quarters`` across multiple credit cycles (expansion, severe recession,
    inflationary rate-hike cycle, and normalization) for all portfolio segments.
    """
    if n_quarters < 20:
        raise ValueError("n_quarters must be >= 20 for stable econometric estimation.")
    _parse_quarter(end_quarter)

    rng = np.random.default_rng(seed)
    t = np.arange(n_quarters, dtype=float)
    quarters = [_shift_quarter(end_quarter, -(n_quarters - 1 - i)) for i in range(n_quarters)]

    # Construct multi-cycle historical macroeconomic paths with AR(1) innovations.
    cycle_1 = np.exp(-0.5 * np.square((t - n_quarters * 0.30) / 4.2))
    cycle_2 = np.exp(-0.5 * np.square((t - n_quarters * 0.72) / 5.0))
    inflation_wave = np.exp(-0.5 * np.square((t - n_quarters * 0.65) / 4.5))

    ar_u = np.zeros(n_quarters)
    ar_ff = np.zeros(n_quarters)
    ar_cpi = np.zeros(n_quarters)
    for i in range(1, n_quarters):
        ar_u[i] = 0.65 * ar_u[i - 1] + rng.normal(0.0, 0.22)
        ar_ff[i] = 0.70 * ar_ff[i - 1] + rng.normal(0.0, 0.25)
        ar_cpi[i] = 0.60 * ar_cpi[i - 1] + rng.normal(0.0, 0.28)

    unemployment = np.clip(4.2 + 4.8 * cycle_1 + 2.3 * cycle_2 + ar_u, 3.0, 12.5)
    cpi = np.clip(2.1 - 0.9 * cycle_1 + 4.4 * inflation_wave + ar_cpi, 0.2, 9.5)
    fed_funds = np.clip(
        2.6 - 1.8 * cycle_1 + 3.2 * np.roll(inflation_wave, 2) + ar_ff,
        0.15,
        8.5,
    )

    macro_df = pd.DataFrame(
        {
            "quarter_index": np.arange(1, n_quarters + 1, dtype=int),
            "quarter": quarters,
            "fed_funds_rate": np.round(fed_funds, 4),
            "unemployment_rate": np.round(unemployment, 4),
            "cpi_yoy": np.round(cpi, 4),
        }
    )
    macro_df = _enrich_macro_features(
        macro_df,
        MacroStartingPoint(
            fed_funds_rate=float(fed_funds[0]),
            unemployment_rate=float(unemployment[0]),
            cpi_yoy=float(cpi[0]),
        ),
    )

    # Structural logit-scale parameters calibrated by segment for PD, LGD, and Cure.
    # Economically intuitive signs:
    # - PD increases with unemployment, unemployment velocity, rates, and inflation squeeze.
    # - LGD increases with unemployment and higher funding/discount rates.
    # - Stage 2->1 cure rate decreases with unemployment, inflation, and rate burden.
    segment_dgp: dict[SegmentName, dict[str, dict[str, float]]] = {
        "consumer_unsecured": {
            "pd": {
                "const": -5.95,
                "unemployment_rate": 0.23,
                "unemployment_change_yoy": 0.14,
                "fed_funds_rate": 0.06,
                "cpi_yoy": 0.09,
                "sigma": 0.09,
            },
            "lgd": {
                "const": 0.55,
                "unemployment_rate": 0.085,
                "fed_funds_rate": 0.030,
                "sigma": 0.05,
            },
            "cure": {
                "const": -0.35,
                "unemployment_rate": -0.20,
                "cpi_yoy": -0.08,
                "fed_funds_rate": -0.05,
                "sigma": 0.08,
            },
        },
        "auto": {
            "pd": {
                "const": -6.30,
                "unemployment_rate": 0.20,
                "unemployment_change_yoy": 0.12,
                "fed_funds_rate": 0.08,
                "cpi_yoy": 0.05,
                "sigma": 0.09,
            },
            "lgd": {
                "const": -0.82,
                "unemployment_rate": 0.11,
                "fed_funds_rate": 0.045,
                "sigma": 0.06,
            },
            "cure": {
                "const": -0.15,
                "unemployment_rate": -0.18,
                "cpi_yoy": -0.05,
                "fed_funds_rate": -0.06,
                "sigma": 0.08,
            },
        },
        "sme_commercial": {
            "pd": {
                "const": -6.15,
                "unemployment_rate": 0.18,
                "unemployment_change_yoy": 0.16,
                "fed_funds_rate": 0.13,
                "cpi_yoy": 0.06,
                "sigma": 0.10,
            },
            "lgd": {
                "const": -0.75,
                "unemployment_rate": 0.10,
                "fed_funds_rate": 0.065,
                "sigma": 0.06,
            },
            "cure": {
                "const": -0.45,
                "unemployment_rate": -0.16,
                "cpi_yoy": -0.06,
                "fed_funds_rate": -0.09,
                "sigma": 0.08,
            },
        },
    }

    rows: list[pd.DataFrame] = []
    for seg in VALID_SEGMENTS:
        seg_df = macro_df.copy()
        seg_df["segment"] = seg

        for target, col_name in TARGET_COLUMN_MAP.items():
            spec = segment_dgp[seg][target]
            linpred = np.full(n_quarters, spec["const"], dtype=float)
            for feat in TARGET_FEATURES[target]:
                linpred = linpred + spec[feat] * seg_df[feat].to_numpy(dtype=float)
            noisy_logit = linpred + rng.normal(0.0, spec["sigma"], n_quarters)
            seg_df[col_name] = np.round(np.clip(expit(noisy_logit), 1e-5, 0.9999), 6)

        rows.append(seg_df)

    return pd.concat(rows, ignore_index=True)


@dataclass
class SatelliteModelResult:
    """Fitted statsmodels logit-OLS satellite model for a single segment and risk target."""

    segment: SegmentName
    target: SatelliteTarget
    feature_names: tuple[str, ...]
    baseline_rate: float
    baseline_logit: float
    model: sm.regression.linear_model.RegressionResultsWrapper
    r_squared: float = field(init=False)
    adj_r_squared: float = field(init=False)
    aic: float = field(init=False)
    n_obs: int = field(init=False)

    def __post_init__(self) -> None:
        self.r_squared = float(self.model.rsquared)
        self.adj_r_squared = float(self.model.rsquared_adj)
        self.aic = float(self.model.aic)
        self.n_obs = int(self.model.nobs)

    def _design_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [f for f in self.feature_names if f not in df.columns]
        if missing:
            raise KeyError(f"Scenario DataFrame missing required features: {missing}")
        x = df.loc[:, list(self.feature_names)].astype(float)
        return sm.add_constant(x, has_constant="add")

    def predict_logit(self, scenario_df: pd.DataFrame) -> np.ndarray:
        """Predict logit-scale risk parameter under the supplied macro scenario."""
        x = self._design_matrix(scenario_df)
        return np.asarray(self.model.predict(x), dtype=float)

    def predict_rate(self, scenario_df: pd.DataFrame) -> np.ndarray:
        """Predict bounded (0, 1) rate (quarterly PD, LGD, or cure rate)."""
        return np.asarray(expit(self.predict_logit(scenario_df)), dtype=float)

    def predict_multiplier(
        self,
        scenario_df: pd.DataFrame,
        baseline_rate: float | None = None,
    ) -> np.ndarray:
        """Predict multiplicative stress factor relative to baseline rate."""
        ref = self.baseline_rate if baseline_rate is None else baseline_rate
        if ref <= 0.0:
            raise ValueError("baseline_rate must be positive.")
        return self.predict_rate(scenario_df) / ref

    def predict_logit_shift(self, scenario_df: pd.DataFrame) -> np.ndarray:
        """Predict additive log-odds shock relative to neutral baseline macro state."""
        return self.predict_logit(scenario_df) - self.baseline_logit

    def coefficients_table(self) -> pd.DataFrame:
        """Return parameter estimates, standard errors, t-stats, and p-values."""
        return pd.DataFrame(
            {
                "feature": self.model.params.index,
                "coef": self.model.params.values,
                "std_err": self.model.bse.values,
                "t_stat": self.model.tvalues.values,
                "p_value": self.model.pvalues.values,
            }
        )


class MacroSatelliteSuite:
    """Collection of fitted econometric satellite models across segments and risk targets."""

    def __init__(
        self,
        models: dict[tuple[SegmentName, SatelliteTarget], SatelliteModelResult],
        neutral_macro: MacroStartingPoint,
    ) -> None:
        self.models = models
        self.neutral_macro = neutral_macro

    @classmethod
    def fit(
        cls,
        historical_df: pd.DataFrame | None = None,
        neutral_macro: MacroStartingPoint | None = None,
        seed: int = 123,
    ) -> MacroSatelliteSuite:
        """Fit logit-OLS satellite models for PD, LGD, and cure rates across all segments.

        Args:
            historical_df: Optional historical macro-credit DataFrame. If ``None``,
                generates a calibrated synthetic historical panel.
            neutral_macro: Macro reference point used to define baseline rates and zero shift.
            seed: Random seed used only when generating the default historical panel.

        Returns:
            A fitted ``MacroSatelliteSuite``.
        """
        panel = (
            generate_historical_macro_panel(seed=seed)
            if historical_df is None
            else historical_df.copy()
        )
        ref_macro = neutral_macro or MacroStartingPoint(
            fed_funds_rate=3.25,
            unemployment_rate=4.20,
            cpi_yoy=2.10,
        )
        ref_row = pd.DataFrame(
            [
                {
                    "fed_funds_rate": ref_macro.fed_funds_rate,
                    "unemployment_rate": ref_macro.unemployment_rate,
                    "cpi_yoy": ref_macro.cpi_yoy,
                    "unemployment_change_yoy": 0.0,
                    "fed_funds_change_yoy": 0.0,
                    "real_rate": ref_macro.fed_funds_rate - ref_macro.cpi_yoy,
                    "cpi_gap": ref_macro.cpi_yoy - 2.0,
                }
            ]
        )

        fitted: dict[tuple[SegmentName, SatelliteTarget], SatelliteModelResult] = {}
        for seg in VALID_SEGMENTS:
            seg_data = panel.loc[panel["segment"] == seg].copy()
            if seg_data.empty:
                raise ValueError(f"Historical panel contains no observations for segment '{seg}'.")

            for target in VALID_TARGETS:
                features = TARGET_FEATURES[target]
                target_col = TARGET_COLUMN_MAP[target]
                if target_col not in seg_data.columns:
                    raise KeyError(f"Historical panel missing target column '{target_col}'.")

                y_raw = np.clip(seg_data[target_col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
                y_logit = logit(y_raw)
                x = sm.add_constant(
                    seg_data.loc[:, list(features)].astype(float),
                    has_constant="add",
                )
                ols_res = sm.OLS(y_logit, x).fit()

                ref_x = sm.add_constant(
                    ref_row.loc[:, list(features)].astype(float),
                    has_constant="add",
                )
                baseline_logit = float(ols_res.predict(ref_x).iloc[0])
                baseline_rate = float(expit(baseline_logit))

                fitted[(seg, target)] = SatelliteModelResult(
                    segment=seg,
                    target=target,
                    feature_names=features,
                    baseline_rate=baseline_rate,
                    baseline_logit=baseline_logit,
                    model=ols_res,
                )

        return cls(models=fitted, neutral_macro=ref_macro)

    def get_model(
        self,
        segment: SegmentName,
        target: SatelliteTarget,
    ) -> SatelliteModelResult:
        """Retrieve a fitted satellite model by segment and target."""
        return self.models[(segment, target)]

    def project_scenario(
        self,
        scenario_df: pd.DataFrame,
        segments: Iterable[SegmentName] | None = None,
    ) -> pd.DataFrame:
        """Project PD, LGD, and cure rates, multipliers, and logit shifts for a scenario."""
        target_segments = tuple(segments) if segments is not None else VALID_SEGMENTS
        frames: list[pd.DataFrame] = []

        for seg in target_segments:
            pd_mod = self.get_model(seg, "pd")
            lgd_mod = self.get_model(seg, "lgd")
            cure_mod = self.get_model(seg, "cure")

            out = scenario_df.copy()
            out["segment"] = seg
            out["predicted_quarterly_pd"] = np.round(pd_mod.predict_rate(scenario_df), 6)
            out["pd_multiplier"] = np.round(pd_mod.predict_multiplier(scenario_df), 4)
            out["pd_logit_shift"] = np.round(pd_mod.predict_logit_shift(scenario_df), 4)

            out["predicted_lgd"] = np.round(lgd_mod.predict_rate(scenario_df), 6)
            out["lgd_multiplier"] = np.round(lgd_mod.predict_multiplier(scenario_df), 4)
            out["lgd_logit_shift"] = np.round(lgd_mod.predict_logit_shift(scenario_df), 4)

            out["predicted_cure_rate"] = np.round(cure_mod.predict_rate(scenario_df), 6)
            out["cure_multiplier"] = np.round(cure_mod.predict_multiplier(scenario_df), 4)
            out["cure_logit_shift"] = np.round(cure_mod.predict_logit_shift(scenario_df), 4)
            frames.append(out)

        return pd.concat(frames, ignore_index=True)

    def diagnostics_summary(self) -> pd.DataFrame:
        """Return model fit and governance diagnostics across all segment satellite models."""
        records: list[dict[str, object]] = []
        for (seg, target), res in self.models.items():
            records.append(
                {
                    "segment": seg,
                    "target": target,
                    "n_obs": res.n_obs,
                    "r_squared": round(res.r_squared, 4),
                    "adj_r_squared": round(res.adj_r_squared, 4),
                    "aic": round(res.aic, 2),
                    "baseline_rate": round(res.baseline_rate, 6),
                    "unemployment_coef": round(
                        float(res.model.params.get("unemployment_rate", np.nan)), 4
                    ),
                    "unemployment_pval": round(
                        float(res.model.pvalues.get("unemployment_rate", np.nan)), 6
                    ),
                }
            )
        return pd.DataFrame(records)
