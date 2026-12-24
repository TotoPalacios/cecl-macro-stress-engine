"""model validation, out-of-time holdout backtesting & tornado sensitivity suite.

provides quantitative model risk management (MRM) validation diagnostics inspired by
foundational supervisory principles (originally articulated in SR 11-7 and succeeded by
interagency SR 26-2 on April 17, 2026). these diagnostics support technical outcomes
analysis and sensitivity testing and do not constitute formal regulatory compliance:
- chronological out-of-time (OOT) holdout backtesting (44q train / 16q holdout) of
  statsmodels logit-OLS satellite regressions.
- full-sample (60q) econometric residual & collinearity diagnostics (Durbin-Watson, VIF,
  Jarque-Bera, Breusch-Pagan) paired with configurable RAG thresholds (PASS / WATCH / FAIL).
- one-at-a-time (OAT) tornado sensitivity analysis for probability-weighted CECL ECL and
  severe trough CET1 capital ratio across macro, credit, behavioral, and funding shocks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit, logit
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from cecl_macro_stress_engine.credit_models import CreditModelConfig
from cecl_macro_stress_engine.data_generator import VALID_SEGMENTS, SegmentName
from cecl_macro_stress_engine.macro_scenarios import (
    TARGET_COLUMN_MAP,
    TARGET_FEATURES,
    VALID_SCENARIOS,
    VALID_TARGETS,
    MacroSatelliteSuite,
    MacroShockSpec,
    ScenarioName,
    ScenarioWeights,
    generate_all_scenarios,
    generate_historical_macro_panel,
)
from cecl_macro_stress_engine.pnl_rollforward import PnLConfig, PnLRollForwardEngine

RAGStatus = Literal["PASS", "WATCH", "FAIL"]


@dataclass(frozen=True)
class ValidationConfig:
    """configurable diagnostic thresholds and chronological OOT split settings."""

    oot_quarters: int = 16
    dw_pass_range: tuple[float, float] = (1.35, 2.65)
    dw_watch_range: tuple[float, float] = (1.05, 2.95)
    vif_pass_max: float = 5.0
    vif_watch_max: float = 10.0
    jb_pass_pval: float = 0.05
    jb_watch_pval: float = 0.01
    bp_pass_pval: float = 0.05
    bp_watch_pval: float = 0.01
    oot_mape_pass_max_pct: float = 20.0
    oot_mape_watch_max_pct: float = 35.0
    oot_rmse_ratio_pass_max: float = 2.2
    oot_rmse_ratio_watch_max: float = 3.2

    def __post_init__(self) -> None:
        if self.oot_quarters < 4:
            raise ValueError("oot_quarters must be >= 4 for meaningful OOT evaluation.")
        if not (0.0 < self.vif_pass_max <= self.vif_watch_max):
            raise ValueError("vif_pass_max must be positive and <= vif_watch_max.")


@dataclass(frozen=True)
class ModelValidationResult:
    """complete MRM validation scorecard, OOT backtest series, VIFs, and tornado tables."""

    scorecard: pd.DataFrame
    backtest_series: pd.DataFrame
    vif_table: pd.DataFrame
    cecl_tornado: pd.DataFrame
    cet1_tornado: pd.DataFrame
    config: ValidationConfig


def _rate_metrics(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float]:
    """compute RMSE, MAE, and MAPE (%) on bounded credit risk rates."""
    err = predicted - actual
    rmse = float(np.sqrt(np.mean(np.square(err))))
    mae = float(np.mean(np.abs(err)))
    denom = np.maximum(np.abs(actual), 1e-6)
    mape_pct = float(np.mean(np.abs(err) / denom) * 100.0)
    return rmse, mae, mape_pct


def _directional_accuracy_pct(actual: np.ndarray, predicted: np.ndarray) -> float:
    """compute percentage of quarter-over-quarter directional moves correctly predicted."""
    if len(actual) < 2:
        return 100.0
    d_act = np.diff(actual)
    d_pred = np.diff(predicted)
    matches = (d_act * d_pred) > 0.0
    flat_matches = (np.abs(d_act) < 1e-9) & (np.abs(d_pred) < 1e-9)
    return float(np.mean(matches | flat_matches) * 100.0)


def _evaluate_rag(
    dw_stat: float,
    max_vif: float,
    jb_pval: float,
    bp_pval: float,
    oot_mape_pct: float,
    rmse_ratio: float,
    cfg: ValidationConfig,
) -> tuple[RAGStatus, str]:
    """assign a configurable MRM RAG diagnostic status and concise rationale."""
    fail_reasons: list[str] = []
    watch_reasons: list[str] = []

    if not (cfg.dw_watch_range[0] <= dw_stat <= cfg.dw_watch_range[1]):
        fail_reasons.append(f"DW={dw_stat:.2f} autocorrelation")
    elif not (cfg.dw_pass_range[0] <= dw_stat <= cfg.dw_pass_range[1]):
        watch_reasons.append(f"DW={dw_stat:.2f} mild autocorr.")

    if max_vif > cfg.vif_watch_max:
        fail_reasons.append(f"VIF={max_vif:.2f} severe collinearity")
    elif max_vif > cfg.vif_pass_max:
        watch_reasons.append(f"VIF={max_vif:.2f} moderate collinearity")

    if jb_pval < cfg.jb_watch_pval:
        fail_reasons.append(f"JB p={jb_pval:.3f} non-normal")
    elif jb_pval < cfg.jb_pass_pval:
        watch_reasons.append(f"JB p={jb_pval:.3f} tail skew")

    if bp_pval < cfg.bp_watch_pval:
        fail_reasons.append(f"BP p={bp_pval:.3f} heterosked.")
    elif bp_pval < cfg.bp_pass_pval:
        watch_reasons.append(f"BP p={bp_pval:.3f} mild heterosked.")

    if oot_mape_pct > cfg.oot_mape_watch_max_pct:
        fail_reasons.append(f"OOT MAPE={oot_mape_pct:.1f}%")
    elif oot_mape_pct > cfg.oot_mape_pass_max_pct:
        watch_reasons.append(f"OOT MAPE={oot_mape_pct:.1f}%")

    if rmse_ratio > cfg.oot_rmse_ratio_watch_max:
        fail_reasons.append(f"OOT/IS RMSE={rmse_ratio:.2f}x")
    elif rmse_ratio > cfg.oot_rmse_ratio_pass_max:
        watch_reasons.append(f"OOT/IS RMSE={rmse_ratio:.2f}x")

    if fail_reasons:
        return "FAIL", "; ".join(fail_reasons + watch_reasons)
    if watch_reasons:
        return "WATCH", "; ".join(watch_reasons)
    return "PASS", "All econometric and OOT stability checks within configured thresholds"


def compute_macro_vif_table(
    historical_df: pd.DataFrame,
    features: tuple[str, ...] = ("unemployment_rate", "fed_funds_rate", "cpi_yoy"),
    config: ValidationConfig | None = None,
) -> pd.DataFrame:
    """compute variance inflation factors (VIF) across core macroeconomic predictors."""
    cfg = config or ValidationConfig()
    macro_unique = (
        historical_df.loc[:, ["quarter_index", *features]]
        .drop_duplicates(subset=["quarter_index"])
        .sort_values("quarter_index")
    )
    x_df = sm.add_constant(macro_unique.loc[:, list(features)].astype(float), has_constant="add")
    x_mat = x_df.to_numpy(dtype=float)

    rows: list[dict[str, object]] = []
    for idx, feat in enumerate(features, start=1):
        vif_val = float(variance_inflation_factor(x_mat, idx))
        if vif_val > cfg.vif_watch_max:
            status: RAGStatus = "FAIL"
        elif vif_val > cfg.vif_pass_max:
            status = "WATCH"
        else:
            status = "PASS"
        rows.append(
            {
                "feature": feat,
                "vif": round(vif_val, 3),
                "rag_status": status,
            }
        )
    return pd.DataFrame(rows)


def run_oot_backtest_and_diagnostics(
    historical_df: pd.DataFrame | None = None,
    config: ValidationConfig | None = None,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """run chronological OOT holdout backtesting and full-sample residual diagnostics.

    fits each satellite model strictly on the training window (default 44q) to compute
    out-of-time accuracy metrics on the holdout window (default 16q), and computes
    Durbin-Watson, VIF, Jarque-Bera, and Breusch-Pagan diagnostics on the full-sample
    deployed OLS specification.

    args:
        historical_df: historical macro-credit panel. defaults to calibrated 60-quarter panel.
        config: optional ``ValidationConfig`` specifying OOT holdout length and RAG thresholds.
        seed: random seed when generating the default historical panel.

    returns:
        Tuple of ``(scorecard_df, backtest_series_df, macro_vif_df)``.
    """
    cfg = config or ValidationConfig()
    panel = (
        generate_historical_macro_panel(n_quarters=60, seed=seed)
        if historical_df is None
        else historical_df.copy()
    )

    unique_q = sorted(panel["quarter_index"].unique())
    if len(unique_q) <= cfg.oot_quarters + 12:
        raise ValueError(
            f"Historical panel has {len(unique_q)} quarters; need > {cfg.oot_quarters + 12} "
            "for training plus OOT holdout."
        )
    split_cutoff = unique_q[-cfg.oot_quarters]

    macro_vif_df = compute_macro_vif_table(panel, config=cfg)

    score_rows: list[dict[str, object]] = []
    series_frames: list[pd.DataFrame] = []

    for seg in VALID_SEGMENTS:
        seg_df = panel.loc[panel["segment"] == seg].sort_values("quarter_index").copy()
        train_df = seg_df.loc[seg_df["quarter_index"] < split_cutoff]
        oot_df = seg_df.loc[seg_df["quarter_index"] >= split_cutoff]

        for target in VALID_TARGETS:
            features = TARGET_FEATURES[target]
            target_col = TARGET_COLUMN_MAP[target]

            # 1. fit strictly on in-sample training window (zero OOT leakage).
            y_train = np.clip(train_df[target_col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
            x_train = sm.add_constant(
                train_df.loc[:, list(features)].astype(float),
                has_constant="add",
            )
            train_ols = sm.OLS(logit(y_train), x_train).fit()

            # 2. evaluate in-sample and OOT predictions on rate scale.
            x_oot = sm.add_constant(
                oot_df.loc[:, list(features)].astype(float),
                has_constant="add",
            )
            y_oot = np.clip(oot_df[target_col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)

            pred_train = np.asarray(expit(train_ols.predict(x_train)), dtype=float)
            pred_oot = np.asarray(expit(train_ols.predict(x_oot)), dtype=float)

            is_rmse, is_mae, is_mape = _rate_metrics(y_train, pred_train)
            oot_rmse, oot_mae, oot_mape = _rate_metrics(y_oot, pred_oot)
            oot_dir_acc = _directional_accuracy_pct(y_oot, pred_oot)
            rmse_ratio = oot_rmse / max(is_rmse, 1e-9)

            # 3. full-sample econometric & residual diagnostics (Durbin-Watson, VIF, JB, BP).
            y_full = np.clip(seg_df[target_col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
            x_full = sm.add_constant(
                seg_df.loc[:, list(features)].astype(float),
                has_constant="add",
            )
            full_ols = sm.OLS(logit(y_full), x_full).fit()
            resid = np.asarray(full_ols.resid, dtype=float)

            dw_stat = float(durbin_watson(resid))
            jb_stat, jb_pval, _, _ = jarque_bera(resid)
            _, bp_pval, _, _ = het_breuschpagan(resid, full_ols.model.exog)

            exog_mat = np.asarray(full_ols.model.exog, dtype=float)
            model_vifs = [
                float(variance_inflation_factor(exog_mat, i))
                for i in range(1, exog_mat.shape[1])
            ]
            max_vif = max(model_vifs) if model_vifs else 1.0

            rag_status, notes = _evaluate_rag(
                dw_stat=dw_stat,
                max_vif=max_vif,
                jb_pval=float(jb_pval),
                bp_pval=float(bp_pval),
                oot_mape_pct=oot_mape,
                rmse_ratio=rmse_ratio,
                cfg=cfg,
            )

            score_rows.append(
                {
                    "segment": seg,
                    "target": target,
                    "n_train": len(train_df),
                    "n_oot": len(oot_df),
                    "train_r_squared": round(float(train_ols.rsquared), 4),
                    "is_rmse": round(is_rmse, 6),
                    "oot_rmse": round(oot_rmse, 6),
                    "oot_is_rmse_ratio": round(rmse_ratio, 3),
                    "is_mae": round(is_mae, 6),
                    "oot_mae": round(oot_mae, 6),
                    "is_mape_pct": round(is_mape, 2),
                    "oot_mape_pct": round(oot_mape, 2),
                    "oot_directional_acc_pct": round(oot_dir_acc, 1),
                    "durbin_watson": round(dw_stat, 3),
                    "max_vif": round(max_vif, 3),
                    "jb_stat": round(float(jb_stat), 3),
                    "jb_pvalue": round(float(jb_pval), 4),
                    "bp_pvalue": round(float(bp_pval), 4),
                    "rag_status": rag_status,
                    "governance_notes": notes,
                }
            )

            # 4. assemble actual vs. predicted time series for charting.
            ts_actual = np.concatenate([y_train, y_oot])
            ts_pred = np.concatenate([pred_train, pred_oot])
            ts_split = ["in_sample"] * len(train_df) + ["out_of_time"] * len(oot_df)
            series_frames.append(
                pd.DataFrame(
                    {
                        "segment": seg,
                        "target": target,
                        "quarter_index": seg_df["quarter_index"].to_numpy(dtype=int),
                        "quarter": seg_df["quarter"].to_numpy(),
                        "split": ts_split,
                        "actual": np.round(ts_actual, 6),
                        "predicted": np.round(ts_pred, 6),
                        "residual": np.round(ts_actual - ts_pred, 6),
                        "unemployment_rate": seg_df["unemployment_rate"].to_numpy(dtype=float),
                        "fed_funds_rate": seg_df["fed_funds_rate"].to_numpy(dtype=float),
                        "cpi_yoy": seg_df["cpi_yoy"].to_numpy(dtype=float),
                    }
                )
            )

    return pd.DataFrame(score_rows), pd.concat(series_frames, ignore_index=True), macro_vif_df


def _apply_macro_overlay(
    base_scenarios: dict[ScenarioName, pd.DataFrame],
    shock: MacroShockSpec,
) -> dict[ScenarioName, pd.DataFrame]:
    """overlay an additive MacroShockSpec cleanly on top of existing scenario DataFrames."""
    shocked: dict[ScenarioName, pd.DataFrame] = {}
    for name, df in base_scenarios.items():
        horizon = len(df)
        t = np.arange(1, horizon + 1, dtype=float)
        ramp = np.sin(0.5 * np.pi * np.minimum(t, shock.peak_quarter) / float(shock.peak_quarter))
        decay = np.power(
            0.5, np.maximum(t - shock.peak_quarter, 0.0) / float(shock.half_life_quarters)
        )
        imp = np.where(t <= shock.peak_quarter, ramp, decay)

        out = df.copy()
        orig_u = out["unemployment_rate"].to_numpy(dtype=float)
        orig_ff = out["fed_funds_rate"].to_numpy(dtype=float)
        orig_cpi = out["cpi_yoy"].to_numpy(dtype=float)

        new_u = np.round(np.clip(orig_u + shock.unemployment_shock_pp * imp, 2.50, 18.0), 4)
        new_ff = np.round(np.clip(orig_ff + shock.fed_funds_shock_pp * imp, 0.10, 18.0), 4)
        new_cpi = np.round(np.clip(orig_cpi + shock.cpi_shock_pp * imp, -2.00, 15.0), 4)

        du = new_u - orig_u
        dff = new_ff - orig_ff
        du_lag4 = np.concatenate([np.zeros(min(4, horizon)), du[:-4]]) if horizon > 4 else np.zeros(horizon)
        dff_lag4 = (
            np.concatenate([np.zeros(min(4, horizon)), dff[:-4]])
            if horizon > 4
            else np.zeros(horizon)
        )

        out["unemployment_rate"] = new_u
        out["fed_funds_rate"] = new_ff
        out["cpi_yoy"] = new_cpi
        out["unemployment_change_yoy"] = np.round(
            out["unemployment_change_yoy"].to_numpy(dtype=float) + (du - du_lag4), 4
        )
        out["fed_funds_change_yoy"] = np.round(
            out["fed_funds_change_yoy"].to_numpy(dtype=float) + (dff - dff_lag4), 4
        )
        out["real_rate"] = np.round(new_ff - new_cpi, 4)
        out["cpi_gap"] = np.round(new_cpi - 2.0, 4)
        shocked[name] = out
    return shocked


def run_tornado_sensitivity(
    loans_df: pd.DataFrame,
    satellite_suite: MacroSatelliteSuite | None = None,
    scenarios: dict[ScenarioName, pd.DataFrame] | None = None,
    credit_config: CreditModelConfig | None = None,
    pnl_config: PnLConfig | None = None,
    weights: ScenarioWeights | None = None,
    horizon_quarters: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """run one-at-a-time (OAT) tornado sensitivity on weighted CECL ECL and severe trough CET1.

    evaluates 6 standardized +/- shocks around baseline assumptions:
    1. peak unemployment rate (+/- 150 bps)
    2. Fed Funds policy rate (+/- 150 bps)
    3. CPI inflation (+/- 150 bps)
    4. downturn LGD haircut (+/- 10 percentage points)
    5. prepayment speed / CPR (+/- 5 percentage points)
    6. deposit repricing beta (+/- 15 percentage points)

    returns:
        Tuple of ``(cecl_ecl_tornado_df, severe_cet1_tornado_df)``, each sorted descending
        by total ``swing``.
    """
    suite = satellite_suite or MacroSatelliteSuite.fit(seed=123)
    c_cfg = credit_config or CreditModelConfig()
    p_cfg = pnl_config or PnLConfig()
    w = weights or ScenarioWeights()
    base_scens = (
        generate_all_scenarios(horizon_quarters=horizon_quarters)
        if scenarios is None
        else scenarios
    )
    missing = set(VALID_SCENARIOS) - set(base_scens.keys())
    if missing:
        raise ValueError(f"scenarios missing required keys: {sorted(missing)}")

    def _eval(
        l_df: pd.DataFrame,
        scens: dict[ScenarioName, pd.DataFrame],
        cc: CreditModelConfig,
        pc: PnLConfig,
    ) -> tuple[float, float]:
        eng = PnLRollForwardEngine(
            satellite_suite=suite,
            credit_config=cc,
            pnl_config=pc,
            weights=w,
        )
        res = eng.run(l_df, scenarios=scens, horizon_quarters=horizon_quarters, weights=w)
        acl_s = res.acl_engine_result.scenario_summary.set_index("scenario")
        exec_s = res.executive_summary.set_index("scenario")
        w_cecl_m = float(acl_s.loc["weighted", "cecl_ecl"]) / 1e6
        sev_cet1 = float(exec_s.loc["severe", "trough_cet1_cecl_pct"])
        return w_cecl_m, sev_cet1

    base_cecl_m, base_cet1 = _eval(loans_df, base_scens, c_cfg, p_cfg)
    total_bal_m = float(loans_df["current_balance"].sum()) / 1e6

    # define standardized (driver, low_label, high_label, low_eval, high_eval) specifications.
    def _shift_lgd(delta: float) -> pd.DataFrame:
        mod = loans_df.copy()
        mod["base_lgd"] = np.clip(mod["base_lgd"].to_numpy(dtype=float) + delta, 0.05, 0.95)
        return mod

    def _shift_cpr(delta: float) -> CreditModelConfig:
        new_cpr: dict[SegmentName, float] = {
            seg: float(np.clip(val + delta, 0.01, 0.45))
            for seg, val in c_cfg.base_cpr_by_segment.items()
        }
        return replace(c_cfg, base_cpr_by_segment=new_cpr)

    def _shift_beta(delta: float) -> PnLConfig:
        return replace(p_cfg, deposit_beta=float(np.clip(p_cfg.deposit_beta + delta, 0.05, 1.00)))

    shock_specs = [
        (
            "Peak Unemployment Rate",
            "-150 bps",
            "+150 bps",
            lambda: _eval(
                loans_df,
                _apply_macro_overlay(base_scens, MacroShockSpec(unemployment_shock_pp=-1.50)),
                c_cfg,
                p_cfg,
            ),
            lambda: _eval(
                loans_df,
                _apply_macro_overlay(base_scens, MacroShockSpec(unemployment_shock_pp=+1.50)),
                c_cfg,
                p_cfg,
            ),
        ),
        (
            "Fed Funds Policy Rate",
            "-150 bps",
            "+150 bps",
            lambda: _eval(
                loans_df,
                _apply_macro_overlay(base_scens, MacroShockSpec(fed_funds_shock_pp=-1.50)),
                c_cfg,
                p_cfg,
            ),
            lambda: _eval(
                loans_df,
                _apply_macro_overlay(base_scens, MacroShockSpec(fed_funds_shock_pp=+1.50)),
                c_cfg,
                p_cfg,
            ),
        ),
        (
            "CPI Inflation",
            "-150 bps",
            "+150 bps",
            lambda: _eval(
                loans_df,
                _apply_macro_overlay(base_scens, MacroShockSpec(cpi_shock_pp=-1.50)),
                c_cfg,
                p_cfg,
            ),
            lambda: _eval(
                loans_df,
                _apply_macro_overlay(base_scens, MacroShockSpec(cpi_shock_pp=+1.50)),
                c_cfg,
                p_cfg,
            ),
        ),
        (
            "Downturn LGD Haircut",
            "-10 pp",
            "+10 pp",
            lambda: _eval(_shift_lgd(-0.10), base_scens, c_cfg, p_cfg),
            lambda: _eval(_shift_lgd(+0.10), base_scens, c_cfg, p_cfg),
        ),
        (
            "Prepayment Speed (CPR)",
            "-5 pp",
            "+5 pp",
            lambda: _eval(loans_df, base_scens, _shift_cpr(-0.05), p_cfg),
            lambda: _eval(loans_df, base_scens, _shift_cpr(+0.05), p_cfg),
        ),
        (
            "Deposit Repricing Beta",
            "-15 pp",
            "+15 pp",
            lambda: _eval(loans_df, base_scens, c_cfg, _shift_beta(-0.15)),
            lambda: _eval(loans_df, base_scens, c_cfg, _shift_beta(+0.15)),
        ),
    ]

    cecl_rows: list[dict[str, object]] = []
    cet1_rows: list[dict[str, object]] = []

    for driver, low_lbl, high_lbl, low_fn, high_fn in shock_specs:
        low_cecl, low_cet1 = low_fn()
        high_cecl, high_cet1 = high_fn()

        cecl_swing = abs(high_cecl - low_cecl)
        cet1_swing = abs(high_cet1 - low_cet1)

        cecl_rows.append(
            {
                "driver": driver,
                "low_shock_label": low_lbl,
                "high_shock_label": high_lbl,
                "base_value": round(base_cecl_m, 4),
                "low_value": round(low_cecl, 4),
                "high_value": round(high_cecl, 4),
                "low_delta": round(low_cecl - base_cecl_m, 4),
                "high_delta": round(high_cecl - base_cecl_m, 4),
                "swing": round(cecl_swing, 4),
                "swing_bps": round(10_000.0 * cecl_swing / max(total_bal_m, 1e-6), 2),
            }
        )
        cet1_rows.append(
            {
                "driver": driver,
                "low_shock_label": low_lbl,
                "high_shock_label": high_lbl,
                "base_value": round(base_cet1, 4),
                "low_value": round(low_cet1, 4),
                "high_value": round(high_cet1, 4),
                "low_delta": round(low_cet1 - base_cet1, 4),
                "high_delta": round(high_cet1 - base_cet1, 4),
                "swing": round(cet1_swing, 4),
                "swing_bps": round(cet1_swing * 100.0, 2),
            }
        )

    cecl_df = pd.DataFrame(cecl_rows).sort_values("swing", ascending=False).reset_index(drop=True)
    cet1_df = pd.DataFrame(cet1_rows).sort_values("swing", ascending=False).reset_index(drop=True)
    return cecl_df, cet1_df


class ModelValidationSuite:
    """quantitative MRM validation runner for CECL / IFRS 9 satellite and stress models."""

    def __init__(
        self,
        satellite_suite: MacroSatelliteSuite | None = None,
        credit_config: CreditModelConfig | None = None,
        pnl_config: PnLConfig | None = None,
        weights: ScenarioWeights | None = None,
        validation_config: ValidationConfig | None = None,
    ) -> None:
        self.satellite_suite = satellite_suite or MacroSatelliteSuite.fit(seed=123)
        self.credit_config = credit_config or CreditModelConfig()
        self.pnl_config = pnl_config or PnLConfig()
        self.weights = weights or ScenarioWeights()
        self.validation_config = validation_config or ValidationConfig()

    def run(
        self,
        loans_df: pd.DataFrame,
        historical_df: pd.DataFrame | None = None,
        scenarios: dict[ScenarioName, pd.DataFrame] | None = None,
        horizon_quarters: int = 20,
        seed: int = 123,
    ) -> ModelValidationResult:
        """execute chronological OOT backtesting, residual diagnostics, and OAT tornado analysis."""
        scorecard, backtest_series, vif_table = run_oot_backtest_and_diagnostics(
            historical_df=historical_df,
            config=self.validation_config,
            seed=seed,
        )
        cecl_tornado, cet1_tornado = run_tornado_sensitivity(
            loans_df=loans_df,
            satellite_suite=self.satellite_suite,
            scenarios=scenarios,
            credit_config=self.credit_config,
            pnl_config=self.pnl_config,
            weights=self.weights,
            horizon_quarters=horizon_quarters,
        )
        return ModelValidationResult(
            scorecard=scorecard,
            backtest_series=backtest_series,
            vif_table=vif_table,
            cecl_tornado=cecl_tornado,
            cet1_tornado=cet1_tornado,
            config=self.validation_config,
        )
