"""Multi-quarter ACL Roll-Forward and P&L / Net Margin / CET1 Capital sensitivity engine.

Reconciles quarterly Allowance for Credit Losses (ACL) roll-forwards:
    Beginning ACL + Provision Expense - Gross Charge-Offs + Recoveries = Ending ACL
for both US GAAP CECL (ASC 326) and IFRS 9 across Base, Adverse, Severe, and
probability-weighted scenarios, alongside Net Interest Income (NII), NIM compression,
non-accrual interest drag, PPNR, Pre-Tax Income, ROA, and CET1 capital impact (bps).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cecl_macro_stress_engine.acl_engine import ACLEngine, ACLEngineResult
from cecl_macro_stress_engine.credit_models import (
    CreditModelConfig,
    evaluate_sicr_staging,
    project_ead_term_structure,
    project_lgd_term_structure,
    project_pd_term_structure,
)
from cecl_macro_stress_engine.macro_scenarios import (
    VALID_SCENARIOS,
    MacroSatelliteSuite,
    ScenarioName,
    ScenarioWeights,
    generate_all_scenarios,
)


@dataclass(frozen=True)
class PnLConfig:
    """Balance sheet, funding repricing, operating cost, and capital assumptions.

    Attributes:
        base_funding_cost: Starting blended annual deposit and wholesale funding rate.
        deposit_beta: Funding cost sensitivity to Fed Funds rate changes (0.0 to 1.0).
        floating_repricing_beta: Floating-rate loan yield repricing sensitivity to Fed Funds.
        non_interest_income_bps: Annualized fee/servicing income in bps of average assets.
        non_interest_expense_bps: Annualized operating overhead in bps of average assets.
        effective_tax_rate: Corporate income tax rate (e.g., 0.24 for 24%).
        initial_cet1_ratio: Starting Common Equity Tier 1 capital ratio (e.g., 0.115 = 11.5%).
        rwa_density: Risk-weighted asset density on drawn loan balances (e.g., 0.85 = 85%).
        rollforward_quarters: Number of forecast quarters in the ACL and P&L schedule.
        workout_quarters_non_accrual: Quarters newly defaulted loans stay in non-accrual workout.
    """

    base_funding_cost: float = 0.0240
    base_fed_funds_rate: float = 4.25
    deposit_beta: float = 0.45
    floating_repricing_beta: float = 1.00
    non_interest_income_bps: float = 120.0
    non_interest_expense_bps: float = 260.0
    effective_tax_rate: float = 0.24
    initial_cet1_ratio: float = 0.115
    rwa_density: float = 0.85
    rollforward_quarters: int = 12
    workout_quarters_non_accrual: int = 2

    def __post_init__(self) -> None:
        if not (0.0 <= self.base_funding_cost <= 0.25):
            raise ValueError("base_funding_cost must be in [0.0, 0.25].")
        if not (0.0 <= self.deposit_beta <= 1.5):
            raise ValueError("deposit_beta must be in [0.0, 1.5].")
        if not (0.0 <= self.effective_tax_rate < 1.0):
            raise ValueError("effective_tax_rate must be in [0.0, 1.0).")
        if not (0.04 <= self.initial_cet1_ratio <= 0.40):
            raise ValueError("initial_cet1_ratio must be in [0.04, 0.40].")
        if not (0.20 <= self.rwa_density <= 1.50):
            raise ValueError("rwa_density must be in [0.20, 1.50].")
        if self.rollforward_quarters < 1:
            raise ValueError("rollforward_quarters must be >= 1.")
        if self.workout_quarters_non_accrual < 1:
            raise ValueError("workout_quarters_non_accrual must be >= 1.")


@dataclass(frozen=True)
class PnLRollForwardResult:
    """Complete Phase 3 ACL roll-forward and P&L / capital sensitivity outputs."""

    acl_rollforward: pd.DataFrame
    pnl_schedule: pd.DataFrame
    executive_summary: pd.DataFrame
    acl_engine_result: ACLEngineResult
    pnl_config: PnLConfig


def _remaining_pv_matrix(
    net_losses: np.ndarray,
    apr: np.ndarray,
    q_end_idx: int,
    horizon_cap: int | None = None,
) -> np.ndarray:
    """Discount remaining expected losses from ``q_end_idx + 1`` back to end of quarter ``q_end_idx``.

    Args:
        net_losses: ``(n_loans, total_quarters)`` array of quarterly undiscounted losses.
        apr: ``(n_loans,)`` annual Effective Interest Rate per loan.
        q_end_idx: 0-based index of the quarter just completed.
        horizon_cap: Optional maximum number of forward quarters to include (e.g., 4 for 12m ECL).

    Returns:
        ``(n_loans,)`` array of discounted remaining ECL at end of quarter ``q_end_idx``.
    """
    n_loans, total_q = net_losses.shape
    start = q_end_idx + 1
    if start >= total_q:
        return np.zeros(n_loans, dtype=float)

    end = total_q if horizon_cap is None else min(start + horizon_cap, total_q)
    future_losses = net_losses[:, start:end]
    steps = np.arange(1, future_losses.shape[1] + 1, dtype=float)[None, :]
    r_q = np.maximum(apr / 4.0, 0.0)[:, None]
    disc = np.power(1.0 + r_q, -steps)
    return (future_losses * disc).sum(axis=1)


def _compute_single_scenario_rollforward_and_pnl(
    loans_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    macro_projections: pd.DataFrame,
    scenario_label: str,
    initial_acl_cecl: float,
    initial_acl_ifrs9: float,
    credit_config: CreditModelConfig,
    pnl_config: PnLConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute quarterly ACL roll-forward and P&L / capital schedules for one macro scenario."""
    macro_horizon = int(macro_projections["quarter_index"].max())
    max_rem = int(loans_df["remaining_term_quarters"].max())
    total_q = max(macro_horizon, max_rem)
    n_rf = min(pnl_config.rollforward_quarters, macro_horizon)

    pd_ts = project_pd_term_structure(
        loans_df=loans_df,
        macro_projections=macro_projections,
        total_quarters=total_q,
        config=credit_config,
        apply_macro=True,
    )
    lgd_mat = project_lgd_term_structure(
        loans_df=loans_df,
        macro_projections=macro_projections,
        total_quarters=total_q,
        config=credit_config,
        apply_macro=True,
    )
    staging_df = evaluate_sicr_staging(loans_df, pd_ts, config=credit_config)
    stressed_stage = staging_df["stressed_stage"].to_numpy(dtype=int)

    ead_mat = project_ead_term_structure(
        loans_df=loans_df,
        macro_projections=macro_projections,
        total_quarters=total_q,
        config=credit_config,
        stressed_stages=stressed_stage,
        apply_macro=True,
    )

    gross_defaults_mat = pd_ts.marginal_pd * ead_mat
    net_losses_mat = gross_defaults_mat * lgd_mat
    recoveries_mat = gross_defaults_mat - net_losses_mat

    apr = loans_df["apr"].to_numpy(dtype=float)
    is_floating = loans_df["rate_type"].to_numpy() == "floating"
    is_revolving = loans_df["facility_type"].to_numpy() == "revolving"
    curr_bal = loans_df["current_balance"].to_numpy(dtype=float)
    init_stage3 = loans_df["ifrs9_stage"].to_numpy(dtype=int) == 3

    # Drawn principal schedule (installment uses amortized/prepaid EAD; revolving uses drawn bal).
    drawn_bal_mat = np.where(
        is_revolving[:, None],
        np.where(pd_ts.active_mask, curr_bal[:, None], 0.0),
        ead_mat,
    )
    # Survival probability entering each quarter (performing loans only; initial Stage 3 = 0).
    surv_enter = np.ones_like(pd_ts.survival_prob)
    if total_q > 1:
        surv_enter[:, 1:] = pd_ts.survival_prob[:, :-1]
    surv_enter[init_stage3, :] = 0.0

    scen_sorted = scenario_df.sort_values("quarter_index").reset_index(drop=True)
    ff_path = scen_sorted["fed_funds_rate"].to_numpy(dtype=float)
    unemp_path = scen_sorted["unemployment_rate"].to_numpy(dtype=float)
    quarters = scen_sorted["quarter"].to_list()
    ff_0 = float(pnl_config.base_fed_funds_rate)

    init_total_bal = float(curr_bal.sum())
    init_rwa = init_total_bal * pnl_config.rwa_density
    cet1_cecl = pnl_config.initial_cet1_ratio * init_rwa
    cet1_ifrs9 = pnl_config.initial_cet1_ratio * init_rwa

    beg_acl_cecl = float(initial_acl_cecl)
    beg_acl_ifrs9 = float(initial_acl_ifrs9)

    # Track initial Stage 3 drawn balance decaying cleanly across workout quarters.
    init_s3_bal_vec = np.where(init_stage3, curr_bal, 0.0)
    workout_q = pnl_config.workout_quarters_non_accrual

    rf_rows: list[dict[str, object]] = []
    pnl_rows: list[dict[str, object]] = []

    for q_idx in range(n_rf):
        q_num = q_idx + 1
        ff_q = float(ff_path[q_idx])
        ff_delta_dec = (ff_q - ff_0) / 100.0

        # 1. ACL Roll-Forward (CECL and IFRS 9).
        gco = float(gross_defaults_mat[:, q_idx].sum())
        rec = float(recoveries_mat[:, q_idx].sum())
        nco = gco - rec

        rem_life_vec = _remaining_pv_matrix(net_losses_mat, apr, q_idx, horizon_cap=None)
        rem_12m_vec = _remaining_pv_matrix(net_losses_mat, apr, q_idx, horizon_cap=4)

        end_acl_cecl = float(rem_life_vec.sum())
        end_acl_ifrs9 = float(np.where(stressed_stage == 1, rem_12m_vec, rem_life_vec).sum())

        reserve_build_cecl = end_acl_cecl - beg_acl_cecl
        reserve_build_ifrs9 = end_acl_ifrs9 - beg_acl_ifrs9

        provision_cecl = reserve_build_cecl + nco
        provision_ifrs9 = reserve_build_ifrs9 + nco

        # 2. Earning vs. Non-Accrual Balances and Interest Income / Expense.
        accruing_vec = drawn_bal_mat[:, q_idx] * surv_enter[:, q_idx]
        # Non-accrual workout balance: trailing defaults over workout_q + remaining initial S3.
        win_start = max(0, q_idx - workout_q + 1)
        trailing_defaults_vec = gross_defaults_mat[:, win_start : q_idx + 1].sum(axis=1)
        s3_decay = max(0.0, 1.0 - q_idx / float(workout_q))
        non_accrual_vec = init_s3_bal_vec * s3_decay + trailing_defaults_vec

        accruing_bal = float(accruing_vec.sum())
        non_accrual_bal = float(non_accrual_vec.sum())
        total_bal_q = max(accruing_bal + non_accrual_bal, 1.0)

        repriced_apr = np.where(
            is_floating,
            np.clip(apr + pnl_config.floating_repricing_beta * ff_delta_dec, 0.005, 0.35),
            apr,
        )
        interest_income = float((accruing_vec * repriced_apr / 4.0).sum())
        non_accrual_drag = float((non_accrual_vec * repriced_apr / 4.0).sum())

        funding_rate = float(
            np.clip(
                pnl_config.base_funding_cost + pnl_config.deposit_beta * ff_delta_dec,
                0.0025,
                0.15,
            )
        )
        interest_expense = total_bal_q * funding_rate / 4.0
        nii = interest_income - interest_expense
        nim_pct = 4.0 * nii / total_bal_q * 100.0
        asset_yield_pct = 4.0 * interest_income / max(accruing_bal, 1.0) * 100.0

        non_int_income = total_bal_q * (pnl_config.non_interest_income_bps / 10_000.0) / 4.0
        non_int_expense = total_bal_q * (pnl_config.non_interest_expense_bps / 10_000.0) / 4.0
        ppnr = nii + non_int_income - non_int_expense

        # 3. Pre-Tax Income, Net Income, ROA, and CET1 Capital Trajectory.
        pre_tax_cecl = ppnr - provision_cecl
        pre_tax_ifrs9 = ppnr - provision_ifrs9

        net_inc_cecl = pre_tax_cecl * (1.0 - pnl_config.effective_tax_rate)
        net_inc_ifrs9 = pre_tax_ifrs9 * (1.0 - pnl_config.effective_tax_rate)

        roa_cecl_pct = 4.0 * net_inc_cecl / total_bal_q * 100.0
        roa_ifrs9_pct = 4.0 * net_inc_ifrs9 / total_bal_q * 100.0

        cet1_cecl += net_inc_cecl
        cet1_ifrs9 += net_inc_ifrs9

        rwa_q = max(total_bal_q * pnl_config.rwa_density, 1.0)
        cet1_ratio_cecl_pct = 100.0 * cet1_cecl / rwa_q
        cet1_ratio_ifrs9_pct = 100.0 * cet1_ifrs9 / rwa_q

        init_cet1_pct = pnl_config.initial_cet1_ratio * 100.0
        cet1_impact_cecl_bps = (cet1_ratio_cecl_pct - init_cet1_pct) * 100.0
        cet1_impact_ifrs9_bps = (cet1_ratio_ifrs9_pct - init_cet1_pct) * 100.0

        for regime, beg_acl, prov, build, end_acl in (
            ("cecl", beg_acl_cecl, provision_cecl, reserve_build_cecl, end_acl_cecl),
            ("ifrs9", beg_acl_ifrs9, provision_ifrs9, reserve_build_ifrs9, end_acl_ifrs9),
        ):
            rf_rows.append(
                {
                    "scenario": scenario_label,
                    "regime": regime,
                    "quarter_index": q_num,
                    "quarter": quarters[q_idx],
                    "ending_portfolio_balance": round(total_bal_q, 2),
                    "beginning_acl": round(beg_acl, 2),
                    "provision_expense": round(prov, 2),
                    "gross_charge_offs": round(gco, 2),
                    "recoveries": round(rec, 2),
                    "net_charge_offs": round(nco, 2),
                    "reserve_build_release": round(build, 2),
                    "ending_acl": round(end_acl, 2),
                    "ending_acl_coverage_pct": round(100.0 * end_acl / total_bal_q, 4),
                    "annualized_nco_rate_pct": round(400.0 * nco / total_bal_q, 4),
                }
            )

        pnl_rows.append(
            {
                "scenario": scenario_label,
                "quarter_index": q_num,
                "quarter": quarters[q_idx],
                "fed_funds_rate": round(ff_q, 4),
                "unemployment_rate": round(float(unemp_path[q_idx]), 4),
                "accruing_balance": round(accruing_bal, 2),
                "non_accrual_balance": round(non_accrual_bal, 2),
                "total_balance": round(total_bal_q, 2),
                "asset_yield_pct": round(asset_yield_pct, 4),
                "funding_cost_pct": round(funding_rate * 100.0, 4),
                "interest_income": round(interest_income, 2),
                "non_accrual_interest_drag": round(non_accrual_drag, 2),
                "interest_expense": round(interest_expense, 2),
                "nii": round(nii, 2),
                "nim_pct": round(nim_pct, 4),
                "non_interest_income": round(non_int_income, 2),
                "non_interest_expense": round(non_int_expense, 2),
                "ppnr": round(ppnr, 2),
                "provision_cecl": round(provision_cecl, 2),
                "provision_ifrs9": round(provision_ifrs9, 2),
                "pre_tax_income_cecl": round(pre_tax_cecl, 2),
                "pre_tax_income_ifrs9": round(pre_tax_ifrs9, 2),
                "net_income_cecl": round(net_inc_cecl, 2),
                "net_income_ifrs9": round(net_inc_ifrs9, 2),
                "roa_cecl_pct": round(roa_cecl_pct, 4),
                "roa_ifrs9_pct": round(roa_ifrs9_pct, 4),
                "rwa": round(rwa_q, 2),
                "cet1_capital_cecl": round(cet1_cecl, 2),
                "cet1_capital_ifrs9": round(cet1_ifrs9, 2),
                "cet1_ratio_cecl_pct": round(cet1_ratio_cecl_pct, 4),
                "cet1_ratio_ifrs9_pct": round(cet1_ratio_ifrs9_pct, 4),
                "cet1_impact_cecl_bps": round(cet1_impact_cecl_bps, 2),
                "cet1_impact_ifrs9_bps": round(cet1_impact_ifrs9_bps, 2),
            }
        )

        # Carry ending ACL into next quarter's beginning ACL cleanly.
        beg_acl_cecl = end_acl_cecl
        beg_acl_ifrs9 = end_acl_ifrs9

    return pd.DataFrame(rf_rows), pd.DataFrame(pnl_rows)


def _weight_rollforward(
    rf_by_scen: dict[ScenarioName, pd.DataFrame],
    weights: ScenarioWeights,
) -> pd.DataFrame:
    """Compute probability-weighted ACL roll-forward preserving exact accounting identities."""
    w_map = weights.as_dict()
    base_df = rf_by_scen["base"].copy()
    sum_cols = (
        "ending_portfolio_balance",
        "beginning_acl",
        "provision_expense",
        "gross_charge_offs",
        "recoveries",
        "net_charge_offs",
        "reserve_build_release",
        "ending_acl",
    )
    weighted = base_df.loc[:, ["regime", "quarter_index", "quarter"]].copy()
    weighted.insert(0, "scenario", "weighted")
    for col in sum_cols:
        weighted[col] = sum(
            w_map[s] * rf_by_scen[s][col].to_numpy(dtype=float) for s in VALID_SCENARIOS
        )

    bal = np.maximum(weighted["ending_portfolio_balance"].to_numpy(dtype=float), 1.0)
    weighted["ending_acl_coverage_pct"] = np.round(
        100.0 * weighted["ending_acl"].to_numpy(dtype=float) / bal, 4
    )
    weighted["annualized_nco_rate_pct"] = np.round(
        400.0 * weighted["net_charge_offs"].to_numpy(dtype=float) / bal, 4
    )
    for col in sum_cols:
        weighted[col] = np.round(weighted[col], 2)
    return weighted


def _weight_pnl(
    pnl_by_scen: dict[ScenarioName, pd.DataFrame],
    weights: ScenarioWeights,
    pnl_config: PnLConfig,
) -> pd.DataFrame:
    """Compute probability-weighted P&L and CET1 schedule across Base, Adverse, and Severe."""
    w_map = weights.as_dict()
    base_df = pnl_by_scen["base"].copy()
    weighted = base_df.loc[:, ["quarter_index", "quarter"]].copy()
    weighted.insert(0, "scenario", "weighted")

    flow_cols = (
        "fed_funds_rate",
        "unemployment_rate",
        "accruing_balance",
        "non_accrual_balance",
        "total_balance",
        "interest_income",
        "non_accrual_interest_drag",
        "interest_expense",
        "nii",
        "non_interest_income",
        "non_interest_expense",
        "ppnr",
        "provision_cecl",
        "provision_ifrs9",
        "pre_tax_income_cecl",
        "pre_tax_income_ifrs9",
        "net_income_cecl",
        "net_income_ifrs9",
        "rwa",
        "cet1_capital_cecl",
        "cet1_capital_ifrs9",
    )
    for col in flow_cols:
        weighted[col] = sum(
            w_map[s] * pnl_by_scen[s][col].to_numpy(dtype=float) for s in VALID_SCENARIOS
        )

    tot_bal = np.maximum(weighted["total_balance"].to_numpy(dtype=float), 1.0)
    acc_bal = np.maximum(weighted["accruing_balance"].to_numpy(dtype=float), 1.0)
    rwa = np.maximum(weighted["rwa"].to_numpy(dtype=float), 1.0)
    init_cet1_pct = pnl_config.initial_cet1_ratio * 100.0

    weighted["asset_yield_pct"] = np.round(
        4.0 * weighted["interest_income"].to_numpy(dtype=float) / acc_bal * 100.0, 4
    )
    weighted["funding_cost_pct"] = np.round(
        4.0 * weighted["interest_expense"].to_numpy(dtype=float) / tot_bal * 100.0, 4
    )
    weighted["nim_pct"] = np.round(
        4.0 * weighted["nii"].to_numpy(dtype=float) / tot_bal * 100.0, 4
    )
    weighted["roa_cecl_pct"] = np.round(
        4.0 * weighted["net_income_cecl"].to_numpy(dtype=float) / tot_bal * 100.0, 4
    )
    weighted["roa_ifrs9_pct"] = np.round(
        4.0 * weighted["net_income_ifrs9"].to_numpy(dtype=float) / tot_bal * 100.0, 4
    )
    weighted["cet1_ratio_cecl_pct"] = np.round(
        100.0 * weighted["cet1_capital_cecl"].to_numpy(dtype=float) / rwa, 4
    )
    weighted["cet1_ratio_ifrs9_pct"] = np.round(
        100.0 * weighted["cet1_capital_ifrs9"].to_numpy(dtype=float) / rwa, 4
    )
    weighted["cet1_impact_cecl_bps"] = np.round(
        (weighted["cet1_ratio_cecl_pct"].to_numpy(dtype=float) - init_cet1_pct) * 100.0, 2
    )
    weighted["cet1_impact_ifrs9_bps"] = np.round(
        (weighted["cet1_ratio_ifrs9_pct"].to_numpy(dtype=float) - init_cet1_pct) * 100.0, 2
    )

    for col in flow_cols:
        decimals = 4 if col in ("fed_funds_rate", "unemployment_rate") else 2
        weighted[col] = np.round(weighted[col], decimals)

    return weighted.loc[:, base_df.columns]


def _build_executive_summary(
    rf_all: pd.DataFrame,
    pnl_all: pd.DataFrame,
    pnl_config: PnLConfig,
) -> pd.DataFrame:
    """Summarize cumulative multi-quarter P&L, provisions, NCOs, NIM, and trough CET1 by scenario."""
    rows: list[dict[str, object]] = []
    init_cet1_pct = pnl_config.initial_cet1_ratio * 100.0
    for scen in (*VALID_SCENARIOS, "weighted"):
        pnl_s = pnl_all.loc[pnl_all["scenario"] == scen]
        rf_cecl = rf_all.loc[(rf_all["scenario"] == scen) & (rf_all["regime"] == "cecl")]
        rf_ifrs9 = rf_all.loc[(rf_all["scenario"] == scen) & (rf_all["regime"] == "ifrs9")]

        trough_cet1_cecl = float(pnl_s["cet1_ratio_cecl_pct"].min())
        trough_cet1_ifrs9 = float(pnl_s["cet1_ratio_ifrs9_pct"].min())

        rows.append(
            {
                "scenario": scen,
                "horizon_quarters": len(pnl_s),
                "cum_nii": round(float(pnl_s["nii"].sum()), 2),
                "avg_nim_pct": round(float(pnl_s["nim_pct"].mean()), 4),
                "cum_non_accrual_drag": round(float(pnl_s["non_accrual_interest_drag"].sum()), 2),
                "cum_ppnr": round(float(pnl_s["ppnr"].sum()), 2),
                "cum_nco": round(float(rf_cecl["net_charge_offs"].sum()), 2),
                "q1_provision_cecl": round(float(rf_cecl["provision_expense"].iloc[0]), 2),
                "q1_provision_ifrs9": round(float(rf_ifrs9["provision_expense"].iloc[0]), 2),
                "cum_provision_cecl": round(float(rf_cecl["provision_expense"].sum()), 2),
                "cum_provision_ifrs9": round(float(rf_ifrs9["provision_expense"].sum()), 2),
                "cum_pre_tax_cecl": round(float(pnl_s["pre_tax_income_cecl"].sum()), 2),
                "cum_pre_tax_ifrs9": round(float(pnl_s["pre_tax_income_ifrs9"].sum()), 2),
                "avg_roa_cecl_pct": round(float(pnl_s["roa_cecl_pct"].mean()), 4),
                "avg_roa_ifrs9_pct": round(float(pnl_s["roa_ifrs9_pct"].mean()), 4),
                "trough_cet1_cecl_pct": round(trough_cet1_cecl, 4),
                "trough_cet1_ifrs9_pct": round(trough_cet1_ifrs9, 4),
                "max_cet1_drawdown_cecl_bps": round(
                    (trough_cet1_cecl - init_cet1_pct) * 100.0, 2
                ),
                "max_cet1_drawdown_ifrs9_bps": round(
                    (trough_cet1_ifrs9 - init_cet1_pct) * 100.0, 2
                ),
            }
        )
    return pd.DataFrame(rows)


class PnLRollForwardEngine:
    """Multi-quarter ACL Roll-Forward and P&L / Net Margin / CET1 Capital sensitivity engine."""

    def __init__(
        self,
        satellite_suite: MacroSatelliteSuite | None = None,
        credit_config: CreditModelConfig | None = None,
        pnl_config: PnLConfig | None = None,
        weights: ScenarioWeights | None = None,
    ) -> None:
        self.satellite_suite = satellite_suite or MacroSatelliteSuite.fit()
        self.credit_config = credit_config or CreditModelConfig()
        self.pnl_config = pnl_config or PnLConfig()
        self.weights = weights or ScenarioWeights()
        self._acl_engine = ACLEngine(
            satellite_suite=self.satellite_suite,
            credit_config=self.credit_config,
            weights=self.weights,
        )

    def run(
        self,
        loans_df: pd.DataFrame,
        scenarios: dict[ScenarioName, pd.DataFrame] | None = None,
        horizon_quarters: int = 20,
        weights: ScenarioWeights | None = None,
        initial_acl_cecl: float | None = None,
        initial_acl_ifrs9: float | None = None,
    ) -> PnLRollForwardResult:
        """Run full CECL/IFRS 9 ACL stress test, quarterly roll-forward, and P&L projection.

        Args:
            loans_df: Loan portfolio DataFrame.
            scenarios: Optional dict of ``base``, ``adverse``, ``severe`` macro DataFrames.
            horizon_quarters: Forecast horizon in quarters when generating default scenarios.
            weights: Optional override for ``ScenarioWeights``.
            initial_acl_cecl: Optional Day-0 Beginning CECL ACL (defaults to TTC baseline CECL).
            initial_acl_ifrs9: Optional Day-0 Beginning IFRS 9 ACL (defaults to TTC baseline IFRS 9).

        Returns:
            ``PnLRollForwardResult`` with quarterly ACL roll-forwards, P&L / CET1 schedules,
            executive summary table, and the underlying ``ACLEngineResult``.
        """
        active_weights = weights or self.weights
        scen_map = (
            generate_all_scenarios(horizon_quarters=horizon_quarters)
            if scenarios is None
            else scenarios
        )

        acl_res = self._acl_engine.run(
            loans_df=loans_df,
            scenarios=scen_map,
            horizon_quarters=horizon_quarters,
            weights=active_weights,
        )
        ttc_row = acl_res.scenario_summary.loc[
            acl_res.scenario_summary["scenario"] == "ttc_baseline"
        ].iloc[0]
        start_cecl = (
            float(ttc_row["cecl_ecl"]) if initial_acl_cecl is None else float(initial_acl_cecl)
        )
        start_ifrs9 = (
            float(ttc_row["ifrs9_ecl"]) if initial_acl_ifrs9 is None else float(initial_acl_ifrs9)
        )

        rf_by_scen: dict[ScenarioName, pd.DataFrame] = {}
        pnl_by_scen: dict[ScenarioName, pd.DataFrame] = {}

        for name in VALID_SCENARIOS:
            macro_proj = self.satellite_suite.project_scenario(scen_map[name])
            rf_df, pnl_df = _compute_single_scenario_rollforward_and_pnl(
                loans_df=loans_df,
                scenario_df=scen_map[name],
                macro_projections=macro_proj,
                scenario_label=name,
                initial_acl_cecl=start_cecl,
                initial_acl_ifrs9=start_ifrs9,
                credit_config=self.credit_config,
                pnl_config=self.pnl_config,
            )
            rf_by_scen[name] = rf_df
            pnl_by_scen[name] = pnl_df

        rf_weighted = _weight_rollforward(rf_by_scen, active_weights)
        pnl_weighted = _weight_pnl(pnl_by_scen, active_weights, self.pnl_config)

        rf_all = pd.concat(
            [rf_by_scen[s] for s in VALID_SCENARIOS] + [rf_weighted],
            ignore_index=True,
        )
        pnl_all = pd.concat(
            [pnl_by_scen[s] for s in VALID_SCENARIOS] + [pnl_weighted],
            ignore_index=True,
        )
        exec_summary = _build_executive_summary(rf_all, pnl_all, self.pnl_config)

        return PnLRollForwardResult(
            acl_rollforward=rf_all,
            pnl_schedule=pnl_all,
            executive_summary=exec_summary,
            acl_engine_result=acl_res,
            pnl_config=self.pnl_config,
        )
