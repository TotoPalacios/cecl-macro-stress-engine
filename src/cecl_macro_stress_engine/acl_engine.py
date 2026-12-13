"""Core US GAAP CECL (ASC 326) vs. IFRS 9 Expected Credit Loss (ECL) engine.

Calculates loan-level discounted ECL (at loan EIR/APR) across Base, Adverse, and Severe
macroeconomic scenarios plus probability-weighted ECL, isolating macro parameter stress
impacts and IFRS 9 SICR stage migration cliff effects by segment and stage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cecl_macro_stress_engine.credit_models import (
    CreditModelConfig,
    compute_stage_transition_matrices,
    evaluate_sicr_staging,
    project_ead_term_structure,
    project_lgd_term_structure,
    project_pd_term_structure,
)
from cecl_macro_stress_engine.data_generator import VALID_SEGMENTS
from cecl_macro_stress_engine.macro_scenarios import (
    VALID_SCENARIOS,
    MacroSatelliteSuite,
    ScenarioName,
    ScenarioWeights,
    generate_all_scenarios,
)


@dataclass(frozen=True)
class ScenarioECLOutput:
    """Detailed single-scenario ECL calculation outputs."""

    scenario: str
    loan_ecl: pd.DataFrame
    quarterly_losses: pd.DataFrame
    transition_matrices: pd.DataFrame
    staging_table: pd.DataFrame


@dataclass(frozen=True)
class ACLEngineResult:
    """Comprehensive multi-scenario CECL vs. IFRS 9 stress test result."""

    scenario_summary: pd.DataFrame
    segment_attribution: pd.DataFrame
    stage_attribution: pd.DataFrame
    loan_level_results: dict[str, pd.DataFrame]
    quarterly_expected_losses: dict[ScenarioName, pd.DataFrame]
    transition_matrices: dict[ScenarioName, pd.DataFrame]
    weights: ScenarioWeights


def _discount_factors(apr: np.ndarray, n_quarters: int) -> np.ndarray:
    """Compute quarterly EIR discount factors ``1 / (1 + APR / 4)^t`` for ``t = 1..n_quarters``."""
    r_q = np.maximum(apr / 4.0, 0.0)[:, None]
    t = np.arange(1, n_quarters + 1, dtype=float)[None, :]
    return np.power(1.0 + r_q, -t)


def compute_scenario_ecl(
    loans_df: pd.DataFrame,
    macro_projections: pd.DataFrame,
    scenario_label: str,
    config: CreditModelConfig | None = None,
    apply_macro: bool = True,
) -> ScenarioECLOutput:
    """Compute loan-level discounted CECL and IFRS 9 ECL for a single macro scenario.

    Args:
        loans_df: Loan portfolio DataFrame.
        macro_projections: Output of ``MacroSatelliteSuite.project_scenario``.
        scenario_label: Scenario identifier (e.g., ``"base"``, ``"adverse"``, ``"severe"``).
        config: Optional ``CreditModelConfig``.
        apply_macro: If ``False``, computes the pure TTC baseline without macro shocks.

    Returns:
        ``ScenarioECLOutput`` containing loan-level ECL, quarterly loss flows, staging,
        and Markov transition matrices.
    """
    cfg = config or CreditModelConfig()
    macro_horizon = int(macro_projections["quarter_index"].max())
    max_rem = int(loans_df["remaining_term_quarters"].max())
    n_quarters = max(macro_horizon, max_rem)

    pd_ts = project_pd_term_structure(
        loans_df=loans_df,
        macro_projections=macro_projections,
        total_quarters=n_quarters,
        config=cfg,
        apply_macro=apply_macro,
    )
    lgd_mat = project_lgd_term_structure(
        loans_df=loans_df,
        macro_projections=macro_projections,
        total_quarters=n_quarters,
        config=cfg,
        apply_macro=apply_macro,
    )

    if apply_macro:
        staging_df = evaluate_sicr_staging(loans_df, pd_ts, config=cfg)
        stressed_stage = staging_df["stressed_stage"].to_numpy(dtype=int)
    else:
        initial_stage_arr = loans_df["ifrs9_stage"].to_numpy(dtype=int)
        staging_df = pd.DataFrame(
            {
                "loan_id": loans_df["loan_id"].to_numpy(),
                "segment": loans_df["segment"].to_numpy(),
                "current_balance": loans_df["current_balance"].to_numpy(dtype=float),
                "initial_stage": initial_stage_arr,
                "stressed_stage": initial_stage_arr,
                "ttc_pd_12m": loans_df["ttc_pd_12m"].to_numpy(dtype=float),
                "stressed_pd_12m": pd_ts.pd_12m_pit,
                "pd_ratio": np.ones(len(loans_df), dtype=float),
                "pd_diff_bps": np.zeros(len(loans_df), dtype=float),
                "sicr_triggered": initial_stage_arr == 2,
                "migrated_1_to_2": np.zeros(len(loans_df), dtype=bool),
                "cured_2_to_1": np.zeros(len(loans_df), dtype=bool),
                "migration_label": [f"S{s}->S{s}" for s in initial_stage_arr],
            }
        )
        stressed_stage = initial_stage_arr

    # Static-stage EAD (for clean cliff isolation) vs. dynamic-stage EAD.
    initial_stage = loans_df["ifrs9_stage"].to_numpy(dtype=int)
    ead_static = project_ead_term_structure(
        loans_df=loans_df,
        macro_projections=macro_projections,
        total_quarters=n_quarters,
        config=cfg,
        stressed_stages=initial_stage,
        apply_macro=apply_macro,
    )
    ead_dynamic = project_ead_term_structure(
        loans_df=loans_df,
        macro_projections=macro_projections,
        total_quarters=n_quarters,
        config=cfg,
        stressed_stages=stressed_stage,
        apply_macro=apply_macro,
    )

    apr = loans_df["apr"].to_numpy(dtype=float)
    df_mat = _discount_factors(apr, n_quarters)

    el_undisc_dynamic = pd_ts.marginal_pd * lgd_mat * ead_dynamic
    el_disc_dynamic = el_undisc_dynamic * df_mat

    el_disc_static = pd_ts.marginal_pd * lgd_mat * ead_static * df_mat

    q_12m_end = min(4, n_quarters)
    ecl_12m = el_disc_dynamic[:, :q_12m_end].sum(axis=1)
    ecl_lifetime = el_disc_dynamic.sum(axis=1)

    ecl_12m_static = el_disc_static[:, :q_12m_end].sum(axis=1)
    ecl_lifetime_static = el_disc_static.sum(axis=1)

    # US GAAP CECL (ASC 326): Lifetime ECL for all loans regardless of stage.
    cecl_ecl = ecl_lifetime

    # IFRS 9: Stage 1 -> 12-month ECL; Stage 2 & Stage 3 -> Lifetime ECL.
    ifrs9_ecl_static = np.where(initial_stage == 1, ecl_12m_static, ecl_lifetime_static)
    ifrs9_ecl = np.where(stressed_stage == 1, ecl_12m, ecl_lifetime)
    ifrs9_cliff_impact = ifrs9_ecl - ifrs9_ecl_static

    loan_ecl = pd.DataFrame(
        {
            "loan_id": loans_df["loan_id"].to_numpy(),
            "segment": loans_df["segment"].to_numpy(),
            "facility_type": loans_df["facility_type"].to_numpy(),
            "current_balance": loans_df["current_balance"].to_numpy(dtype=float),
            "undrawn_commitment": loans_df["undrawn_commitment"].to_numpy(dtype=float),
            "apr": apr,
            "initial_stage": initial_stage,
            "stressed_stage": stressed_stage,
            "migrated_1_to_2": staging_df["migrated_1_to_2"].to_numpy(dtype=bool),
            "cured_2_to_1": staging_df["cured_2_to_1"].to_numpy(dtype=bool),
            "pd_12m_pit": np.round(pd_ts.pd_12m_pit, 6),
            "pd_lifetime_pit": np.round(pd_ts.pd_lifetime_pit, 6),
            "avg_lgd": np.round(lgd_mat[:, :macro_horizon].mean(axis=1), 6),
            "ead_q1": np.round(ead_dynamic[:, 0], 2),
            "ecl_12m": np.round(ecl_12m, 2),
            "ecl_lifetime": np.round(ecl_lifetime, 2),
            "cecl_ecl": np.round(cecl_ecl, 2),
            "ifrs9_ecl_static": np.round(ifrs9_ecl_static, 2),
            "ifrs9_ecl": np.round(ifrs9_ecl, 2),
            "ifrs9_cliff_impact": np.round(ifrs9_cliff_impact, 2),
            "cecl_minus_ifrs9": np.round(cecl_ecl - ifrs9_ecl, 2),
        }
    )

    # Aggregate quarterly expected loss cash flows across the R&S forecast horizon by segment.
    quarters_meta = (
        macro_projections.loc[:, ["quarter_index", "quarter"]]
        .drop_duplicates()
        .sort_values("quarter_index")
    )
    q_labels = quarters_meta["quarter"].to_list()
    segments_arr = loans_df["segment"].to_numpy()
    q_rows: list[dict[str, object]] = []
    for seg in VALID_SEGMENTS:
        seg_mask = segments_arr == seg
        if not np.any(seg_mask):
            continue
        seg_undisc = el_undisc_dynamic[seg_mask, :macro_horizon].sum(axis=0)
        seg_disc = el_disc_dynamic[seg_mask, :macro_horizon].sum(axis=0)
        seg_ead = ead_dynamic[seg_mask, :macro_horizon].sum(axis=0)
        for q_i in range(macro_horizon):
            q_rows.append(
                {
                    "scenario": scenario_label,
                    "quarter_index": q_i + 1,
                    "quarter": q_labels[q_i],
                    "segment": seg,
                    "projected_ead": round(float(seg_ead[q_i]), 2),
                    "expected_loss_undiscounted": round(float(seg_undisc[q_i]), 2),
                    "expected_loss_discounted": round(float(seg_disc[q_i]), 2),
                }
            )
    quarterly_losses = pd.DataFrame(q_rows)
    transition_matrices = compute_stage_transition_matrices(macro_projections)

    return ScenarioECLOutput(
        scenario=scenario_label,
        loan_ecl=loan_ecl,
        quarterly_losses=quarterly_losses,
        transition_matrices=transition_matrices,
        staging_table=staging_df,
    )


def _summarize_loan_ecl(
    scenario_name: str,
    loan_df: pd.DataFrame,
    ttc_loan_df: pd.DataFrame,
) -> dict[str, object]:
    """Build one portfolio-level summary row with macro and cliff attribution."""
    total_bal = float(loan_df["current_balance"].sum())
    cecl_total = float(loan_df["cecl_ecl"].sum())
    ifrs9_total = float(loan_df["ifrs9_ecl"].sum())
    ifrs9_static_total = float(loan_df["ifrs9_ecl_static"].sum())
    cliff_total = float(loan_df["ifrs9_cliff_impact"].sum())

    ttc_cecl = float(ttc_loan_df["cecl_ecl"].sum())
    ttc_ifrs9 = float(ttc_loan_df["ifrs9_ecl"].sum())

    gap = cecl_total - ifrs9_total
    migrated_bal = float(
        loan_df.loc[loan_df["migrated_1_to_2"], "current_balance"].sum()
        if "migrated_1_to_2" in loan_df.columns
        else 0.0
    )

    if "stressed_stage" in loan_df.columns:
        s1_bal = float(loan_df.loc[loan_df["stressed_stage"] == 1, "current_balance"].sum())
        s2_bal = float(loan_df.loc[loan_df["stressed_stage"] == 2, "current_balance"].sum())
        s3_bal = float(loan_df.loc[loan_df["stressed_stage"] == 3, "current_balance"].sum())
    else:
        s1_bal = float(loan_df["stage1_balance_weighted"].sum())
        s2_bal = float(loan_df["stage2_balance_weighted"].sum())
        s3_bal = float(loan_df["stage3_balance_weighted"].sum())

    return {
        "scenario": scenario_name,
        "total_balance": round(total_bal, 2),
        "cecl_ecl": round(cecl_total, 2),
        "cecl_coverage_pct": round(100.0 * cecl_total / total_bal, 4) if total_bal > 0 else 0.0,
        "ifrs9_ecl": round(ifrs9_total, 2),
        "ifrs9_coverage_pct": round(100.0 * ifrs9_total / total_bal, 4) if total_bal > 0 else 0.0,
        "cecl_vs_ifrs9_gap": round(gap, 2),
        "cecl_vs_ifrs9_gap_bps": round(10_000.0 * gap / total_bal, 2) if total_bal > 0 else 0.0,
        "macro_stress_impact_cecl": round(cecl_total - ttc_cecl, 2),
        "macro_param_impact_ifrs9": round(ifrs9_static_total - ttc_ifrs9, 2),
        "ifrs9_cliff_impact": round(cliff_total, 2),
        "migrated_1_to_2_balance": round(migrated_bal, 2),
        "migrated_1_to_2_share_pct": round(100.0 * migrated_bal / total_bal, 2)
        if total_bal > 0
        else 0.0,
        "stage1_balance_share_pct": round(100.0 * s1_bal / total_bal, 2) if total_bal > 0 else 0.0,
        "stage2_balance_share_pct": round(100.0 * s2_bal / total_bal, 2) if total_bal > 0 else 0.0,
        "stage3_balance_share_pct": round(100.0 * s3_bal / total_bal, 2) if total_bal > 0 else 0.0,
    }


def _build_segment_attribution(
    scenario_name: str,
    loan_df: pd.DataFrame,
    ttc_loan_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build segment-level ECL attribution isolating volume mix, macro stress, and cliff effect."""
    total_bal = float(loan_df["current_balance"].sum())
    rows: list[dict[str, object]] = []
    for seg in VALID_SEGMENTS:
        sub = loan_df.loc[loan_df["segment"] == seg]
        ttc_sub = ttc_loan_df.loc[ttc_loan_df["segment"] == seg]
        if sub.empty:
            continue
        bal = float(sub["current_balance"].sum())
        cecl = float(sub["cecl_ecl"].sum())
        ifrs9 = float(sub["ifrs9_ecl"].sum())
        ifrs9_static = float(sub["ifrs9_ecl_static"].sum())
        cliff = float(sub["ifrs9_cliff_impact"].sum())
        ttc_cecl = float(ttc_sub["cecl_ecl"].sum())
        ttc_ifrs9 = float(ttc_sub["ifrs9_ecl"].sum())

        rows.append(
            {
                "scenario": scenario_name,
                "segment": seg,
                "loan_count": len(sub),
                "total_balance": round(bal, 2),
                "balance_share_pct": round(100.0 * bal / total_bal, 2) if total_bal > 0 else 0.0,
                "ttc_cecl_ecl": round(ttc_cecl, 2),
                "macro_stress_impact_cecl": round(cecl - ttc_cecl, 2),
                "cecl_ecl": round(cecl, 2),
                "cecl_coverage_pct": round(100.0 * cecl / bal, 4) if bal > 0 else 0.0,
                "ttc_ifrs9_ecl": round(ttc_ifrs9, 2),
                "macro_param_impact_ifrs9": round(ifrs9_static - ttc_ifrs9, 2),
                "ifrs9_cliff_impact": round(cliff, 2),
                "ifrs9_ecl": round(ifrs9, 2),
                "ifrs9_coverage_pct": round(100.0 * ifrs9 / bal, 4) if bal > 0 else 0.0,
                "cecl_vs_ifrs9_gap": round(cecl - ifrs9, 2),
            }
        )
    return pd.DataFrame(rows)


def _build_stage_attribution(
    scenario_name: str,
    loan_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build IFRS 9 stage-level ECL breakdown showing where CECL and IFRS 9 diverge."""
    total_bal = float(loan_df["current_balance"].sum())
    rows: list[dict[str, object]] = []
    for stage in (1, 2, 3):
        sub = loan_df.loc[loan_df["stressed_stage"] == stage]
        bal = float(sub["current_balance"].sum()) if not sub.empty else 0.0
        cecl = float(sub["cecl_ecl"].sum()) if not sub.empty else 0.0
        ifrs9 = float(sub["ifrs9_ecl"].sum()) if not sub.empty else 0.0
        cliff = float(sub["ifrs9_cliff_impact"].sum()) if not sub.empty else 0.0
        ecl_12m = float(sub["ecl_12m"].sum()) if not sub.empty else 0.0
        rows.append(
            {
                "scenario": scenario_name,
                "stressed_stage": stage,
                "loan_count": len(sub),
                "total_balance": round(bal, 2),
                "balance_share_pct": round(100.0 * bal / total_bal, 2) if total_bal > 0 else 0.0,
                "ecl_12m": round(ecl_12m, 2),
                "cecl_ecl": round(cecl, 2),
                "ifrs9_ecl": round(ifrs9, 2),
                "cecl_vs_ifrs9_gap": round(cecl - ifrs9, 2),
                "ifrs9_cliff_impact": round(cliff, 2),
                "cecl_coverage_pct": round(100.0 * cecl / bal, 4) if bal > 0 else 0.0,
                "ifrs9_coverage_pct": round(100.0 * ifrs9 / bal, 4) if bal > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


class ACLEngine:
    """Institutional CECL (US GAAP ASC 326) and IFRS 9 provisioning and stress test engine."""

    def __init__(
        self,
        satellite_suite: MacroSatelliteSuite | None = None,
        credit_config: CreditModelConfig | None = None,
        weights: ScenarioWeights | None = None,
    ) -> None:
        self.satellite_suite = satellite_suite or MacroSatelliteSuite.fit()
        self.credit_config = credit_config or CreditModelConfig()
        self.weights = weights or ScenarioWeights()

    def run(
        self,
        loans_df: pd.DataFrame,
        scenarios: dict[ScenarioName, pd.DataFrame] | None = None,
        horizon_quarters: int = 20,
        weights: ScenarioWeights | None = None,
    ) -> ACLEngineResult:
        """Execute full multi-scenario CECL vs. IFRS 9 stress test and attribution analysis.

        Args:
            loans_df: Loan portfolio tape DataFrame.
            scenarios: Optional dict of ``base``, ``adverse``, ``severe`` macro DataFrames.
                If ``None``, generates the standard 3-scenario suite.
            horizon_quarters: R&S macro forecast horizon when generating default scenarios.
            weights: Optional override for ``ScenarioWeights``.

        Returns:
            ``ACLEngineResult`` with scenario summaries, segment & stage attribution tables,
            loan-level ECL tables, quarterly loss schedules, and transition matrices.
        """
        active_weights = weights or self.weights
        weight_map = active_weights.as_dict()
        scen_map = (
            generate_all_scenarios(horizon_quarters=horizon_quarters)
            if scenarios is None
            else scenarios
        )
        missing = set(VALID_SCENARIOS) - set(scen_map.keys())
        if missing:
            raise ValueError(f"scenarios missing required keys: {sorted(missing)}")

        # 1. Pure TTC baseline (macro shocks disabled) for attribution decomposition.
        base_macro_proj = self.satellite_suite.project_scenario(scen_map["base"])
        ttc_out = compute_scenario_ecl(
            loans_df=loans_df,
            macro_projections=base_macro_proj,
            scenario_label="ttc_baseline",
            config=self.credit_config,
            apply_macro=False,
        )

        # 2. Run Base, Adverse, and Severe scenarios.
        scenario_outputs: dict[ScenarioName, ScenarioECLOutput] = {}
        for name in VALID_SCENARIOS:
            macro_proj = (
                base_macro_proj
                if name == "base"
                else self.satellite_suite.project_scenario(scen_map[name])
            )
            scenario_outputs[name] = compute_scenario_ecl(
                loans_df=loans_df,
                macro_projections=macro_proj,
                scenario_label=name,
                config=self.credit_config,
                apply_macro=True,
            )

        # 3. Probability-weighted loan-level ECL across Base / Adverse / Severe.
        weighted_loans = scenario_outputs["base"].loan_ecl.loc[
            :, ["loan_id", "segment", "facility_type", "current_balance", "initial_stage"]
        ].copy()
        num_cols = (
            "ecl_12m",
            "ecl_lifetime",
            "cecl_ecl",
            "ifrs9_ecl_static",
            "ifrs9_ecl",
            "ifrs9_cliff_impact",
            "cecl_minus_ifrs9",
            "pd_12m_pit",
            "pd_lifetime_pit",
        )
        for col in num_cols:
            weighted_loans[col] = 0.0
        weighted_loans["migrated_1_to_2_prob"] = 0.0
        weighted_loans["stage1_balance_weighted"] = 0.0
        weighted_loans["stage2_balance_weighted"] = 0.0
        weighted_loans["stage3_balance_weighted"] = 0.0

        for name in VALID_SCENARIOS:
            w = weight_map[name]
            sdf = scenario_outputs[name].loan_ecl
            for col in num_cols:
                weighted_loans[col] += w * sdf[col].to_numpy(dtype=float)
            bal = sdf["current_balance"].to_numpy(dtype=float)
            weighted_loans["migrated_1_to_2_prob"] += w * sdf["migrated_1_to_2"].to_numpy(
                dtype=float
            )
            weighted_loans["stage1_balance_weighted"] += w * np.where(
                sdf["stressed_stage"] == 1, bal, 0.0
            )
            weighted_loans["stage2_balance_weighted"] += w * np.where(
                sdf["stressed_stage"] == 2, bal, 0.0
            )
            weighted_loans["stage3_balance_weighted"] += w * np.where(
                sdf["stressed_stage"] == 3, bal, 0.0
            )

        for col in num_cols:
            weighted_loans[col] = np.round(weighted_loans[col], 4 if "pd_" in col else 2)

        # 4. Assemble summary, segment attribution, and stage attribution tables.
        summary_rows = [
            _summarize_loan_ecl("ttc_baseline", ttc_out.loan_ecl, ttc_out.loan_ecl),
        ]
        seg_frames = [
            _build_segment_attribution("ttc_baseline", ttc_out.loan_ecl, ttc_out.loan_ecl)
        ]
        stage_frames = [_build_stage_attribution("ttc_baseline", ttc_out.loan_ecl)]

        loan_level_results: dict[str, pd.DataFrame] = {"ttc_baseline": ttc_out.loan_ecl}
        quarterly_losses: dict[ScenarioName, pd.DataFrame] = {}
        trans_mats: dict[ScenarioName, pd.DataFrame] = {}

        for name in VALID_SCENARIOS:
            out = scenario_outputs[name]
            summary_rows.append(_summarize_loan_ecl(name, out.loan_ecl, ttc_out.loan_ecl))
            seg_frames.append(_build_segment_attribution(name, out.loan_ecl, ttc_out.loan_ecl))
            stage_frames.append(_build_stage_attribution(name, out.loan_ecl))
            loan_level_results[name] = out.loan_ecl
            quarterly_losses[name] = out.quarterly_losses
            trans_mats[name] = out.transition_matrices

        # Add weighted summary row (with probability-weighted migrated balance).
        w_summary = _summarize_loan_ecl("weighted", weighted_loans, ttc_out.loan_ecl)
        w_migrated_bal = float(
            (weighted_loans["migrated_1_to_2_prob"] * weighted_loans["current_balance"]).sum()
        )
        total_bal = float(weighted_loans["current_balance"].sum())
        w_summary["migrated_1_to_2_balance"] = round(w_migrated_bal, 2)
        w_summary["migrated_1_to_2_share_pct"] = (
            round(100.0 * w_migrated_bal / total_bal, 2) if total_bal > 0 else 0.0
        )
        summary_rows.append(w_summary)
        seg_frames.append(_build_segment_attribution("weighted", weighted_loans, ttc_out.loan_ecl))
        loan_level_results["weighted"] = weighted_loans

        return ACLEngineResult(
            scenario_summary=pd.DataFrame(summary_rows),
            segment_attribution=pd.concat(seg_frames, ignore_index=True),
            stage_attribution=pd.concat(stage_frames, ignore_index=True),
            loan_level_results=loan_level_results,
            quarterly_expected_losses=quarterly_losses,
            transition_matrices=trans_mats,
            weights=active_weights,
        )
