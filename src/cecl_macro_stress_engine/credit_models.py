"""Credit risk term-structure models: PIT PD, downturn LGD, EAD, and IFRS 9 staging.

Provides vectorized loan-level quarterly projections for:
- Marginal and cumulative Point-in-Time (PIT) PDs with vintage seasoning and R&S reversion.
- Downturn-adjusted LGD curves with macro and collateral haircut sensitivities.
- EAD schedules combining amortization, rate-sensitive CPR prepayments, and revolving CCFs.
- IFRS 9 SICR stage evaluation and macro-sensitive 3x3 Stage 1/2/3 transition matrices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from cecl_macro_stress_engine.data_generator import VALID_SEGMENTS, SegmentName

# Systematic macro cyclicality beta by internal rating grade (R1 resilient, R7 highly cyclical).
RATING_MACRO_BETA: dict[str, float] = {
    "R1": 0.65,
    "R2": 0.75,
    "R3": 0.88,
    "R4": 1.00,
    "R5": 1.12,
    "R6": 1.22,
    "R7": 1.30,
}


@dataclass(frozen=True)
class CreditModelConfig:
    """Parameters governing PD seasoning, LGD downturns, EAD behavior, and IFRS 9 SICR.

    Attributes:
        base_cpr_by_segment: Baseline annual Conditional Prepayment Rate for installment loans.
        cpr_rate_sensitivity: Annual CPR shift per 1 pp market rate drop below starting rate.
        ccf_by_segment_stage: Credit Conversion Factors for undrawn revolving lines by stage.
        ccf_macro_uplift_per_unemp_pp: Additive CCF uplift per 1 pp unemployment above neutral.
        collateral_lgd_haircut_per_unemp_pp: Additive LGD collateral haircut per 1 pp stress.
        neutral_unemployment_rate: Long-run neutral unemployment benchmark (pp).
        sicr_pd_ratio_threshold: Relative 12m PD multiple triggering Stage 2 (e.g., 2.0x).
        sicr_pd_abs_bps_threshold: Absolute 12m PD increase (bps) triggering Stage 2.
        sicr_pd_min_floor_bps: Low-credit-risk floor (bps) before relative doubling applies.
        sicr_dpd_threshold: Delinquency backstop (days past due) triggering Stage 2.
        sicr_notch_threshold: Internal rating notch deterioration triggering Stage 2.
        sicr_fico_drop_threshold: FICO drop from origination triggering Stage 2.
        cure_pd_ratio_threshold: Max PD ratio allowing a non-delinquent Stage 2 loan to cure.
        reversion_quarters: Straight-line reversion quarters to TTC beyond R&S macro horizon.
    """

    base_cpr_by_segment: dict[SegmentName, float] = field(
        default_factory=lambda: {
            "consumer_unsecured": 0.12,
            "auto": 0.14,
            "sme_commercial": 0.08,
        }
    )
    cpr_rate_sensitivity: float = 0.015
    ccf_by_segment_stage: dict[SegmentName, dict[int, float]] = field(
        default_factory=lambda: {
            "consumer_unsecured": {1: 0.55, 2: 0.75, 3: 0.90},
            "auto": {1: 0.00, 2: 0.00, 3: 0.00},
            "sme_commercial": {1: 0.45, 2: 0.68, 3: 0.85},
        }
    )
    ccf_macro_uplift_per_unemp_pp: float = 0.015
    collateral_lgd_haircut_per_unemp_pp: dict[str, float] = field(
        default_factory=lambda: {
            "unsecured": 0.000,
            "vehicle": 0.012,
            "equipment": 0.014,
            "commercial_real_estate": 0.020,
        }
    )
    neutral_unemployment_rate: float = 4.20
    sicr_pd_ratio_threshold: float = 2.0
    sicr_pd_abs_bps_threshold: float = 200.0
    sicr_pd_min_floor_bps: float = 200.0
    sicr_dpd_threshold: int = 30
    sicr_notch_threshold: int = 2
    sicr_fico_drop_threshold: int = 50
    cure_pd_ratio_threshold: float = 1.15
    reversion_quarters: int = 4

    def __post_init__(self) -> None:
        if self.sicr_pd_ratio_threshold <= 1.0:
            raise ValueError("sicr_pd_ratio_threshold must be > 1.0.")
        if self.sicr_pd_abs_bps_threshold <= 0.0:
            raise ValueError("sicr_pd_abs_bps_threshold must be positive.")
        if self.reversion_quarters < 1:
            raise ValueError("reversion_quarters must be >= 1.")


@dataclass(frozen=True)
class PDTermStructure:
    """Loan-by-quarter PIT PD matrices and summary horizons."""

    conditional_pd: np.ndarray
    marginal_pd: np.ndarray
    cumulative_pd: np.ndarray
    survival_prob: np.ndarray
    active_mask: np.ndarray
    pd_12m_pit: np.ndarray
    pd_lifetime_pit: np.ndarray


def _extend_macro_series(
    values: np.ndarray,
    total_quarters: int,
    neutral_value: float,
    reversion_quarters: int,
) -> np.ndarray:
    """Extend an R&S macro series to ``total_quarters`` via straight-line reversion to neutral."""
    horizon = len(values)
    if total_quarters <= horizon:
        return values[:total_quarters].astype(float)

    out = np.empty(total_quarters, dtype=float)
    out[:horizon] = values
    terminal = float(values[-1])
    for step in range(1, total_quarters - horizon + 1):
        weight = min(step / float(reversion_quarters), 1.0)
        out[horizon + step - 1] = terminal + weight * (neutral_value - terminal)
    return out


def _build_segment_macro_arrays(
    macro_projections: pd.DataFrame,
    total_quarters: int,
    config: CreditModelConfig,
) -> dict[SegmentName, dict[str, np.ndarray]]:
    """Extract and R&S-revert segment macro arrays to length ``total_quarters``."""
    result: dict[SegmentName, dict[str, np.ndarray]] = {}
    for seg in VALID_SEGMENTS:
        seg_df = macro_projections.loc[macro_projections["segment"] == seg].sort_values(
            "quarter_index"
        )
        if seg_df.empty:
            raise ValueError(f"macro_projections missing rows for segment '{seg}'.")

        rev_q = config.reversion_quarters
        result[seg] = {
            "pd_logit_shift": _extend_macro_series(
                seg_df["pd_logit_shift"].to_numpy(dtype=float), total_quarters, 0.0, rev_q
            ),
            "lgd_logit_shift": _extend_macro_series(
                seg_df["lgd_logit_shift"].to_numpy(dtype=float), total_quarters, 0.0, rev_q
            ),
            "pd_multiplier": _extend_macro_series(
                seg_df["pd_multiplier"].to_numpy(dtype=float), total_quarters, 1.0, rev_q
            ),
            "lgd_multiplier": _extend_macro_series(
                seg_df["lgd_multiplier"].to_numpy(dtype=float), total_quarters, 1.0, rev_q
            ),
            "cure_rate": _extend_macro_series(
                seg_df["predicted_cure_rate"].to_numpy(dtype=float),
                total_quarters,
                float(seg_df["predicted_cure_rate"].iloc[-1]),
                rev_q,
            ),
            "unemployment_rate": _extend_macro_series(
                seg_df["unemployment_rate"].to_numpy(dtype=float),
                total_quarters,
                config.neutral_unemployment_rate,
                rev_q,
            ),
            "fed_funds_rate": _extend_macro_series(
                seg_df["fed_funds_rate"].to_numpy(dtype=float),
                total_quarters,
                3.25,
                rev_q,
            ),
        }
    return result


def seasoning_multiplier(
    age_quarters: np.ndarray,
    segment: SegmentName,
) -> np.ndarray:
    """Compute hump-shaped vintage seasoning PD multiplier as a function of loan age (quarters)."""
    age = np.maximum(age_quarters.astype(float), 0.0)
    if segment == "consumer_unsecured":
        peak_age, peak_lift, floor = 5.0, 0.22, 0.68
    elif segment == "auto":
        peak_age, peak_lift, floor = 6.5, 0.20, 0.64
    else:  # sme_commercial
        peak_age, peak_lift, floor = 8.5, 0.18, 0.74

    # Smooth gamma-like hump peaking at peak_age, then decaying toward mature floor.
    ratio = (age + 1.0) / (peak_age + 1.0)
    hump = ratio * np.exp(1.0 - ratio)
    return np.clip(floor + (1.0 - floor + peak_lift) * hump, 0.50, 1.35)


def project_pd_term_structure(
    loans_df: pd.DataFrame,
    macro_projections: pd.DataFrame,
    total_quarters: int | None = None,
    config: CreditModelConfig | None = None,
    apply_macro: bool = True,
) -> PDTermStructure:
    """Compute loan-by-quarter marginal and cumulative PIT PD term structures.

    Args:
        loans_df: Loan portfolio tape matching ``LOAN_TAPE_COLUMNS``.
        macro_projections: Output of ``MacroSatelliteSuite.project_scenario``.
        total_quarters: Number of projection quarters. Defaults to the maximum of the
            macro horizon and the longest ``remaining_term_quarters`` in ``loans_df``.
        config: Optional ``CreditModelConfig``.
        apply_macro: If ``False``, sets macro logit shifts to zero (pure TTC baseline).

    Returns:
        A ``PDTermStructure`` with ``(n_loans, total_quarters)`` matrices and summaries.
    """
    cfg = config or CreditModelConfig()
    n_loans = len(loans_df)
    if n_loans == 0:
        raise ValueError("loans_df cannot be empty.")

    macro_horizon = int(macro_projections["quarter_index"].max())
    max_rem = int(loans_df["remaining_term_quarters"].max())
    n_quarters = max(macro_horizon, max_rem) if total_quarters is None else int(total_quarters)
    if n_quarters < 1:
        raise ValueError("total_quarters must be >= 1.")

    seg_macro = _build_segment_macro_arrays(macro_projections, n_quarters, cfg)

    q_grid = np.arange(1, n_quarters + 1, dtype=int)[None, :]
    rem_terms = loans_df["remaining_term_quarters"].to_numpy(dtype=int)[:, None]
    loan_ages = loans_df["loan_age_quarters"].to_numpy(dtype=int)[:, None]
    active_mask = q_grid <= rem_terms

    ttc_pd_12m = np.clip(loans_df["ttc_pd_12m"].to_numpy(dtype=float), 1e-6, 0.95)
    base_q_pd = 1.0 - np.power(1.0 - ttc_pd_12m, 0.25)

    segments = loans_df["segment"].to_numpy()
    stages = loans_df["ifrs9_stage"].to_numpy(dtype=int)
    rating_betas = np.array(
        [RATING_MACRO_BETA.get(str(r), 1.0) for r in loans_df["current_rating"].to_numpy()],
        dtype=float,
    )

    conditional_pd = np.zeros((n_loans, n_quarters), dtype=float)
    for seg in VALID_SEGMENTS:
        seg_mask = segments == seg
        if not np.any(seg_mask):
            continue
        future_ages = loan_ages[seg_mask] + q_grid
        seas = seasoning_multiplier(future_ages, seg)
        q_pd_seas = np.clip(base_q_pd[seg_mask, None] * seas, 1e-6, 0.995)
        shift = (
            rating_betas[seg_mask, None] * seg_macro[seg]["pd_logit_shift"][None, :]
            if apply_macro
            else 0.0
        )
        conditional_pd[seg_mask] = expit(logit(q_pd_seas) + shift)

    # Zero out inactive quarters beyond contractual maturity.
    conditional_pd = np.where(active_mask, np.clip(conditional_pd, 0.0, 0.9999), 0.0)

    # Stage 3 (credit-impaired / >= 90 DPD) loans are already defaulted: PD = 1.0 at Q1.
    stage3_mask = stages == 3
    if np.any(stage3_mask):
        conditional_pd[stage3_mask, :] = 0.0
        conditional_pd[stage3_mask, 0] = 1.0

    # Survival probability entering quarter t: S_{t-1} = prod_{k < t} (1 - h_k).
    one_minus_h = 1.0 - conditional_pd
    cum_surv_end = np.cumprod(one_minus_h, axis=1)
    survival_enter = np.ones_like(conditional_pd)
    if n_quarters > 1:
        survival_enter[:, 1:] = cum_surv_end[:, :-1]

    marginal_pd = survival_enter * conditional_pd
    cumulative_pd = np.clip(1.0 - cum_surv_end, 0.0, 1.0)

    q_12m = min(4, n_quarters) - 1
    pd_12m_pit = cumulative_pd[:, q_12m]
    pd_lifetime_pit = cumulative_pd[:, -1]

    return PDTermStructure(
        conditional_pd=conditional_pd,
        marginal_pd=marginal_pd,
        cumulative_pd=cumulative_pd,
        survival_prob=cum_surv_end,
        active_mask=active_mask,
        pd_12m_pit=pd_12m_pit,
        pd_lifetime_pit=pd_lifetime_pit,
    )


def project_lgd_term_structure(
    loans_df: pd.DataFrame,
    macro_projections: pd.DataFrame,
    total_quarters: int | None = None,
    config: CreditModelConfig | None = None,
    apply_macro: bool = True,
) -> np.ndarray:
    """Project loan-by-quarter downturn-adjusted LGD curves bounded in [0.05, 0.98]."""
    cfg = config or CreditModelConfig()
    n_loans = len(loans_df)
    macro_horizon = int(macro_projections["quarter_index"].max())
    max_rem = int(loans_df["remaining_term_quarters"].max())
    n_quarters = max(macro_horizon, max_rem) if total_quarters is None else int(total_quarters)

    seg_macro = _build_segment_macro_arrays(macro_projections, n_quarters, cfg)

    base_lgd = np.clip(loans_df["base_lgd"].to_numpy(dtype=float), 0.05, 0.95)
    ltv = loans_df["ltv"].to_numpy(dtype=float)
    segments = loans_df["segment"].to_numpy()
    collaterals = loans_df["collateral_type"].to_numpy()

    haircut_rate = np.array(
        [cfg.collateral_lgd_haircut_per_unemp_pp.get(str(c), 0.0) for c in collaterals],
        dtype=float,
    )
    ltv_amp = np.where(ltv > 0.0, 1.0 + 0.50 * np.maximum(ltv - 0.80, 0.0), 0.0)

    lgd_mat = np.zeros((n_loans, n_quarters), dtype=float)
    for seg in VALID_SEGMENTS:
        seg_mask = segments == seg
        if not np.any(seg_mask):
            continue
        if apply_macro:
            lgd_shift = seg_macro[seg]["lgd_logit_shift"][None, :]
            unemp_stress = np.maximum(
                seg_macro[seg]["unemployment_rate"] - cfg.neutral_unemployment_rate,
                0.0,
            )[None, :]
            macro_lgd = expit(logit(base_lgd[seg_mask, None]) + lgd_shift)
            collateral_add = (
                haircut_rate[seg_mask, None] * ltv_amp[seg_mask, None] * unemp_stress
            )
            lgd_mat[seg_mask] = np.clip(macro_lgd + collateral_add, 0.05, 0.98)
        else:
            lgd_mat[seg_mask] = base_lgd[seg_mask, None]

    return lgd_mat


def project_ead_term_structure(
    loans_df: pd.DataFrame,
    macro_projections: pd.DataFrame,
    total_quarters: int | None = None,
    config: CreditModelConfig | None = None,
    stressed_stages: np.ndarray | None = None,
    apply_macro: bool = True,
) -> np.ndarray:
    """Project quarterly Exposure at Default (EAD) schedules for installment and revolving loans.

    - Installment loans: level-payment principal amortization adjusted by rate-sensitive
      Conditional Prepayment Rates (CPR).
    - Revolving lines: drawn balance plus stage- and macro-sensitive Credit Conversion Factor
      (CCF) applied to undrawn commitments.
    - Stage 3 loans: full current exposure (plus Stage 3 CCF on undrawn revolving lines) at Q1.
    """
    cfg = config or CreditModelConfig()
    n_loans = len(loans_df)
    macro_horizon = int(macro_projections["quarter_index"].max())
    max_rem = int(loans_df["remaining_term_quarters"].max())
    n_quarters = max(macro_horizon, max_rem) if total_quarters is None else int(total_quarters)

    seg_macro = _build_segment_macro_arrays(macro_projections, n_quarters, cfg)

    q_idx = np.arange(n_quarters, dtype=float)[None, :]  # 0-based start of quarter t
    rem_terms = loans_df["remaining_term_quarters"].to_numpy(dtype=float)[:, None]
    active_mask = (q_idx + 1.0) <= rem_terms

    curr_bal = loans_df["current_balance"].to_numpy(dtype=float)
    undrawn = loans_df["undrawn_commitment"].to_numpy(dtype=float)
    apr = loans_df["apr"].to_numpy(dtype=float)
    is_revolving = (loans_df["facility_type"].to_numpy() == "revolving")
    segments = loans_df["segment"].to_numpy()
    stages = (
        loans_df["ifrs9_stage"].to_numpy(dtype=int)
        if stressed_stages is None
        else np.asarray(stressed_stages, dtype=int)
    )

    ead_mat = np.zeros((n_loans, n_quarters), dtype=float)

    # 1. Installment loans: scheduled amortization + macro rate-sensitive CPR prepayment.
    inst_mask = ~is_revolving
    if np.any(inst_mask):
        r_q = np.maximum(apr[inst_mask, None] / 4.0, 1e-6)
        n_rem = rem_terms[inst_mask]
        k = np.minimum(q_idx, n_rem)
        factor_n = np.power(1.0 + r_q, n_rem)
        factor_k = np.power(1.0 + r_q, k)
        amort_factor = (factor_n - factor_k) / np.maximum(factor_n - 1.0, 1e-9)
        amort_factor = np.where(active_mask[inst_mask], np.clip(amort_factor, 0.0, 1.0), 0.0)

        prepay_surv = np.ones((int(np.sum(inst_mask)), n_quarters), dtype=float)
        inst_segs = segments[inst_mask]
        for seg in VALID_SEGMENTS:
            sub = inst_segs == seg
            if not np.any(sub):
                continue
            base_cpr = cfg.base_cpr_by_segment[seg]
            if apply_macro:
                ff = seg_macro[seg]["fed_funds_rate"]
                ff_drop = float(ff[0]) - ff
                cpr_path = np.clip(base_cpr + cfg.cpr_rate_sensitivity * ff_drop, 0.01, 0.45)
            else:
                cpr_path = np.full(n_quarters, base_cpr, dtype=float)
            sqm = 1.0 - np.power(1.0 - cpr_path, 0.25)
            surv = np.ones(n_quarters, dtype=float)
            if n_quarters > 1:
                surv[1:] = np.cumprod(1.0 - sqm[:-1])
            prepay_surv[sub] = surv[None, :]

        # Already-defaulted Stage 3 installment loans do not prepay.
        inst_stage3 = stages[inst_mask] == 3
        prepay_surv[inst_stage3, :] = 1.0

        ead_mat[inst_mask] = curr_bal[inst_mask, None] * amort_factor * prepay_surv

    # 2. Revolving facilities: drawn balance + CCF * undrawn commitment.
    if np.any(is_revolving):
        rev_indices = np.where(is_revolving)[0]
        for seg in VALID_SEGMENTS:
            seg_rev_idx = rev_indices[segments[rev_indices] == seg]
            if len(seg_rev_idx) == 0:
                continue
            ccf_map = cfg.ccf_by_segment_stage[seg]
            base_ccf = np.array([ccf_map[int(s)] for s in stages[seg_rev_idx]], dtype=float)
            if apply_macro:
                unemp_stress = np.maximum(
                    seg_macro[seg]["unemployment_rate"] - cfg.neutral_unemployment_rate,
                    0.0,
                )
                ccf_path = np.clip(
                    base_ccf[:, None] + cfg.ccf_macro_uplift_per_unemp_pp * unemp_stress[None, :],
                    0.0,
                    0.98,
                )
            else:
                ccf_path = np.repeat(base_ccf[:, None], n_quarters, axis=1)

            rev_ead = curr_bal[seg_rev_idx, None] + ccf_path * undrawn[seg_rev_idx, None]
            ead_mat[seg_rev_idx] = np.where(active_mask[seg_rev_idx], rev_ead, 0.0)

    return np.maximum(ead_mat, 0.0)


def evaluate_sicr_staging(
    loans_df: pd.DataFrame,
    pd_term_structure: PDTermStructure,
    config: CreditModelConfig | None = None,
) -> pd.DataFrame:
    """Evaluate IFRS 9 stressed staging using quantitative PD SICR and qualitative backstops.

    Stage assignment rules:
    - Stage 3: ``days_past_due >= 90`` or initially Stage 3 (credit-impaired).
    - Stage 2 (SICR): Not Stage 3 AND any of:
      * ``days_past_due >= sicr_dpd_threshold`` (30 DPD backstop),
      * ``rating_notch_change >= sicr_notch_threshold``,
      * ``origination_fico - current_fico >= sicr_fico_drop_threshold``,
      * Quantitative PD doubling (``stressed_pd_12m / ttc_pd_12m >= 2.0`` and
        ``stressed_pd_12m >= 50 bps``), OR absolute PD jump ``>= +200 bps``.
    - Cure (Stage 2 -> Stage 1): Initially Stage 2 loans with ``dpd < 30``, no severe rating
      or FICO trigger, and ``stressed_pd_12m / ttc_pd_12m <= cure_pd_ratio_threshold``.
    """
    cfg = config or CreditModelConfig()
    initial_stage = loans_df["ifrs9_stage"].to_numpy(dtype=int)
    dpd = loans_df["days_past_due"].to_numpy(dtype=int)
    notch_chg = loans_df["rating_notch_change"].to_numpy(dtype=int)
    fico_drop = (
        loans_df["origination_fico"].to_numpy(dtype=int)
        - loans_df["current_fico"].to_numpy(dtype=int)
    )
    ttc_pd_12m = np.clip(loans_df["ttc_pd_12m"].to_numpy(dtype=float), 1e-6, 0.99)
    rem_q_capped = np.minimum(loans_df["remaining_term_quarters"].to_numpy(dtype=float), 4.0)
    # Match TTC horizon to remaining quarters for loans maturing within 12 months.
    ttc_pd_matched = np.clip(1.0 - np.power(1.0 - ttc_pd_12m, rem_q_capped / 4.0), 1e-6, 0.99)
    stressed_pd_12m = pd_term_structure.pd_12m_pit

    pd_ratio = stressed_pd_12m / ttc_pd_matched
    pd_diff_bps = (stressed_pd_12m - ttc_pd_matched) * 10_000.0
    stressed_bps = stressed_pd_12m * 10_000.0

    quant_sicr = (
        (pd_ratio >= cfg.sicr_pd_ratio_threshold) & (stressed_bps >= cfg.sicr_pd_min_floor_bps)
    ) | (pd_diff_bps >= cfg.sicr_pd_abs_bps_threshold)

    qual_sicr = (
        (dpd >= cfg.sicr_dpd_threshold)
        | (notch_chg >= cfg.sicr_notch_threshold)
        | (fico_drop >= cfg.sicr_fico_drop_threshold)
    )

    is_stage_3 = (initial_stage == 3) | (dpd >= 90)
    # Non-delinquent Stage 2 loans without hard qualitative deterioration can cure when PD eases.
    can_cure = (
        (initial_stage == 2)
        & (~is_stage_3)
        & (dpd < cfg.sicr_dpd_threshold)
        & (notch_chg < cfg.sicr_notch_threshold)
        & (fico_drop < cfg.sicr_fico_drop_threshold)
        & (pd_ratio <= cfg.cure_pd_ratio_threshold)
    )

    is_stage_2 = (~is_stage_3) & (
        quant_sicr | qual_sicr | ((initial_stage == 2) & (~can_cure))
    )
    stressed_stage = np.where(is_stage_3, 3, np.where(is_stage_2, 2, 1)).astype(int)

    migrated_1_to_2 = (initial_stage == 1) & (stressed_stage == 2)
    cured_2_to_1 = (initial_stage == 2) & (stressed_stage == 1)
    labels = [f"S{i}->S{s}" for i, s in zip(initial_stage, stressed_stage, strict=True)]

    return pd.DataFrame(
        {
            "loan_id": loans_df["loan_id"].to_numpy(),
            "segment": loans_df["segment"].to_numpy(),
            "current_balance": loans_df["current_balance"].to_numpy(dtype=float),
            "initial_stage": initial_stage,
            "stressed_stage": stressed_stage,
            "ttc_pd_12m": np.round(ttc_pd_12m, 6),
            "stressed_pd_12m": np.round(stressed_pd_12m, 6),
            "pd_ratio": np.round(pd_ratio, 4),
            "pd_diff_bps": np.round(pd_diff_bps, 2),
            "sicr_triggered": quant_sicr | qual_sicr,
            "migrated_1_to_2": migrated_1_to_2,
            "cured_2_to_1": cured_2_to_1,
            "migration_label": labels,
        }
    )


def compute_stage_transition_matrices(
    macro_projections: pd.DataFrame,
    stage3_cure_rate: float = 0.0,
) -> pd.DataFrame:
    """Compute quarterly macro-sensitive 3x3 IFRS 9 Stage 1/2/3 Markov transition matrices.

    Each row represents a segment-quarter transition matrix with row sums equal to 1.0:
    ``p_11 + p_12 + p_13 = 1``, ``p_21 + p_22 + p_23 = 1``, ``p_31 + p_32 + p_33 = 1``.
    """
    if not (0.0 <= stage3_cure_rate <= 0.25):
        raise ValueError("stage3_cure_rate must be between 0.0 and 0.25.")

    base_s1_to_s2: dict[SegmentName, float] = {
        "consumer_unsecured": 0.032,
        "auto": 0.025,
        "sme_commercial": 0.028,
    }

    records: list[dict[str, object]] = []
    for row in macro_projections.itertuples(index=False):
        seg: SegmentName = row.segment  # type: ignore[assignment]
        q_pd = float(row.predicted_quarterly_pd)
        pd_mult = float(row.pd_multiplier)
        cure_rate = float(row.predicted_cure_rate)
        cure_mult = float(row.cure_multiplier)

        # Stage 1 transitions: default hazard, macro-amplified SICR migration, and retention.
        p_13 = float(np.clip(q_pd * 0.60, 0.0002, 0.25))
        p_12 = float(np.clip(base_s1_to_s2[seg] * np.power(max(pd_mult, 0.1), 1.15), 0.005, 0.45))
        if p_12 + p_13 > 0.95:
            scale = 0.95 / (p_12 + p_13)
            p_12 *= scale
            p_13 *= scale
        p_11 = 1.0 - p_12 - p_13

        # Stage 2 transitions: satellite cure rate to Stage 1, elevated default rate to Stage 3.
        p_23 = float(np.clip(q_pd * 4.0, 0.005, 0.55))
        p_21 = float(np.clip(cure_rate, 0.01, 0.50))
        if p_21 + p_23 > 0.95:
            scale = 0.95 / (p_21 + p_23)
            p_21 *= scale
            p_23 *= scale
        p_22 = 1.0 - p_21 - p_23

        # Stage 3 transitions: absorbing credit-impaired by default (optional small cure to S2).
        p_31 = 0.0
        p_32 = float(np.clip(stage3_cure_rate * cure_mult, 0.0, 0.25))
        p_33 = 1.0 - p_31 - p_32

        records.append(
            {
                "quarter_index": int(row.quarter_index),
                "quarter": row.quarter,
                "scenario": row.scenario,
                "segment": seg,
                "p_11": round(p_11, 6),
                "p_12": round(p_12, 6),
                "p_13": round(p_13, 6),
                "p_21": round(p_21, 6),
                "p_22": round(p_22, 6),
                "p_23": round(p_23, 6),
                "p_31": round(p_31, 6),
                "p_32": round(p_32, 6),
                "p_33": round(p_33, 6),
            }
        )

    return pd.DataFrame(records)


def project_stage_distribution(
    initial_shares: tuple[float, float, float],
    transition_matrices: pd.DataFrame,
    segment: SegmentName,
) -> pd.DataFrame:
    """Propagate initial Stage 1/2/3 portfolio shares forward through quarterly Markov matrices."""
    vec = np.asarray(initial_shares, dtype=float)
    if vec.shape != (3,) or np.any(vec < 0.0) or not np.isclose(vec.sum(), 1.0, atol=1e-5):
        raise ValueError("initial_shares must be 3 non-negative floats summing to 1.0.")

    seg_tm = transition_matrices.loc[transition_matrices["segment"] == segment].sort_values(
        "quarter_index"
    )
    if seg_tm.empty:
        raise ValueError(f"No transition matrices found for segment '{segment}'.")

    rows: list[dict[str, object]] = []
    curr = vec.copy()
    for row in seg_tm.itertuples(index=False):
        mat = np.array(
            [
                [row.p_11, row.p_12, row.p_13],
                [row.p_21, row.p_22, row.p_23],
                [row.p_31, row.p_32, row.p_33],
            ],
            dtype=float,
        )
        # Re-normalize defensively for 6-decimal rounding precision.
        mat = mat / mat.sum(axis=1, keepdims=True)
        next_vec = curr @ mat
        rows.append(
            {
                "quarter_index": int(row.quarter_index),
                "quarter": row.quarter,
                "scenario": row.scenario,
                "segment": segment,
                "stage_1_share": round(float(next_vec[0]), 6),
                "stage_2_share": round(float(next_vec[1]), 6),
                "stage_3_share": round(float(next_vec[2]), 6),
                "flow_1_to_2": round(float(curr[0] * mat[0, 1]), 6),
                "flow_2_to_1": round(float(curr[1] * mat[1, 0]), 6),
                "flow_to_stage_3": round(float(curr[0] * mat[0, 2] + curr[1] * mat[1, 2]), 6),
            }
        )
        curr = next_vec

    return pd.DataFrame(rows)
