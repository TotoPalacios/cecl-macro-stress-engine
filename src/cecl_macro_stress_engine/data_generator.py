"""Synthetic institutional loan portfolio generator and DuckDB/Parquet storage layer.

Generates realistic retail, auto, and SME/commercial loan tapes with origination vintages,
FICO and internal rating migration, balances, amortization, revolving commitments, APRs,
and IFRS 9 initial staging. Provides DuckDB and Parquet persistence and analytical queries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Self

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SegmentName = Literal["consumer_unsecured", "auto", "sme_commercial"]

VALID_SEGMENTS: tuple[SegmentName, ...] = (
    "consumer_unsecured",
    "auto",
    "sme_commercial",
)

# Internal credit rating grades R1 (lowest risk) through R7 (highest non-default risk).
RATING_GRADES: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5", "R6", "R7")

# Baseline 12-month through-the-cycle (TTC) PD by internal rating grade (annualized).
RATING_BASE_PD_12M: dict[str, float] = {
    "R1": 0.0025,
    "R2": 0.0060,
    "R3": 0.0125,
    "R4": 0.0250,
    "R5": 0.0500,
    "R6": 0.0950,
    "R7": 0.1750,
}

# Segment risk multipliers applied to baseline rating PD.
SEGMENT_PD_MULTIPLIER: dict[SegmentName, float] = {
    "consumer_unsecured": 1.25,
    "auto": 0.85,
    "sme_commercial": 1.05,
}

# Baseline through-the-cycle LGD by collateral type.
COLLATERAL_BASE_LGD: dict[str, float] = {
    "unsecured": 0.72,
    "vehicle": 0.42,
    "equipment": 0.48,
    "commercial_real_estate": 0.34,
}

# Historical approximate policy rate backdrop by calendar year for realistic vintage APRs.
VINTAGE_BASE_RATE_BY_YEAR: dict[int, float] = {
    2020: 0.0050,
    2021: 0.0025,
    2022: 0.0225,
    2023: 0.0500,
    2024: 0.0510,
    2025: 0.0435,
    2026: 0.0410,
}

LOAN_TAPE_COLUMNS: tuple[str, ...] = (
    "loan_id",
    "segment",
    "facility_type",
    "collateral_type",
    "origination_quarter",
    "as_of_quarter",
    "loan_age_quarters",
    "original_term_quarters",
    "remaining_term_quarters",
    "origination_fico",
    "current_fico",
    "origination_rating",
    "current_rating",
    "rating_notch_change",
    "days_past_due",
    "ifrs9_stage",
    "non_accrual",
    "original_balance",
    "current_balance",
    "credit_limit",
    "undrawn_commitment",
    "utilization_rate",
    "apr",
    "rate_type",
    "spread_over_base",
    "ltv",
    "ttc_pd_12m",
    "base_lgd",
)


@dataclass(frozen=True)
class PortfolioConfig:
    """Configuration for synthetic loan tape generation.

    Attributes:
        n_loans: Total number of loans in the portfolio.
        as_of_quarter: Reporting quarter string in ``YYYYQn`` format.
        seed: Random number generator seed for reproducibility.
        segment_weights: Portfolio composition weights across segments (must sum to 1.0).
        revolving_share: Share of revolving lines within each segment.
        sicr_notch_threshold: Internal rating notch deterioration triggering Stage 2.
        sicr_fico_drop_threshold: FICO drop from origination triggering Stage 2.
    """

    n_loans: int = 5000
    as_of_quarter: str = "2026Q4"
    seed: int = 42
    segment_weights: dict[SegmentName, float] = field(
        default_factory=lambda: {
            "consumer_unsecured": 0.40,
            "auto": 0.30,
            "sme_commercial": 0.30,
        }
    )
    revolving_share: dict[SegmentName, float] = field(
        default_factory=lambda: {
            "consumer_unsecured": 0.45,
            "auto": 0.00,
            "sme_commercial": 0.35,
        }
    )
    sicr_notch_threshold: int = 2
    sicr_fico_drop_threshold: int = 50

    def __post_init__(self) -> None:
        if self.n_loans <= 0:
            raise ValueError("n_loans must be a positive integer.")
        _parse_quarter(self.as_of_quarter)

        if set(self.segment_weights.keys()) != set(VALID_SEGMENTS):
            raise ValueError(f"segment_weights must specify exact keys: {VALID_SEGMENTS}.")
        if any(w < 0.0 for w in self.segment_weights.values()):
            raise ValueError("segment_weights cannot contain negative values.")
        total_weight = sum(self.segment_weights.values())
        if not np.isclose(total_weight, 1.0, atol=1e-6):
            raise ValueError(f"segment_weights must sum to 1.0, got {total_weight:.6f}.")

        for seg in VALID_SEGMENTS:
            share = self.revolving_share.get(seg, 0.0)
            if not (0.0 <= share <= 1.0):
                raise ValueError(f"revolving_share for {seg} must be in [0, 1], got {share}.")

        if self.sicr_notch_threshold < 1:
            raise ValueError("sicr_notch_threshold must be >= 1.")
        if self.sicr_fico_drop_threshold < 1:
            raise ValueError("sicr_fico_drop_threshold must be >= 1.")


def _parse_quarter(quarter_str: str) -> tuple[int, int]:
    """Parse a ``YYYYQn`` quarter label into ``(year, quarter)``."""
    if len(quarter_str) != 6 or quarter_str[4] != "Q":
        raise ValueError(f"Invalid quarter format '{quarter_str}'. Expected 'YYYYQn'.")
    year = int(quarter_str[:4])
    quarter = int(quarter_str[5])
    if quarter not in (1, 2, 3, 4):
        raise ValueError(f"Quarter must be between 1 and 4, got '{quarter_str}'.")
    return year, quarter


def _shift_quarter(quarter_str: str, delta_quarters: int) -> str:
    """Shift a ``YYYYQn`` quarter label by ``delta_quarters`` (positive or negative)."""
    year, quarter = _parse_quarter(quarter_str)
    total_q = year * 4 + (quarter - 1) + delta_quarters
    new_year, new_q_zero = divmod(total_q, 4)
    return f"{new_year}Q{new_q_zero + 1}"


def _fico_to_rating_index(fico: np.ndarray) -> np.ndarray:
    """Map FICO scores (540-850) to internal rating grade indices 0..6 (R1..R7)."""
    bins = np.array([580, 620, 660, 700, 740, 780])
    # Higher FICO -> lower index (R1 is index 0, R7 is index 6).
    bucket = np.digitize(fico, bins, right=False)
    return (len(RATING_GRADES) - 1) - bucket


def _amortized_balance_ratio(
    annual_rate: np.ndarray,
    original_term_q: np.ndarray,
    age_q: np.ndarray,
) -> np.ndarray:
    """Compute remaining principal fraction after ``age_q`` quarters of level-payment amortization."""
    r = np.maximum(annual_rate / 4.0, 1e-6)
    n = original_term_q.astype(float)
    k = np.minimum(age_q.astype(float), n - 1.0)
    factor_n = np.power(1.0 + r, n)
    factor_k = np.power(1.0 + r, k)
    ratio = (factor_n - factor_k) / np.maximum(factor_n - 1.0, 1e-9)
    return np.clip(ratio, 0.05, 1.0)


def _generate_segment_loans(
    segment: SegmentName,
    count: int,
    config: PortfolioConfig,
    rng: np.random.Generator,
    start_id: int,
) -> pd.DataFrame:
    """Generate synthetic loans for a single portfolio segment."""
    if count == 0:
        return pd.DataFrame(columns=LOAN_TAPE_COLUMNS)

    loan_ids = [f"LN-{idx:06d}" for idx in range(start_id, start_id + count)]
    rev_prob = config.revolving_share[segment]
    is_revolving = rng.random(count) < rev_prob
    facility_type = np.where(is_revolving, "revolving", "installment")

    if segment == "consumer_unsecured":
        collateral_type = np.full(count, "unsecured", dtype=object)
        orig_fico = np.clip(np.round(rng.normal(700, 62, count)), 540, 850).astype(int)
        inst_terms = rng.choice([12, 16, 20, 24], size=count, p=[0.25, 0.35, 0.30, 0.10])
        rev_terms = rng.choice([12, 16, 20], size=count, p=[0.40, 0.40, 0.20])
        original_term_q = np.where(is_revolving, rev_terms, inst_terms)
        orig_bal_base = np.round(np.exp(rng.normal(np.log(12_000), 0.55, count)), 2)
        credit_limit_base = np.round(np.exp(rng.normal(np.log(9_500), 0.60, count)), 2)
        base_spread = 0.065
        spread_per_notch = 0.021
        floating_prob_inst = 0.05
        ltv = np.zeros(count, dtype=float)
    elif segment == "auto":
        collateral_type = np.full(count, "vehicle", dtype=object)
        orig_fico = np.clip(np.round(rng.normal(715, 58, count)), 550, 850).astype(int)
        original_term_q = rng.choice([16, 20, 24, 28], size=count, p=[0.15, 0.35, 0.35, 0.15])
        orig_bal_base = np.round(np.exp(rng.normal(np.log(28_000), 0.38, count)), 2)
        credit_limit_base = orig_bal_base
        base_spread = 0.022
        spread_per_notch = 0.013
        floating_prob_inst = 0.02
        ltv = np.round(np.clip(rng.normal(0.92, 0.12, count), 0.55, 1.25), 4)
    else:  # sme_commercial
        collateral_type = rng.choice(
            ["commercial_real_estate", "equipment", "unsecured"],
            size=count,
            p=[0.45, 0.35, 0.20],
        )
        orig_fico = np.clip(np.round(rng.normal(725, 52, count)), 560, 850).astype(int)
        inst_terms = rng.choice([12, 20, 28, 40], size=count, p=[0.20, 0.35, 0.25, 0.20])
        rev_terms = rng.choice([8, 12, 16], size=count, p=[0.35, 0.45, 0.20])
        original_term_q = np.where(is_revolving, rev_terms, inst_terms)
        orig_bal_base = np.round(np.exp(rng.normal(np.log(180_000), 0.72, count)), 2)
        credit_limit_base = np.round(np.exp(rng.normal(np.log(220_000), 0.70, count)), 2)
        base_spread = 0.028
        spread_per_notch = 0.011
        floating_prob_inst = 0.45
        ltv = np.where(
            collateral_type == "unsecured",
            0.0,
            np.where(
                collateral_type == "commercial_real_estate",
                np.round(np.clip(rng.normal(0.68, 0.10, count), 0.35, 0.90), 4),
                np.round(np.clip(rng.normal(0.76, 0.11, count), 0.40, 1.00), 4),
            ),
        )

    # Loan age strictly less than original term so remaining_term_quarters >= 1.
    max_age = np.minimum(original_term_q - 1, 20)
    loan_age_q = np.array([int(rng.integers(0, m + 1)) for m in max_age], dtype=int)
    remaining_term_q = original_term_q - loan_age_q

    orig_quarters = [_shift_quarter(config.as_of_quarter, -int(age)) for age in loan_age_q]
    orig_years = np.array([int(q[:4]) for q in orig_quarters], dtype=int)
    vintage_base_rate = np.array(
        [VINTAGE_BASE_RATE_BY_YEAR.get(int(y), 0.040) for y in orig_years],
        dtype=float,
    )

    # Simulate realistic FICO drift since origination (slightly skewed toward mild deterioration).
    drift_scale = 12.0 + 3.2 * np.sqrt(loan_age_q.astype(float))
    fico_drift = rng.normal(-3.5, drift_scale, count)
    # Inject a realistic tail of distressed borrowers (~6% experiencing sharper score declines).
    distress_mask = rng.random(count) < 0.06
    fico_drift = np.where(distress_mask, fico_drift - rng.uniform(45.0, 115.0, count), fico_drift)
    current_fico = np.clip(np.round(orig_fico + fico_drift), 480, 850).astype(int)

    orig_rating_idx = _fico_to_rating_index(orig_fico)
    curr_rating_idx = _fico_to_rating_index(current_fico)
    rating_notch_change = curr_rating_idx - orig_rating_idx

    orig_rating = np.array([RATING_GRADES[i] for i in orig_rating_idx], dtype=object)
    curr_rating = np.array([RATING_GRADES[i] for i in curr_rating_idx], dtype=object)

    # Pricing: revolving lines are predominantly floating; installment loans depend on segment.
    is_floating = np.where(
        is_revolving,
        rng.random(count) < 0.85,
        rng.random(count) < floating_prob_inst,
    )
    rate_type = np.where(is_floating, "floating", "fixed")
    spread_over_base = np.round(
        np.clip(
            base_spread + spread_per_notch * orig_rating_idx + rng.normal(0.0, 0.006, count),
            0.010,
            0.240,
        ),
        4,
    )
    current_policy_rate = VINTAGE_BASE_RATE_BY_YEAR.get(
        _parse_quarter(config.as_of_quarter)[0], 0.041
    )
    apr = np.round(
        np.where(
            is_floating,
            current_policy_rate + spread_over_base,
            vintage_base_rate + spread_over_base,
        ),
        4,
    )

    # Balances and revolving commitments.
    amort_ratio = _amortized_balance_ratio(apr, original_term_q, loan_age_q)
    # Higher-risk revolving borrowers carry higher utilization rates.
    util_alpha = 1.6 + 0.45 * curr_rating_idx
    util_beta = np.maximum(4.8 - 0.55 * curr_rating_idx, 0.9)
    rev_util = np.clip(rng.beta(util_alpha, util_beta), 0.05, 0.98)

    original_balance = np.where(
        is_revolving,
        np.round(
            credit_limit_base * np.clip(rev_util * rng.uniform(0.85, 1.05, count), 0.05, 0.98),
            2,
        ),
        orig_bal_base,
    )
    current_balance = np.where(
        is_revolving,
        np.round(credit_limit_base * rev_util, 2),
        np.round(orig_bal_base * amort_ratio, 2),
    )
    # Closed-end installment loans cannot redraw amortized principal, so credit_limit
    # equals current_balance and undrawn_commitment is strictly 0.0.
    credit_limit = np.where(is_revolving, credit_limit_base, current_balance)
    undrawn_commitment = np.where(
        is_revolving,
        np.round(np.maximum(credit_limit - current_balance, 0.0), 2),
        0.0,
    )
    utilization_rate = np.round(
        np.divide(current_balance, credit_limit, out=np.zeros(count), where=credit_limit > 0),
        4,
    )

    # Delinquency (DPD) calibrated to current rating and score deterioration.
    risk_score = curr_rating_idx.astype(float) + np.maximum(rating_notch_change, 0) * 0.65
    p_90 = np.clip(0.0015 * np.exp(0.58 * risk_score), 0.001, 0.20)
    p_60 = np.clip(0.0030 * np.exp(0.48 * risk_score), 0.002, 0.16)
    p_30 = np.clip(0.0080 * np.exp(0.40 * risk_score), 0.005, 0.24)

    u_dpd = rng.random(count)
    days_past_due = np.zeros(count, dtype=int)
    days_past_due = np.where(u_dpd < p_90, rng.integers(90, 151, count), days_past_due)
    days_past_due = np.where(
        (u_dpd >= p_90) & (u_dpd < p_90 + p_60),
        rng.integers(60, 90, count),
        days_past_due,
    )
    days_past_due = np.where(
        (u_dpd >= p_90 + p_60) & (u_dpd < p_90 + p_60 + p_30),
        rng.integers(30, 60, count),
        days_past_due,
    )

    # IFRS 9 staging: Stage 3 (credit-impaired), Stage 2 (SICR), Stage 1 (performing).
    fico_drop = orig_fico - current_fico
    is_stage_3 = days_past_due >= 90
    is_stage_2 = (~is_stage_3) & (
        (days_past_due >= 30)
        | (rating_notch_change >= config.sicr_notch_threshold)
        | (fico_drop >= config.sicr_fico_drop_threshold)
    )
    ifrs9_stage = np.where(is_stage_3, 3, np.where(is_stage_2, 2, 1)).astype(int)
    non_accrual = is_stage_3

    # Baseline TTC 12-month PD and collateral-adjusted LGD.
    seg_pd_mult = SEGMENT_PD_MULTIPLIER[segment]
    base_pd_lookup = np.array([RATING_BASE_PD_12M[r] for r in curr_rating], dtype=float)
    ttc_pd_12m = np.round(np.clip(base_pd_lookup * seg_pd_mult, 0.0005, 0.45), 6)

    raw_lgd = np.array([COLLATERAL_BASE_LGD[c] for c in collateral_type], dtype=float)
    # Adjust secured LGD upward when LTV exceeds 80%, downward when well-collateralized.
    ltv_adjustment = np.where(ltv > 0.0, (ltv - 0.80) * 0.25, 0.0)
    base_lgd = np.round(np.clip(raw_lgd + ltv_adjustment, 0.15, 0.90), 4)

    return pd.DataFrame(
        {
            "loan_id": loan_ids,
            "segment": np.full(count, segment, dtype=object),
            "facility_type": facility_type,
            "collateral_type": collateral_type,
            "origination_quarter": orig_quarters,
            "as_of_quarter": np.full(count, config.as_of_quarter, dtype=object),
            "loan_age_quarters": loan_age_q,
            "original_term_quarters": original_term_q,
            "remaining_term_quarters": remaining_term_q,
            "origination_fico": orig_fico,
            "current_fico": current_fico,
            "origination_rating": orig_rating,
            "current_rating": curr_rating,
            "rating_notch_change": rating_notch_change,
            "days_past_due": days_past_due,
            "ifrs9_stage": ifrs9_stage,
            "non_accrual": non_accrual,
            "original_balance": original_balance,
            "current_balance": current_balance,
            "credit_limit": credit_limit,
            "undrawn_commitment": undrawn_commitment,
            "utilization_rate": utilization_rate,
            "apr": apr,
            "rate_type": rate_type,
            "spread_over_base": spread_over_base,
            "ltv": ltv,
            "ttc_pd_12m": ttc_pd_12m,
            "base_lgd": base_lgd,
        }
    )


def generate_loan_portfolio(config: PortfolioConfig | None = None) -> pd.DataFrame:
    """Generate a complete synthetic multi-segment loan portfolio DataFrame.

    Args:
        config: Optional ``PortfolioConfig`` specifying size, reporting quarter,
            segment mix, revolving shares, and random seed.

    Returns:
        A ``pd.DataFrame`` conforming to ``LOAN_TAPE_COLUMNS``.
    """
    cfg = config or PortfolioConfig()
    rng = np.random.default_rng(cfg.seed)

    weights = np.array([cfg.segment_weights[s] for s in VALID_SEGMENTS], dtype=float)
    raw_counts = np.floor(weights * cfg.n_loans).astype(int)
    remainder = cfg.n_loans - int(raw_counts.sum())
    if remainder > 0:
        fractional = (weights * cfg.n_loans) - raw_counts
        order = np.argsort(-fractional)
        for idx in order[:remainder]:
            raw_counts[idx] += 1

    frames: list[pd.DataFrame] = []
    next_id = 1
    for seg, seg_count in zip(VALID_SEGMENTS, raw_counts, strict=True):
        frames.append(_generate_segment_loans(seg, int(seg_count), cfg, rng, next_id))
        next_id += int(seg_count)

    portfolio = pd.concat(frames, ignore_index=True)
    return portfolio.loc[:, list(LOAN_TAPE_COLUMNS)]


def save_portfolio_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist a loan portfolio DataFrame to a Parquet file via PyArrow."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, output_path, compression="snappy")
    return output_path


def load_portfolio_parquet(path: str | Path) -> pd.DataFrame:
    """Load a loan portfolio DataFrame from a Parquet file via PyArrow."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Portfolio Parquet file not found: {input_path}")
    return pq.read_table(input_path).to_pandas()


class PortfolioStore:
    """DuckDB-backed analytical store for loan tapes and Parquet persistence."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_target = ":memory:" if db_path is None else str(Path(db_path))
        self.con = duckdb.connect(self._db_target)

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        self.con.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def write_loans(self, df: pd.DataFrame, table_name: str = "loans") -> int:
        """Create or replace a DuckDB table from a loan portfolio DataFrame."""
        arrow_table = pa.Table.from_pandas(df, preserve_index=False)
        self.con.register("_incoming_loans", arrow_table)
        self.con.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM _incoming_loans")
        self.con.unregister("_incoming_loans")
        row_count = self.con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
        return int(row_count[0]) if row_count is not None else 0

    def load_parquet_into_table(
        self,
        parquet_path: str | Path,
        table_name: str = "loans",
    ) -> int:
        """Load a Parquet file directly into a DuckDB table."""
        path_str = Path(parquet_path).as_posix()
        self.con.execute(
            f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM read_parquet(?)",
            [path_str],
        )
        row_count = self.con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
        return int(row_count[0]) if row_count is not None else 0

    def export_parquet(self, output_path: str | Path, table_name: str = "loans") -> Path:
        """Export a DuckDB loan table directly to Parquet."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.con.execute(
            f"COPY {table_name} TO ? (FORMAT PARQUET, COMPRESSION SNAPPY)",
            [dest.as_posix()],
        )
        return dest

    def query(self, sql: str) -> pd.DataFrame:
        """Execute an arbitrary SQL query and return results as a DataFrame."""
        return self.con.execute(sql).df()

    def summary_by_segment(self, table_name: str = "loans") -> pd.DataFrame:
        """Return exposure, pricing, and credit quality metrics grouped by segment."""
        sql = f"""
        SELECT
            segment,
            COUNT(*) AS loan_count,
            ROUND(SUM(current_balance), 2) AS total_balance,
            ROUND(SUM(undrawn_commitment), 2) AS total_undrawn,
            ROUND(SUM(current_balance * apr) / NULLIF(SUM(current_balance), 0), 4) AS wa_apr,
            ROUND(SUM(current_balance * current_fico) / NULLIF(SUM(current_balance), 0), 1)
                AS wa_fico,
            ROUND(SUM(current_balance * ttc_pd_12m) / NULLIF(SUM(current_balance), 0), 4)
                AS wa_ttc_pd_12m,
            ROUND(SUM(current_balance * base_lgd) / NULLIF(SUM(current_balance), 0), 4)
                AS wa_base_lgd,
            ROUND(AVG(CASE WHEN ifrs9_stage = 2 THEN 1.0 ELSE 0.0 END), 4) AS stage2_loan_share,
            ROUND(AVG(CASE WHEN ifrs9_stage = 3 THEN 1.0 ELSE 0.0 END), 4) AS stage3_loan_share
        FROM {table_name}
        GROUP BY segment
        ORDER BY total_balance DESC
        """
        return self.query(sql)

    def summary_by_stage(self, table_name: str = "loans") -> pd.DataFrame:
        """Return loan counts and balances grouped by IFRS 9 stage."""
        sql = f"""
        SELECT
            ifrs9_stage,
            COUNT(*) AS loan_count,
            ROUND(SUM(current_balance), 2) AS total_balance,
            ROUND(
                SUM(current_balance) / NULLIF(SUM(SUM(current_balance)) OVER (), 0),
                4
            ) AS balance_share,
            ROUND(SUM(current_balance * ttc_pd_12m) / NULLIF(SUM(current_balance), 0), 4)
                AS wa_ttc_pd_12m,
            ROUND(AVG(days_past_due), 1) AS avg_dpd
        FROM {table_name}
        GROUP BY ifrs9_stage
        ORDER BY ifrs9_stage
        """
        return self.query(sql)

    def summary_by_vintage(self, table_name: str = "loans") -> pd.DataFrame:
        """Return origination vintage rollups ordered chronologically."""
        sql = f"""
        SELECT
            origination_quarter,
            COUNT(*) AS loan_count,
            ROUND(SUM(original_balance), 2) AS total_original_balance,
            ROUND(SUM(current_balance), 2) AS total_current_balance,
            ROUND(SUM(current_balance * apr) / NULLIF(SUM(current_balance), 0), 4) AS wa_apr,
            ROUND(AVG(rating_notch_change), 3) AS avg_notch_migration
        FROM {table_name}
        GROUP BY origination_quarter
        ORDER BY origination_quarter
        """
        return self.query(sql)
