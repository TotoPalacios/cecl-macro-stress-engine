"""unit tests for the synthetic loan tape generator and DuckDB/Parquet store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cecl_macro_stress_engine.data_generator import (
    LOAN_TAPE_COLUMNS,
    RATING_GRADES,
    VALID_SEGMENTS,
    PortfolioConfig,
    PortfolioStore,
    generate_loan_portfolio,
    load_portfolio_parquet,
    save_portfolio_parquet,
)


def test_generate_loan_portfolio_schema_and_reproducibility() -> None:
    cfg = PortfolioConfig(n_loans=1200, as_of_quarter="2026Q4", seed=99)
    df1 = generate_loan_portfolio(cfg)
    df2 = generate_loan_portfolio(cfg)

    assert len(df1) == 1200
    assert tuple(df1.columns) == LOAN_TAPE_COLUMNS
    assert df1["loan_id"].is_unique
    pd.testing.assert_frame_equal(df1, df2)


def test_segment_mix_and_financial_invariants() -> None:
    cfg = PortfolioConfig(
        n_loans=2000,
        segment_weights={"consumer_unsecured": 0.50, "auto": 0.25, "sme_commercial": 0.25},
        seed=7,
    )
    df = generate_loan_portfolio(cfg)

    counts = df["segment"].value_counts().to_dict()
    assert counts == {"consumer_unsecured": 1000, "auto": 500, "sme_commercial": 500}
    assert set(df["origination_rating"]).issubset(set(RATING_GRADES))
    assert set(df["current_rating"]).issubset(set(RATING_GRADES))

    # term and balance invariants.
    assert (df["loan_age_quarters"] >= 0).all()
    assert (df["remaining_term_quarters"] >= 1).all()
    assert (df["loan_age_quarters"] + df["remaining_term_quarters"] == df["original_term_quarters"]).all()
    assert (df["current_balance"] > 0).all()
    assert (df["current_balance"] <= df["credit_limit"] + 1e-6).all()
    assert np.allclose(
        df["undrawn_commitment"],
        np.maximum(df["credit_limit"] - df["current_balance"], 0.0),
        atol=1e-2,
    )

    # installment loans amortize cleanly and have zero undrawn commitments.
    installment = df.loc[df["facility_type"] == "installment"]
    assert (installment["current_balance"] <= installment["original_balance"] + 1e-6).all()
    assert (installment["undrawn_commitment"] == 0.0).all()

    # auto segment has 0% revolving share by default and positive LTVs.
    auto = df.loc[df["segment"] == "auto"]
    assert (auto["facility_type"] == "installment").all()
    assert (auto["ltv"] > 0.0).all()

    # risk parameters stay strictly bounded.
    assert ((df["ttc_pd_12m"] > 0.0) & (df["ttc_pd_12m"] < 1.0)).all()
    assert ((df["base_lgd"] >= 0.15) & (df["base_lgd"] <= 0.90)).all()


def test_ifrs9_staging_and_sicr_rules() -> None:
    cfg = PortfolioConfig(n_loans=3000, seed=42)
    df = generate_loan_portfolio(cfg)

    stage_3 = df.loc[df["ifrs9_stage"] == 3]
    stage_2 = df.loc[df["ifrs9_stage"] == 2]
    stage_1 = df.loc[df["ifrs9_stage"] == 1]

    assert len(stage_1) > len(stage_2) > 0
    assert len(stage_3) > 0

    # stage 3 aligns with >= 90 DPD and non-accrual status.
    assert (stage_3["days_past_due"] >= 90).all()
    assert stage_3["non_accrual"].all()

    # stage 2 loans have DPD < 90 and meet at least one SICR trigger.
    assert (stage_2["days_past_due"] < 90).all()
    assert (~stage_2["non_accrual"]).all()
    sicr_trigger = (
        (stage_2["days_past_due"] >= 30)
        | (stage_2["rating_notch_change"] >= cfg.sicr_notch_threshold)
        | ((stage_2["origination_fico"] - stage_2["current_fico"]) >= cfg.sicr_fico_drop_threshold)
    )
    assert sicr_trigger.all()

    # stage 1 loans have no delinquency and no SICR deterioration.
    assert (stage_1["days_past_due"] < 30).all()
    assert (stage_1["rating_notch_change"] < cfg.sicr_notch_threshold).all()
    assert ((stage_1["origination_fico"] - stage_1["current_fico"]) < cfg.sicr_fico_drop_threshold).all()


def test_parquet_roundtrip_and_duckdb_store(tmp_path: Path) -> None:
    df = generate_loan_portfolio(PortfolioConfig(n_loans=600, seed=11))
    parquet_file = tmp_path / "portfolio.parquet"

    saved = save_portfolio_parquet(df, parquet_file)
    assert saved.exists()
    reloaded = load_portfolio_parquet(saved)
    assert len(reloaded) == len(df)
    assert np.isclose(reloaded["current_balance"].sum(), df["current_balance"].sum())

    db_file = tmp_path / "cecl.duckdb"
    with PortfolioStore(db_file) as store:
        inserted = store.write_loans(df)
        assert inserted == 600

        seg_summary = store.summary_by_segment()
        assert set(seg_summary["segment"]) == set(VALID_SEGMENTS)
        assert np.isclose(seg_summary["total_balance"].sum(), df["current_balance"].sum(), rtol=1e-5)

        stage_summary = store.summary_by_stage()
        assert set(stage_summary["ifrs9_stage"]).issubset({1, 2, 3})
        assert np.isclose(stage_summary["balance_share"].sum(), 1.0, atol=1e-3)

        vintage_summary = store.summary_by_vintage()
        assert len(vintage_summary) > 1
        assert vintage_summary["origination_quarter"].is_monotonic_increasing

        exported = store.export_parquet(tmp_path / "duckdb_export.parquet")
        assert exported.exists()
        reloaded_count = store.load_parquet_into_table(exported, table_name="loans_copy")
        assert reloaded_count == 600


def test_portfolio_config_validation() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        PortfolioConfig(n_loans=0)
    with pytest.raises(ValueError, match="sum to 1.0"):
        PortfolioConfig(
            segment_weights={"consumer_unsecured": 0.5, "auto": 0.5, "sme_commercial": 0.5}
        )
    with pytest.raises(ValueError, match="Invalid quarter format"):
        PortfolioConfig(as_of_quarter="2026-Q4")
