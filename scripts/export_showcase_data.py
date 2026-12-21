"""Export precomputed JSON snapshots for the static GitHub Pages showcase.

Runs the exact calibrated benchmark configuration from README.md:
- PortfolioConfig(n_loans=5000, seed=42)
- PnLConfig(rollforward_quarters=12)
- ScenarioWeights(base=0.50, adverse=0.35, severe=0.15)
- ModelValidationSuite() (default historical panel seed=123)

All figures are computed directly by the Python engine; no metrics are hardcoded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cecl_macro_stress_engine import (
    CreditModelConfig,
    ModelValidationSuite,
    PnLConfig,
    PnLRollForwardEngine,
    PortfolioConfig,
    ScenarioWeights,
    generate_all_scenarios,
    generate_loan_portfolio,
    project_stage_distribution,
)


def _df_to_records(df: pd.DataFrame, round_digits: int = 6) -> list[dict[str, Any]]:
    """Convert a DataFrame to JSON-safe list of dicts with clean rounding."""
    clean = df.copy()
    for col in clean.columns:
        if pd.api.types.is_float_dtype(clean[col]):
            clean[col] = clean[col].round(round_digits)
    return json.loads(clean.to_json(orient="records"))


def build_snapshot() -> dict[str, Any]:
    """Run the full CECL/IFRS 9 stress engine and MRM suite and return a JSON-ready dict."""
    portfolio_cfg = PortfolioConfig(n_loans=5000, seed=42)
    pnl_cfg = PnLConfig(rollforward_quarters=12)
    weights = ScenarioWeights(base=0.50, adverse=0.35, severe=0.15)
    credit_cfg = CreditModelConfig()
    horizon_quarters = 20

    loans = generate_loan_portfolio(portfolio_cfg)
    scenarios = generate_all_scenarios(horizon_quarters=horizon_quarters)

    engine = PnLRollForwardEngine(
        pnl_config=pnl_cfg,
        weights=weights,
        credit_config=credit_cfg,
    )
    pnl_result = engine.run(loans, horizon_quarters=horizon_quarters)
    acl_result = pnl_result.acl_engine_result

    validation_suite = ModelValidationSuite(
        pnl_config=pnl_cfg,
        weights=weights,
        credit_config=credit_cfg,
    )
    validation_result = validation_suite.run(loans, horizon_quarters=horizon_quarters)

    # Portfolio summary
    total_balance = float(loans["current_balance"].sum())
    total_committed = float(loans["credit_limit"].sum())
    segment_mix = (
        loans.groupby("segment", as_index=False)
        .agg(
            loan_count=("loan_id", "count"),
            drawn_balance=("current_balance", "sum"),
            avg_apr=("apr", "mean"),
            avg_ttc_pd=("ttc_pd_12m", "mean"),
            avg_ttc_lgd=("base_lgd", "mean"),
        )
        .sort_values("drawn_balance", ascending=False)
    )
    segment_mix["balance_share_pct"] = (segment_mix["drawn_balance"] / total_balance) * 100.0

    # Macro paths (full 20Q)
    macro_paths: dict[str, list[dict[str, Any]]] = {}
    for scen_name, macro_df in scenarios.items():
        cols = [
            "quarter_index",
            "unemployment_rate",
            "fed_funds_rate",
            "cpi_yoy",
        ]
        present = [c for c in cols if c in macro_df.columns]
        macro_paths[scen_name] = _df_to_records(macro_df[present], round_digits=4)

    # Markov stage migration projections per scenario (balance-weighted across segments, 12Q)
    seg_balances = loans.groupby("segment")["current_balance"].sum().to_dict()
    stage_migrations: dict[str, list[dict[str, Any]]] = {}
    for scen_name in ("base", "adverse", "severe"):
        tm_df = acl_result.transition_matrices[scen_name]
        weighted_proj: pd.DataFrame | None = None
        for seg_name, seg_bal in seg_balances.items():
            seg_loans = loans[loans["segment"] == seg_name]
            bal_by_stage = seg_loans.groupby("ifrs9_stage")["current_balance"].sum()
            seg_initial = (
                float(bal_by_stage.get(1, 0.0) / seg_bal),
                float(bal_by_stage.get(2, 0.0) / seg_bal),
                float(bal_by_stage.get(3, 0.0) / seg_bal),
            )
            seg_proj = project_stage_distribution(
                initial_shares=seg_initial,
                transition_matrices=tm_df,
                segment=seg_name,
            )
            seg_proj = seg_proj[seg_proj["quarter_index"] <= 12].reset_index(drop=True)
            weight = seg_bal / total_balance
            if weighted_proj is None:
                weighted_proj = seg_proj[["quarter_index"]].copy()
                for col in ("stage_1_share", "stage_2_share", "stage_3_share"):
                    weighted_proj[col] = seg_proj[col] * weight
            else:
                for col in ("stage_1_share", "stage_2_share", "stage_3_share"):
                    weighted_proj[col] += seg_proj[col] * weight
        assert weighted_proj is not None
        stage_migrations[scen_name] = _df_to_records(weighted_proj, round_digits=6)

    # Validation scorecard & summary
    scorecard_df = validation_result.scorecard.copy()
    pass_count = int((scorecard_df["rag_status"] == "PASS").sum())
    watch_count = int((scorecard_df["rag_status"] == "WATCH").sum())
    fail_count = int((scorecard_df["rag_status"] == "FAIL").sum())

    # Backtest series: keep compact for static web loading
    bt_cols = [
        c
        for c in [
            "quarter_index",
            "segment",
            "target",
            "split",
            "actual",
            "predicted",
        ]
        if c in validation_result.backtest_series.columns
    ]

    snapshot: dict[str, Any] = {
        "schema_version": "1.0.0",
        "meta": {
            "project": "cecl-macro-stress-engine",
            "repo_url": "https://github.com/TotoPalacios/cecl-macro-stress-engine",
            "calibration": {
                "n_loans": portfolio_cfg.n_loans,
                "portfolio_seed": portfolio_cfg.seed,
                "drawn_balance": round(total_balance, 2),
                "committed_limit": round(total_committed, 2),
                "rollforward_quarters": pnl_cfg.rollforward_quarters,
                "horizon_quarters": horizon_quarters,
                "initial_cet1_pct": round(pnl_cfg.initial_cet1_ratio * 100.0, 2),
                "basel_min_plus_ccb_pct": 7.0,
                "scenario_weights": {
                    "base": weights.base,
                    "adverse": weights.adverse,
                    "severe": weights.severe,
                },
                "historical_panel_seed": 123,
            },
            "test_suite": {
                "total_tests": 28,
                "test_files": [
                    "tests/test_smoke.py",
                    "tests/test_data_generator.py",
                    "tests/test_macro_scenarios.py",
                    "tests/test_credit_models.py",
                    "tests/test_acl_engine.py",
                    "tests/test_pnl_rollforward.py",
                    "tests/test_validation.py",
                ],
                "note": (
                    "28 automated pytest checks covering data generation, macro satellites, "
                    "credit term structures, CECL/IFRS 9 ACL engine, P&L roll-forward, "
                    "and MRM validation (Streamlit AppTest runs when dashboard extras are installed)."
                ),
            },
        },
        "portfolio": {
            "segment_mix": _df_to_records(segment_mix, round_digits=4),
        },
        "scenario_summary": _df_to_records(acl_result.scenario_summary, round_digits=6),
        "segment_attribution": _df_to_records(acl_result.segment_attribution, round_digits=6),
        "stage_attribution": _df_to_records(acl_result.stage_attribution, round_digits=6),
        "executive_summary": _df_to_records(pnl_result.executive_summary, round_digits=6),
        "acl_rollforward": _df_to_records(pnl_result.acl_rollforward, round_digits=4),
        "pnl_schedule": _df_to_records(pnl_result.pnl_schedule, round_digits=6),
        "macro_paths": macro_paths,
        "stage_migrations": stage_migrations,
        "validation": {
            "summary": {
                "total_models": len(scorecard_df),
                "pass_count": pass_count,
                "watch_count": watch_count,
                "fail_count": fail_count,
                "oot_quarters": validation_result.config.oot_quarters,
                "thresholds": {
                    "dw_pass_range": list(validation_result.config.dw_pass_range),
                    "vif_pass_max": validation_result.config.vif_pass_max,
                    "jb_pass_pval": validation_result.config.jb_pass_pval,
                    "bp_pass_pval": validation_result.config.bp_pass_pval,
                    "oot_mape_pass_max_pct": validation_result.config.oot_mape_pass_max_pct,
                    "oot_rmse_ratio_pass_max": validation_result.config.oot_rmse_ratio_pass_max,
                },
            },
            "scorecard": _df_to_records(scorecard_df, round_digits=4),
            "vif_table": _df_to_records(validation_result.vif_table, round_digits=4),
            "cecl_tornado": _df_to_records(validation_result.cecl_tornado, round_digits=4),
            "cet1_tornado": _df_to_records(validation_result.cet1_tornado, round_digits=4),
            "backtest_series": _df_to_records(validation_result.backtest_series[bt_cols], round_digits=6),
        },
    }
    return snapshot


def main() -> None:
    out_path = REPO_ROOT / "docs" / "data" / "showcase_snapshot.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = build_snapshot()
    out_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
