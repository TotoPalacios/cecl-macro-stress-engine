"""Executive CFO & Risk Manager Simulator for CECL (ASC 326) & IFRS 9 Stress Testing.

Styled with the unified CARP Visual Identity Palette (Dark Mode default).

Launch with:
    python -m streamlit run src/cecl_macro_stress_engine/dashboard/app.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow as pa
import pyarrow.parquet as pq
import streamlit as st

# Ensure src/ is resolvable when launched directly on Streamlit Community Cloud
_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cecl_macro_stress_engine.credit_models import (
    CreditModelConfig,
    project_stage_distribution,
)
from cecl_macro_stress_engine.data_generator import (
    VALID_SEGMENTS,
    PortfolioConfig,
    generate_loan_portfolio,
)
from cecl_macro_stress_engine.macro_scenarios import (
    VALID_SCENARIOS,
    MacroSatelliteSuite,
    MacroShockSpec,
    ScenarioName,
    ScenarioWeights,
    generate_all_scenarios,
)
from cecl_macro_stress_engine.pnl_rollforward import (
    PnLConfig,
    PnLRollForwardEngine,
    PnLRollForwardResult,
)
from cecl_macro_stress_engine.validation import (
    ValidationConfig,
    run_oot_backtest_and_diagnostics,
    run_tornado_sensitivity,
)

# Unified CARP Visual Identity Palette (Dark Mode)
CARP_PALETTE: dict[str, str] = {
    "bg_canvas": "#111111",                 # Main Background / Deep Neutral Rich Black
    "bg_canvas_warm": "#1A1A14",            # Optional Warmer Olive-Stone Canvas
    "surface": "#262524",                   # Primary Surface / Charcoal
    "card_border": "rgba(80, 79, 62, 0.30)",  # Subtle Warm-Edged Card Border
    "border": "#21201D",                    # Inner Gridlines / Structural Hairlines
    "muted_surface": "#504F3E",             # Olive Charcoal Muted
    "text_primary": "#EEEEEB",              # Off White
    "text_secondary": "#C7C7B6",            # Stone
    "text_muted": "#7A7B7E",                # Steel Gray
    "red": "#E2211C",                       # CARP Red (Primary CTA / Severe / CECL)
    "bright_red": "#EE1B2C",                # Bright Red (Hover / Threshold Breach)
    "deep_red": "#881E1A",                  # Deep Red / Burgundy Accent
    "navy": "#232D4F",                      # Navy Blue (Header / Callout Contrast)
    "green": "#6AA746",                     # Accent Green (Pass / Base / Stage 1)
    "yellow": "#F6B40E",                    # Accent Yellow (Warning / Adverse / Stage 2)
    "sky_blue": "#74ACDF",                  # Sky Blue (Info / IFRS 9 / Weighted)
}

# Global Display Label Mappings (zero raw snake_case in UI)
SCENARIO_LABELS: dict[str, str] = {
    "ttc_baseline": "TTC Baseline",
    "base": "Base",
    "adverse": "Adverse",
    "severe": "Severe",
    "weighted": "Weighted",
}

SEGMENT_LABELS: dict[str, str] = {
    "consumer_unsecured": "Consumer Unsecured",
    "auto": "Auto",
    "sme_commercial": "SME Commercial",
}

TARGET_LABELS: dict[str, str] = {
    "pd": "PD",
    "lgd": "LGD",
    "cure": "Cure",
}

TARGET_LONG_LABELS: dict[str, str] = {
    "pd": "Quarterly Default Rate (PD)",
    "lgd": "Realized Loss Given Default (LGD)",
    "cure": "Stage 2 -> 1 Cure Rate",
}

REGIME_LABELS: dict[str, str] = {
    "cecl": "US GAAP CECL",
    "ifrs9": "IFRS 9",
}

FEATURE_LABELS: dict[str, str] = {
    "unemployment_rate": "Unemployment Rate",
    "fed_funds_rate": "Fed Funds Rate",
    "cpi_yoy": "CPI Inflation YoY",
}


def _format_scenario_label(value: str) -> str:
    return SCENARIO_LABELS.get(str(value), str(value).replace("_", " ").title())


def _format_segment_label(value: str) -> str:
    return SEGMENT_LABELS.get(str(value), str(value).replace("_", " ").title())


def _format_target_label(value: str) -> str:
    return TARGET_LABELS.get(str(value), str(value).upper())


def _format_regime_label(value: str) -> str:
    return REGIME_LABELS.get(str(value), str(value).upper())


def _format_feature_label(value: str) -> str:
    return FEATURE_LABELS.get(str(value), str(value).replace("_", " ").title())


SCENARIO_COLORS: dict[str, str] = {
    "ttc_baseline": CARP_PALETTE["text_muted"],
    "base": CARP_PALETTE["green"],
    "adverse": CARP_PALETTE["yellow"],
    "severe": CARP_PALETTE["red"],
    "weighted": CARP_PALETTE["sky_blue"],
}

SCENARIO_DISPLAY_COLORS: dict[str, str] = {
    _format_scenario_label(k): v for k, v in SCENARIO_COLORS.items()
}

STAGE_COLORS: dict[str, str] = {
    "Stage 1": CARP_PALETTE["green"],
    "Stage 2": CARP_PALETTE["yellow"],
    "Stage 3": CARP_PALETTE["red"],
}

CARP_CSS = """
<style>
    :root {
        --bg-canvas: #111111;
        --bg-canvas-warm: #1A1A14;
        --surface-card: #262524;
        --border-card: rgba(80, 79, 62, 0.30);
        --border-hairline: #21201D;
    }

    /* Main canvas and typography */
    html, body, .stApp {
        background-color: var(--bg-canvas);
        color: #EEEEEB;
    }
    [data-testid="stHeader"] {
        background-color: rgba(17, 17, 17, 0.88);
        border-bottom: 1px solid var(--border-hairline);
    }
    h1, h2, h3, h4 {
        color: #EEEEEB !important;
        letter-spacing: -0.01em;
    }
    p, label, .stCaption, [data-testid="stCaptionContainer"] {
        color: #C7C7B6 !important;
    }
    small, .carp-muted {
        color: #7A7B7E !important;
    }

    /* Sidebar surface */
    [data-testid="stSidebar"] {
        background-color: var(--surface-card);
        border-right: 1px solid var(--border-card);
    }
    [data-testid="stSidebar"] hr, hr {
        border-color: var(--border-card);
    }

    /* Executive Rich Black to Burgundy header banner */
    .carp-banner {
        background: linear-gradient(90deg, #111111 0%, #111111 55%, #881E1A 100%);
        border: 1px solid var(--border-card);
        border-left: 4px solid #E2211C;
        border-radius: 10px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45);
    }
    .carp-banner-title {
        color: #EEEEEB;
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .carp-banner-sub {
        color: #C7C7B6;
        font-size: 0.92rem;
        margin: 0 0 0.65rem 0;
    }
    .carp-badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
    }
    .carp-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid var(--border-hairline);
    }
    .carp-badge-pass {
        background-color: rgba(106, 167, 70, 0.18);
        color: #6AA746;
        border-color: #6AA746;
    }
    .carp-badge-warn {
        background-color: rgba(246, 180, 14, 0.18);
        color: #F6B40E;
        border-color: #F6B40E;
    }
    .carp-badge-breach {
        background-color: rgba(226, 33, 28, 0.22);
        color: #EE1B2C;
        border-color: #E2211C;
    }
    .carp-badge-info {
        background-color: rgba(116, 172, 223, 0.16);
        color: #74ACDF;
        border-color: #74ACDF;
    }
    .carp-badge-neutral {
        background-color: rgba(80, 79, 62, 0.45);
        color: #C7C7B6;
        border-color: #504F3E;
    }

    /* Elevated KPI cards */
    [data-testid="stMetric"] {
        background-color: var(--surface-card);
        border: 1px solid var(--border-card);
        border-top: 3px solid #504F3E;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.32);
    }
    [data-testid="stMetricLabel"] {
        color: #C7C7B6 !important;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #EEEEEB !important;
    }

    /* Elevated Chart Containers, Expanders & DataFrames */
    [data-testid="stPlotlyChart"], [data-testid="stExpander"], [data-testid="stDataFrame"] {
        background-color: var(--surface-card);
        border: 1px solid var(--border-card);
        border-radius: 8px;
    }
    [data-testid="stPlotlyChart"] {
        padding: 0.35rem 0.5rem;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 1px solid var(--border-hairline);
    }
    .stTabs [data-baseweb="tab"] {
        background-color: var(--surface-card);
        color: #C7C7B6;
        border: 1px solid var(--border-card);
        border-bottom: none;
        border-radius: 6px 6px 0 0;
        padding: 0.45rem 0.95rem;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #504F3E;
        color: #EEEEEB;
    }
    .stTabs [aria-selected="true"] {
        background-color: #232D4F !important;
        color: #EEEEEB !important;
        border-top: 2px solid #E2211C !important;
    }

    /* Primary CTAs & Download Buttons */
    .stButton > button, .stDownloadButton > button {
        background-color: #E2211C;
        color: #EEEEEB;
        border: 1px solid #881E1A;
        border-radius: 6px;
        font-weight: 600;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: #EE1B2C;
        border-color: #EE1B2C;
        color: #EEEEEB;
    }
    .stButton > button:focus, .stDownloadButton > button:focus {
        box-shadow: 0 0 0 2px rgba(226, 33, 28, 0.45);
    }
</style>
"""


def _apply_carp_layout(
    fig: go.Figure,
    *,
    height: int = 360,
    title: str | None = None,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    legend_title: str | None = None,
) -> go.Figure:
    """Apply unified CARP Dark Mode layout styling with generous margins and automargin."""
    layout_kwargs: dict[str, object] = {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": CARP_PALETTE["surface"],
        "font": {"color": CARP_PALETTE["text_primary"]},
        "margin": {"l": 55, "r": 40, "t": 54 if title else 40, "b": 55},
        "xaxis": {
            "gridcolor": CARP_PALETTE["border"],
            "linecolor": CARP_PALETTE["border"],
            "zerolinecolor": CARP_PALETTE["muted_surface"],
            "tickfont": {"color": CARP_PALETTE["text_secondary"]},
            "title_font": {"color": CARP_PALETTE["text_secondary"]},
            "automargin": True,
        },
        "yaxis": {
            "gridcolor": CARP_PALETTE["border"],
            "linecolor": CARP_PALETTE["border"],
            "zerolinecolor": CARP_PALETTE["muted_surface"],
            "tickfont": {"color": CARP_PALETTE["text_secondary"]},
            "title_font": {"color": CARP_PALETTE["text_secondary"]},
            "automargin": True,
        },
        "legend": {
            "font": {"color": CARP_PALETTE["text_secondary"]},
            "title_font": {"color": CARP_PALETTE["text_primary"]},
            "bgcolor": "rgba(38, 37, 36, 0.65)",
            "bordercolor": CARP_PALETTE["border"],
            "borderwidth": 1,
        },
        "hoverlabel": {
            "bgcolor": CARP_PALETTE["navy"],
            "bordercolor": CARP_PALETTE["muted_surface"],
            "font": {"color": CARP_PALETTE["text_primary"]},
        },
    }
    if title is not None:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"color": CARP_PALETTE["text_primary"], "size": 15},
        }
    if xaxis_title is not None:
        layout_kwargs["xaxis"]["title"] = xaxis_title  # type: ignore[index]
    if yaxis_title is not None:
        layout_kwargs["yaxis"]["title"] = yaxis_title  # type: ignore[index]
    if legend_title is not None:
        layout_kwargs["legend"]["title"] = {"text": legend_title}  # type: ignore[index]

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def _apply_quarterly_xaxis(
    fig: go.Figure,
    quarters: list[str],
    *,
    year_only_labels: bool = False,
    every_n_years: int = 1,
) -> go.Figure:
    """Format categorical YYYYQn X-axes with clean horizontal ticks and zero clipping."""
    ordered = list(dict.fromkeys(str(q) for q in quarters))
    if not ordered:
        return fig

    n_q = len(ordered)
    if n_q <= 4:
        tickvals = ordered
    elif n_q <= 8 and every_n_years == 1:
        tickvals = [q for q in ordered if q.endswith(("Q1", "Q3"))] or ordered[::2]
    else:
        q1_ticks = [q for q in ordered if q.endswith("Q1")]
        if q1_ticks:
            tickvals = q1_ticks[:: max(1, every_n_years)]
            if q1_ticks[-1] not in tickvals and len(q1_ticks) > 1:
                tickvals.append(q1_ticks[-1])
        else:
            step = max(1, n_q // 5)
            tickvals = ordered[::step]

    ticktext = [q[:4] for q in tickvals] if year_only_labels else tickvals
    fig.update_xaxes(
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        tickangle=0,
        automargin=True,
    )
    return fig


def _render_segment_attribution_table(seg_df: pd.DataFrame) -> None:
    """Format and render the Weighted Segment Attribution DataFrame."""
    display = seg_df.copy()
    display["segment"] = display["segment"].map(_format_segment_label)
    cols = [
        "segment",
        "loan_count",
        "total_balance",
        "balance_share_pct",
        "ttc_cecl_ecl",
        "macro_stress_impact_cecl",
        "cecl_ecl",
        "cecl_coverage_pct",
        "macro_param_impact_ifrs9",
        "ifrs9_cliff_impact",
        "ifrs9_ecl",
        "ifrs9_coverage_pct",
        "cecl_vs_ifrs9_gap",
    ]
    st.dataframe(
        display[cols],
        width="stretch",
        hide_index=True,
        column_config={
            "segment": st.column_config.TextColumn("Segment"),
            "loan_count": st.column_config.NumberColumn("Loans", format="%,d"),
            "total_balance": st.column_config.NumberColumn("Drawn Balance", format="$%,.0f"),
            "balance_share_pct": st.column_config.NumberColumn("Balance Share", format="%.2f%%"),
            "ttc_cecl_ecl": st.column_config.NumberColumn("TTC CECL ECL", format="$%,.0f"),
            "macro_stress_impact_cecl": st.column_config.NumberColumn(
                "CECL Macro Impact", format="$%,.0f"
            ),
            "cecl_ecl": st.column_config.NumberColumn("Weighted CECL ECL", format="$%,.0f"),
            "cecl_coverage_pct": st.column_config.NumberColumn("CECL Coverage", format="%.2f%%"),
            "macro_param_impact_ifrs9": st.column_config.NumberColumn(
                "IFRS 9 Macro Impact", format="$%,.0f"
            ),
            "ifrs9_cliff_impact": st.column_config.NumberColumn(
                "IFRS 9 SICR Cliff", format="$%,.0f"
            ),
            "ifrs9_ecl": st.column_config.NumberColumn("Weighted IFRS 9 ECL", format="$%,.0f"),
            "ifrs9_coverage_pct": st.column_config.NumberColumn(
                "IFRS 9 Coverage", format="%.2f%%"
            ),
            "cecl_vs_ifrs9_gap": st.column_config.NumberColumn(
                "CECL - IFRS 9 Gap", format="$%,.0f"
            ),
        },
    )


def _render_acl_rollforward_table(rf_df: pd.DataFrame) -> None:
    """Format and render the Quarterly ACL Roll-Forward DataFrame."""
    cols = [
        "quarter",
        "ending_portfolio_balance",
        "beginning_acl",
        "provision_expense",
        "gross_charge_offs",
        "recoveries",
        "net_charge_offs",
        "reserve_build_release",
        "ending_acl",
        "ending_acl_coverage_pct",
        "annualized_nco_rate_pct",
    ]
    st.dataframe(
        rf_df[cols],
        width="stretch",
        hide_index=True,
        column_config={
            "quarter": st.column_config.TextColumn("Quarter"),
            "ending_portfolio_balance": st.column_config.NumberColumn(
                "Ending Balance", format="$%,.0f"
            ),
            "beginning_acl": st.column_config.NumberColumn("Beginning ACL", format="$%,.0f"),
            "provision_expense": st.column_config.NumberColumn(
                "Provision Expense", format="$%,.0f"
            ),
            "gross_charge_offs": st.column_config.NumberColumn(
                "Gross Charge-Offs", format="$%,.0f"
            ),
            "recoveries": st.column_config.NumberColumn("Recoveries", format="$%,.0f"),
            "net_charge_offs": st.column_config.NumberColumn("Net Charge-Offs", format="$%,.0f"),
            "reserve_build_release": st.column_config.NumberColumn(
                "Reserve Build / (Release)", format="$%,.0f"
            ),
            "ending_acl": st.column_config.NumberColumn("Ending ACL", format="$%,.0f"),
            "ending_acl_coverage_pct": st.column_config.NumberColumn(
                "Coverage (%)", format="%.2f%%"
            ),
            "annualized_nco_rate_pct": st.column_config.NumberColumn(
                "Ann. NCO Rate (%)", format="%.2f%%"
            ),
        },
    )


def _render_executive_pnl_table(exec_df: pd.DataFrame) -> None:
    """Format and render the Cumulative P&L and Capital Executive Summary table."""
    display = exec_df.copy()
    display["scenario"] = display["scenario"].map(_format_scenario_label)
    cols = [
        "scenario",
        "horizon_quarters",
        "cum_nii",
        "avg_nim_pct",
        "cum_non_accrual_drag",
        "cum_ppnr",
        "cum_nco",
        "q1_provision_cecl",
        "q1_provision_ifrs9",
        "cum_provision_cecl",
        "cum_provision_ifrs9",
        "cum_pre_tax_cecl",
        "cum_pre_tax_ifrs9",
        "avg_roa_cecl_pct",
        "avg_roa_ifrs9_pct",
        "trough_cet1_cecl_pct",
        "trough_cet1_ifrs9_pct",
        "max_cet1_drawdown_cecl_bps",
        "max_cet1_drawdown_ifrs9_bps",
    ]
    st.dataframe(
        display[cols],
        width="stretch",
        hide_index=True,
        column_config={
            "scenario": st.column_config.TextColumn("Scenario"),
            "horizon_quarters": st.column_config.NumberColumn("Quarters", format="%,d"),
            "cum_nii": st.column_config.NumberColumn("Net Interest Income", format="$%,.0f"),
            "avg_nim_pct": st.column_config.NumberColumn("Avg. NIM (%)", format="%.2f%%"),
            "cum_non_accrual_drag": st.column_config.NumberColumn(
                "Non-Accrual Drag", format="$%,.0f"
            ),
            "cum_ppnr": st.column_config.NumberColumn("Cum. PPNR", format="$%,.0f"),
            "cum_nco": st.column_config.NumberColumn("Cum. Net Charge-Offs", format="$%,.0f"),
            "q1_provision_cecl": st.column_config.NumberColumn("Q1 Prov. (CECL)", format="$%,.0f"),
            "q1_provision_ifrs9": st.column_config.NumberColumn(
                "Q1 Prov. (IFRS 9)", format="$%,.0f"
            ),
            "cum_provision_cecl": st.column_config.NumberColumn(
                "Cum. Prov. (CECL)", format="$%,.0f"
            ),
            "cum_provision_ifrs9": st.column_config.NumberColumn(
                "Cum. Prov. (IFRS 9)", format="$%,.0f"
            ),
            "cum_pre_tax_cecl": st.column_config.NumberColumn(
                "Pre-Tax Income (CECL)", format="$%,.0f"
            ),
            "cum_pre_tax_ifrs9": st.column_config.NumberColumn(
                "Pre-Tax Income (IFRS 9)", format="$%,.0f"
            ),
            "avg_roa_cecl_pct": st.column_config.NumberColumn(
                "Avg. ROA CECL (%)", format="%.2f%%"
            ),
            "avg_roa_ifrs9_pct": st.column_config.NumberColumn(
                "Avg. ROA IFRS 9 (%)", format="%.2f%%"
            ),
            "trough_cet1_cecl_pct": st.column_config.NumberColumn(
                "Trough CET1 CECL (%)", format="%.2f%%"
            ),
            "trough_cet1_ifrs9_pct": st.column_config.NumberColumn(
                "Trough CET1 IFRS 9 (%)", format="%.2f%%"
            ),
            "max_cet1_drawdown_cecl_bps": st.column_config.NumberColumn(
                "Max Drawdown CECL (bps)", format="%.1f"
            ),
            "max_cet1_drawdown_ifrs9_bps": st.column_config.NumberColumn(
                "Max Drawdown IFRS 9 (bps)", format="%.1f"
            ),
        },
    )


def _render_validation_scorecard_table(scorecard_df: pd.DataFrame) -> None:
    """Format and render the SR 11-7 Model Validation Scorecard table."""
    display = scorecard_df.copy()
    display["segment"] = display["segment"].map(_format_segment_label)
    display["target"] = display["target"].map(_format_target_label)
    display["is_rmse_pct"] = display["is_rmse"] * 100.0
    display["oot_rmse_pct"] = display["oot_rmse"] * 100.0
    display["oot_mae_pct"] = display["oot_mae"] * 100.0

    cols = [
        "segment",
        "target",
        "train_r_squared",
        "is_rmse_pct",
        "oot_rmse_pct",
        "oot_mae_pct",
        "oot_mape_pct",
        "oot_directional_acc_pct",
        "durbin_watson",
        "max_vif",
        "jb_pvalue",
        "bp_pvalue",
        "rag_status",
        "governance_notes",
    ]
    st.dataframe(
        display[cols],
        width="stretch",
        hide_index=True,
        column_config={
            "segment": st.column_config.TextColumn("Segment"),
            "target": st.column_config.TextColumn("Target"),
            "train_r_squared": st.column_config.NumberColumn("Train R-Squared", format="%.3f"),
            "is_rmse_pct": st.column_config.NumberColumn("IS RMSE (%)", format="%.3f%%"),
            "oot_rmse_pct": st.column_config.NumberColumn("OOT RMSE (%)", format="%.3f%%"),
            "oot_mae_pct": st.column_config.NumberColumn("OOT MAE (%)", format="%.3f%%"),
            "oot_mape_pct": st.column_config.NumberColumn("OOT MAPE (%)", format="%.2f%%"),
            "oot_directional_acc_pct": st.column_config.NumberColumn(
                "Directional Acc. (%)", format="%.1f%%"
            ),
            "durbin_watson": st.column_config.NumberColumn("Durbin-Watson", format="%.3f"),
            "max_vif": st.column_config.NumberColumn("Max VIF", format="%.3f"),
            "jb_pvalue": st.column_config.NumberColumn("Jarque-Bera p-val", format="%.3f"),
            "bp_pvalue": st.column_config.NumberColumn("Breusch-Pagan p-val", format="%.3f"),
            "rag_status": st.column_config.TextColumn("MRM Status"),
            "governance_notes": st.column_config.TextColumn("Diagnostic Notes"),
        },
    )


def _render_tornado_table(tornado_df: pd.DataFrame, *, is_currency: bool) -> None:
    """Format and render a Tornado sensitivity DataFrame with clean Title Case columns."""
    val_fmt = "$%.2fM" if is_currency else "%.2f%%"
    delta_fmt = "$%+.2fM" if is_currency else "%+.2f pp"
    unit_lbl = "($M)" if is_currency else "(%)"
    delta_lbl = "($M)" if is_currency else "(pp)"

    st.dataframe(
        tornado_df,
        width="stretch",
        hide_index=True,
        column_config={
            "driver": st.column_config.TextColumn("Risk Driver"),
            "low_shock_label": st.column_config.TextColumn("Low Shock"),
            "high_shock_label": st.column_config.TextColumn("High Shock"),
            "base_value": st.column_config.NumberColumn(f"Base {unit_lbl}", format=val_fmt),
            "low_value": st.column_config.NumberColumn(f"Low Shock {unit_lbl}", format=val_fmt),
            "high_value": st.column_config.NumberColumn(f"High Shock {unit_lbl}", format=val_fmt),
            "low_delta": st.column_config.NumberColumn(f"Low Delta {delta_lbl}", format=delta_fmt),
            "high_delta": st.column_config.NumberColumn(
                f"High Delta {delta_lbl}", format=delta_fmt
            ),
            "swing": st.column_config.NumberColumn(f"Total Swing {delta_lbl}", format=val_fmt),
            "swing_bps": st.column_config.NumberColumn("Swing (bps)", format="%.1f"),
        },
    )


def _render_satellite_diagnostics_table(diag_df: pd.DataFrame) -> None:
    """Format and render full-sample statsmodels satellite diagnostics."""
    display = diag_df.copy()
    display["segment"] = display["segment"].map(_format_segment_label)
    display["target"] = display["target"].map(_format_target_label)
    display["baseline_rate_pct"] = display["baseline_rate"] * 100.0
    cols = [
        "segment",
        "target",
        "n_obs",
        "r_squared",
        "adj_r_squared",
        "aic",
        "baseline_rate_pct",
        "unemployment_coef",
        "unemployment_pval",
    ]
    st.dataframe(
        display[cols],
        width="stretch",
        hide_index=True,
        column_config={
            "segment": st.column_config.TextColumn("Segment"),
            "target": st.column_config.TextColumn("Target"),
            "n_obs": st.column_config.NumberColumn("Quarters", format="%,d"),
            "r_squared": st.column_config.NumberColumn("R-Squared", format="%.3f"),
            "adj_r_squared": st.column_config.NumberColumn("Adj. R-Squared", format="%.3f"),
            "aic": st.column_config.NumberColumn("AIC", format="%.2f"),
            "baseline_rate_pct": st.column_config.NumberColumn(
                "Neutral Rate (%)", format="%.2f%%"
            ),
            "unemployment_coef": st.column_config.NumberColumn("Unemp. Logit Beta", format="%.3f"),
            "unemployment_pval": st.column_config.NumberColumn("Unemp. p-val", format="%.3f"),
        },
    )


@st.cache_data(show_spinner=False)
def _cached_portfolio(n_loans: int, seed: int) -> pd.DataFrame:
    return generate_loan_portfolio(PortfolioConfig(n_loans=n_loans, seed=seed))


@st.cache_resource(show_spinner=False)
def _cached_satellite_suite() -> MacroSatelliteSuite:
    return MacroSatelliteSuite.fit(seed=123)


@st.cache_data(show_spinner=False)
def _df_to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf, compression="snappy")
    return buf.getvalue()


def _fmt_millions(value: float) -> str:
    return f"${value / 1e6:,.2f}M"


@st.cache_data(show_spinner="Running CECL & IFRS 9 stress engine...")
def _cached_simulation(
    n_loans: int,
    seed: int,
    horizon_quarters: int,
    rollforward_quarters: int,
    unemp_shock_pp: float,
    ff_shock_bps: int,
    cpi_shock_pp: float,
    apply_shock_to_base: bool,
    w_base: float,
    w_adv: float,
    w_sev: float,
    deposit_beta: float,
    initial_cet1_pct: float,
) -> tuple[dict[ScenarioName, pd.DataFrame], PnLRollForwardResult]:
    loans = _cached_portfolio(n_loans, seed)
    suite = _cached_satellite_suite()
    weights = ScenarioWeights(base=w_base, adverse=w_adv, severe=w_sev)

    shock = MacroShockSpec(
        unemployment_shock_pp=unemp_shock_pp,
        fed_funds_shock_pp=ff_shock_bps / 100.0,
        cpi_shock_pp=cpi_shock_pp,
        peak_quarter=4,
        half_life_quarters=6.0,
    )
    has_shock = (unemp_shock_pp != 0.0) or (ff_shock_bps != 0) or (cpi_shock_pp != 0.0)
    custom_shocks: dict[ScenarioName, MacroShockSpec] | None = None
    if has_shock:
        custom_shocks = {"adverse": shock, "severe": shock}
        if apply_shock_to_base:
            custom_shocks["base"] = shock

    scenarios = generate_all_scenarios(
        horizon_quarters=horizon_quarters,
        custom_shocks=custom_shocks,
    )
    pnl_cfg = PnLConfig(
        deposit_beta=deposit_beta,
        initial_cet1_ratio=initial_cet1_pct / 100.0,
        rollforward_quarters=rollforward_quarters,
    )
    engine = PnLRollForwardEngine(
        satellite_suite=suite,
        credit_config=CreditModelConfig(),
        pnl_config=pnl_cfg,
        weights=weights,
    )
    res = engine.run(loans, scenarios=scenarios, horizon_quarters=horizon_quarters, weights=weights)
    return scenarios, res


@st.cache_data(show_spinner=False)
def _cached_oot_diagnostics(
    oot_quarters: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return run_oot_backtest_and_diagnostics(
        config=ValidationConfig(oot_quarters=oot_quarters),
        seed=123,
    )


@st.cache_data(show_spinner="Computing OAT Tornado sensitivities...")
def _cached_tornado(
    n_loans: int,
    seed: int,
    horizon_quarters: int,
    rollforward_quarters: int,
    unemp_shock_pp: float,
    ff_shock_bps: int,
    cpi_shock_pp: float,
    apply_shock_to_base: bool,
    w_base: float,
    w_adv: float,
    w_sev: float,
    deposit_beta: float,
    initial_cet1_pct: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    loans = _cached_portfolio(n_loans, seed)
    suite = _cached_satellite_suite()
    scenarios, _ = _cached_simulation(
        n_loans=n_loans,
        seed=seed,
        horizon_quarters=horizon_quarters,
        rollforward_quarters=rollforward_quarters,
        unemp_shock_pp=unemp_shock_pp,
        ff_shock_bps=ff_shock_bps,
        cpi_shock_pp=cpi_shock_pp,
        apply_shock_to_base=apply_shock_to_base,
        w_base=w_base,
        w_adv=w_adv,
        w_sev=w_sev,
        deposit_beta=deposit_beta,
        initial_cet1_pct=initial_cet1_pct,
    )
    return run_tornado_sensitivity(
        loans_df=loans,
        satellite_suite=suite,
        scenarios=scenarios,
        credit_config=CreditModelConfig(),
        pnl_config=PnLConfig(
            deposit_beta=deposit_beta,
            initial_cet1_ratio=initial_cet1_pct / 100.0,
            rollforward_quarters=rollforward_quarters,
        ),
        weights=ScenarioWeights(base=w_base, adverse=w_adv, severe=w_sev),
        horizon_quarters=horizon_quarters,
    )


def _build_tornado_figure(
    tornado_df: pd.DataFrame,
    *,
    title: str,
    xaxis_title: str,
    unit_suffix: str,
    low_color: str,
    high_color: str,
) -> go.Figure:
    """Build a CARP-styled horizontal Tornado sensitivity chart sorted by total swing."""
    ordered = tornado_df.iloc[::-1].reset_index(drop=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=ordered["driver"],
            x=ordered["high_delta"],
            orientation="h",
            name="High Shock (+)",
            marker_color=high_color,
            customdata=ordered[["high_shock_label", "high_value"]],
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]})<br>"
                "Delta vs Base: %{x:+.3f}" + unit_suffix + "<br>"
                "Stressed Level: %{customdata[1]:.2f}" + unit_suffix + "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            y=ordered["driver"],
            x=ordered["low_delta"],
            orientation="h",
            name="Low Shock (-)",
            marker_color=low_color,
            customdata=ordered[["low_shock_label", "low_value"]],
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]})<br>"
                "Delta vs Base: %{x:+.3f}" + unit_suffix + "<br>"
                "Stressed Level: %{customdata[1]:.2f}" + unit_suffix + "<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0.0, line_width=1.5, line_color=CARP_PALETTE["text_muted"])
    fig.update_layout(barmode="overlay")
    _apply_carp_layout(
        fig,
        height=380,
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title="",
        legend_title="Shock Direction",
    )
    return fig


def main() -> None:
    """Render the Streamlit CECL & IFRS 9 macroeconomic stress testing dashboard."""
    st.set_page_config(
        page_title="CECL & IFRS 9 Macro Stress Engine",
        page_icon=":bar_chart:",
        layout="wide",
    )
    st.markdown(CARP_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.header("Portfolio & Horizon")
        n_loans = st.slider("Portfolio Loan Count", 1000, 10000, 5000, step=500)
        seed = st.number_input("Portfolio Seed", min_value=1, max_value=9999, value=42, step=1)
        rollforward_quarters = st.slider("P&L / ACL Roll-Forward Quarters", 4, 20, 12, step=4)

        st.divider()
        st.header("Custom Macro Shock Overlay")
        unemp_shock_pp = st.slider("Peak Unemployment Delta (pp)", -2.0, 5.0, 0.0, step=0.25)
        ff_shock_bps = st.slider("Fed Funds Rate Shock (bps)", -300, 400, 0, step=25)
        cpi_shock_pp = st.slider("CPI Inflation Delta (pp)", -2.0, 5.0, 0.0, step=0.25)
        apply_shock_to_base = st.checkbox("Also apply custom shock to Base scenario", value=False)

        st.divider()
        st.header("Scenario Probability Weights")
        w_base_raw = st.slider("Base Weight (%)", 0, 100, 50, step=5)
        w_adv_raw = st.slider("Adverse Weight (%)", 0, 100, 35, step=5)
        w_sev_raw = st.slider("Severe Weight (%)", 0, 100, 15, step=5)
        w_sum = w_base_raw + w_adv_raw + w_sev_raw
        if w_sum == 0:
            weights = ScenarioWeights(0.50, 0.35, 0.15)
        else:
            weights = ScenarioWeights(
                base=w_base_raw / w_sum,
                adverse=w_adv_raw / w_sum,
                severe=w_sev_raw / w_sum,
            )
        st.caption(
            f"Normalized Weights: Base {weights.base * 100:.1f}% | "
            f"Adverse {weights.adverse * 100:.1f}% | Severe {weights.severe * 100:.1f}%"
        )

        st.divider()
        st.header("Balance Sheet & Capital")
        deposit_beta = st.slider("Deposit / Funding Beta", 0.10, 0.90, 0.45, step=0.05)
        initial_cet1_pct = st.slider("Starting CET1 Ratio (%)", 8.0, 16.0, 11.5, step=0.25)

    loans = _cached_portfolio(int(n_loans), int(seed))
    suite = _cached_satellite_suite()
    scenarios, res = _cached_simulation(
        n_loans=int(n_loans),
        seed=int(seed),
        horizon_quarters=20,
        rollforward_quarters=int(rollforward_quarters),
        unemp_shock_pp=float(unemp_shock_pp),
        ff_shock_bps=int(ff_shock_bps),
        cpi_shock_pp=float(cpi_shock_pp),
        apply_shock_to_base=bool(apply_shock_to_base),
        w_base=weights.base,
        w_adv=weights.adverse,
        w_sev=weights.severe,
        deposit_beta=float(deposit_beta),
        initial_cet1_pct=float(initial_cet1_pct),
    )

    acl_sum = res.acl_engine_result.scenario_summary.set_index("scenario")
    exec_sum = res.executive_summary.set_index("scenario")
    w_row = acl_sum.loc["weighted"]
    ttc_row = acl_sum.loc["ttc_baseline"]
    sev_exec = exec_sum.loc["severe"]

    sev_trough_cet1 = float(sev_exec["trough_cet1_cecl_pct"])
    if sev_trough_cet1 >= 8.5:
        cet1_badge_cls = "carp-badge-pass"
        cet1_badge_txt = f"SEVERE CET1 BUFFER PASS ({sev_trough_cet1:.2f}%)"
    elif sev_trough_cet1 >= 7.0:
        cet1_badge_cls = "carp-badge-warn"
        cet1_badge_txt = f"SEVERE CET1 WATCH ({sev_trough_cet1:.2f}%)"
    else:
        cet1_badge_cls = "carp-badge-breach"
        cet1_badge_txt = f"SEVERE CET1 BREACH < 7.0% ({sev_trough_cet1:.2f}%)"

    migrated_pct = float(w_row["migrated_1_to_2_share_pct"])
    sicr_badge_cls = "carp-badge-warn" if migrated_pct >= 15.0 else "carp-badge-pass"

    st.markdown(
        f"""
        <div class="carp-banner">
            <div class="carp-banner-title">
                CECL (ASC 326) &amp; IFRS 9 Macroeconomic Stress Testing Engine
            </div>
            <div class="carp-banner-sub">
                Institutional Provisioning, SICR Stage Migration, ACL Roll-Forward,
                and P&amp;L / CET1 Capital Sensitivity Simulator
            </div>
            <div class="carp-badge-row">
                <span class="carp-badge {cet1_badge_cls}">{cet1_badge_txt}</span>
                <span class="carp-badge {sicr_badge_cls}">
                    WEIGHTED SICR S1-&gt;S2: {migrated_pct:.1f}% BAL.
                </span>
                <span class="carp-badge carp-badge-info">
                    PORTFOLIO: {_fmt_millions(float(w_row["total_balance"]))} ({n_loans:,} LOANS)
                </span>
                <span class="carp-badge carp-badge-neutral">
                    WEIGHTS: {weights.base * 100:.0f}% / {weights.adverse * 100:.0f}% /
                    {weights.severe * 100:.0f}%
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Executive KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Weighted CECL ECL",
        _fmt_millions(float(w_row["cecl_ecl"])),
        delta=f"{float(w_row['cecl_coverage_pct']):.2f}% cov. "
        f"(+{_fmt_millions(float(w_row['cecl_ecl']) - float(ttc_row['cecl_ecl']))} vs TTC)",
        delta_color="inverse",
    )
    k2.metric(
        "Weighted IFRS 9 ECL",
        _fmt_millions(float(w_row["ifrs9_ecl"])),
        delta=f"{float(w_row['ifrs9_coverage_pct']):.2f}% cov. "
        f"(+{_fmt_millions(float(w_row['ifrs9_ecl']) - float(ttc_row['ifrs9_ecl']))} vs TTC)",
        delta_color="inverse",
    )
    k3.metric(
        "CECL - IFRS 9 Gap",
        _fmt_millions(float(w_row["cecl_vs_ifrs9_gap"])),
        delta=f"+{float(w_row['cecl_vs_ifrs9_gap_bps']):.1f} bps of balance",
        delta_color="off",
    )
    k4.metric(
        "IFRS 9 SICR Cliff Effect",
        _fmt_millions(float(w_row["ifrs9_cliff_impact"])),
        delta=f"{migrated_pct:.1f}% bal. S1->S2",
        delta_color="inverse",
    )
    k5.metric(
        "Severe Trough CET1 (CECL)",
        f"{sev_trough_cet1:.2f}%",
        delta=f"{float(sev_exec['max_cet1_drawdown_cecl_bps']):+.0f} bps vs start",
        delta_color="normal",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "CECL vs. IFRS 9 Overview",
            "Macro Paths & Stage Migration",
            "ACL Roll-Forward & P&L / CET1",
            "Model Validation & Export",
        ]
    )

    with tab1:
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Required Reserves: CECL vs. IFRS 9 by Scenario")
            comp_df = res.acl_engine_result.scenario_summary.melt(
                id_vars=["scenario"],
                value_vars=["cecl_ecl", "ifrs9_ecl"],
                var_name="regime",
                value_name="ecl",
            )
            comp_df["Scenario"] = comp_df["scenario"].map(_format_scenario_label)
            comp_df["Accounting Standard"] = comp_df["regime"].map(
                {"cecl_ecl": "US GAAP CECL (Lifetime)", "ifrs9_ecl": "IFRS 9 (12m / Lifetime)"}
            )
            fig_comp = px.bar(
                comp_df,
                x="Scenario",
                y="ecl",
                color="Accounting Standard",
                barmode="group",
                color_discrete_sequence=[CARP_PALETTE["red"], CARP_PALETTE["sky_blue"]],
                labels={"ecl": "Expected Credit Loss ($)"},
            )
            fig_comp.update_traces(
                hovertemplate="<b>%{x}</b><br>%{fullData.name}: $%{y:,.0f}<extra></extra>"
            )
            _apply_carp_layout(
                fig_comp,
                height=390,
                xaxis_title="Scenario",
                yaxis_title="Expected Credit Loss ($)",
                legend_title="Accounting Standard",
            )
            fig_comp.update_xaxes(tickangle=0)
            st.plotly_chart(fig_comp, width="stretch", theme=None)

        with col_b:
            st.subheader("Weighted ECL Bridge: TTC -> IFRS 9 Cliff -> CECL")
            wf_labels = [
                "TTC<br>IFRS 9",
                "Macro Param<br>Shock",
                "IFRS 9<br>SICR Cliff",
                "Weighted<br>IFRS 9",
                "Stage 1<br>Lifetime Gap",
                "Weighted<br>CECL",
            ]
            wf_measures = ["absolute", "relative", "relative", "total", "relative", "total"]
            wf_vals = [
                float(ttc_row["ifrs9_ecl"]),
                float(w_row["macro_param_impact_ifrs9"]),
                float(w_row["ifrs9_cliff_impact"]),
                float(w_row["ifrs9_ecl"]),
                float(w_row["cecl_vs_ifrs9_gap"]),
                float(w_row["cecl_ecl"]),
            ]
            fig_wf = go.Figure(
                go.Waterfall(
                    x=wf_labels,
                    measure=wf_measures,
                    y=wf_vals,
                    text=[_fmt_millions(v) for v in wf_vals],
                    textposition="outside",
                    cliponaxis=False,
                    textfont={"color": CARP_PALETTE["text_primary"]},
                    connector={"line": {"color": CARP_PALETTE["muted_surface"], "width": 1.2}},
                    increasing={"marker": {"color": CARP_PALETTE["red"]}},
                    decreasing={"marker": {"color": CARP_PALETTE["green"]}},
                    totals={
                        "marker": {
                            "color": CARP_PALETTE["navy"],
                            "line": {"color": CARP_PALETTE["sky_blue"], "width": 1.5},
                        }
                    },
                    hovertemplate="<b>%{x}</b><br>$%{y:,.0f}<extra></extra>",
                )
            )
            _apply_carp_layout(fig_wf, height=390, yaxis_title="Reserve Amount ($)")
            fig_wf.update_layout(margin={"l": 60, "r": 40, "t": 46, "b": 62})
            fig_wf.update_xaxes(tickangle=0)
            st.plotly_chart(fig_wf, width="stretch", theme=None)

        st.subheader("Weighted Segment Attribution Breakdown")
        seg_w = res.acl_engine_result.segment_attribution.loc[
            res.acl_engine_result.segment_attribution["scenario"] == "weighted"
        ]
        _render_segment_attribution_table(seg_w)

    with tab2:
        st.subheader("Multi-Quarter Macroeconomic Scenario Trajectories")
        combined_macro = pd.concat(list(scenarios.values()), ignore_index=True)
        combined_macro["Scenario"] = combined_macro["scenario"].map(_format_scenario_label)

        m1, m2, m3 = st.columns(3)
        for col_slot, metric_col, title_txt in (
            (m1, "unemployment_rate", "Unemployment Rate (%)"),
            (m2, "fed_funds_rate", "Fed Funds Policy Rate (%)"),
            (m3, "cpi_yoy", "CPI Inflation YoY (%)"),
        ):
            fig_m = px.line(
                combined_macro,
                x="quarter",
                y=metric_col,
                color="Scenario",
                color_discrete_map=SCENARIO_DISPLAY_COLORS,
            )
            fig_m.update_traces(
                line={"width": 2.6},
                hovertemplate="<b>%{x}</b><br>%{y:.2f}%<extra>%{fullData.name}</extra>",
            )
            _apply_carp_layout(
                fig_m,
                height=340,
                title=title_txt,
                xaxis_title="",
                yaxis_title="%",
                legend_title="",
            )
            fig_m.update_layout(
                margin={"l": 55, "r": 28, "t": 72, "b": 55},
                legend={
                    "orientation": "h",
                    "yanchor": "bottom",
                    "y": 1.02,
                    "xanchor": "left",
                    "x": 0.0,
                },
            )
            _apply_quarterly_xaxis(
                fig_m,
                combined_macro["quarter"].tolist(),
                year_only_labels=True,
                every_n_years=1,
            )
            col_slot.plotly_chart(fig_m, width="stretch", theme=None)

        s1_col, s2_col = st.columns(2)
        with s1_col:
            st.subheader("IFRS 9 Stage Balance Mix Across Scenarios")
            stg_df = res.acl_engine_result.stage_attribution.loc[
                res.acl_engine_result.stage_attribution["scenario"].isin(VALID_SCENARIOS)
            ].copy()
            stg_df["Scenario"] = stg_df["scenario"].map(_format_scenario_label)
            stg_df["Stage"] = "Stage " + stg_df["stressed_stage"].astype(str)
            fig_stg = px.bar(
                stg_df,
                x="Scenario",
                y="balance_share_pct",
                color="Stage",
                barmode="stack",
                color_discrete_map=STAGE_COLORS,
                labels={"balance_share_pct": "Portfolio Balance Share (%)"},
            )
            fig_stg.update_traces(
                hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:.2f}%<extra></extra>"
            )
            _apply_carp_layout(
                fig_stg,
                height=370,
                xaxis_title="Scenario",
                yaxis_title="Portfolio Balance Share (%)",
                legend_title="IFRS 9 Stage",
            )
            fig_stg.update_xaxes(tickangle=0)
            st.plotly_chart(fig_stg, width="stretch", theme=None)

        with s2_col:
            st.subheader("Markov Stage Migration Path (Quarterly Forecast)")
            c_sc, c_sg = st.columns(2)
            sel_scen: ScenarioName = c_sc.selectbox(
                "Migration Scenario",
                options=list(VALID_SCENARIOS),
                index=2,
                format_func=_format_scenario_label,
            )
            sel_seg = c_sg.selectbox(
                "Segment",
                options=list(VALID_SEGMENTS),
                index=0,
                format_func=_format_segment_label,
            )

            seg_loans = loans.loc[loans["segment"] == sel_seg]
            seg_bal = float(seg_loans["current_balance"].sum())
            init_shares = (
                float(seg_loans.loc[seg_loans["ifrs9_stage"] == 1, "current_balance"].sum())
                / seg_bal,
                float(seg_loans.loc[seg_loans["ifrs9_stage"] == 2, "current_balance"].sum())
                / seg_bal,
                float(seg_loans.loc[seg_loans["ifrs9_stage"] == 3, "current_balance"].sum())
                / seg_bal,
            )
            dist_df = project_stage_distribution(
                init_shares,
                res.acl_engine_result.transition_matrices[sel_scen],
                sel_seg,
            )
            dist_melt = dist_df.melt(
                id_vars=["quarter"],
                value_vars=["stage_1_share", "stage_2_share", "stage_3_share"],
                var_name="Stage",
                value_name="Share",
            )
            dist_melt["Share"] = dist_melt["Share"] * 100.0
            dist_melt["Stage"] = dist_melt["Stage"].map(
                {
                    "stage_1_share": "Stage 1",
                    "stage_2_share": "Stage 2",
                    "stage_3_share": "Stage 3",
                }
            )
            fig_dist = px.area(
                dist_melt,
                x="quarter",
                y="Share",
                color="Stage",
                color_discrete_map=STAGE_COLORS,
                labels={"Share": "Balance Share (%)"},
            )
            fig_dist.update_traces(
                hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:.2f}%<extra></extra>"
            )
            _apply_carp_layout(
                fig_dist,
                height=320,
                xaxis_title="",
                yaxis_title="Balance Share (%)",
                legend_title="IFRS 9 Stage",
            )
            _apply_quarterly_xaxis(
                fig_dist,
                dist_df["quarter"].tolist(),
                year_only_labels=False,
                every_n_years=1,
            )
            st.plotly_chart(fig_dist, width="stretch", theme=None)

    with tab3:
        st.subheader("Quarterly Allowance for Credit Losses (ACL) Roll-Forward")
        f1, f2 = st.columns(2)
        rf_scen = f1.selectbox(
            "Roll-Forward Scenario",
            options=["weighted", "base", "adverse", "severe"],
            index=0,
            format_func=_format_scenario_label,
        )
        rf_regime = f2.selectbox(
            "Accounting Standard",
            options=["cecl", "ifrs9"],
            index=0,
            format_func=_format_regime_label,
        )

        rf_view = res.acl_rollforward.loc[
            (res.acl_rollforward["scenario"] == rf_scen)
            & (res.acl_rollforward["regime"] == rf_regime)
        ]
        _render_acl_rollforward_table(rf_view)

        p1, p2 = st.columns(2)
        pnl_view = res.pnl_schedule.loc[res.pnl_schedule["scenario"] == rf_scen]
        rf_scen_lbl = _format_scenario_label(rf_scen)

        with p1:
            st.subheader(f"Quarterly PPNR vs. Credit Provisions ({rf_scen_lbl})")
            fig_pnl = go.Figure()
            fig_pnl.add_trace(
                go.Bar(
                    x=pnl_view["quarter"],
                    y=pnl_view["ppnr"],
                    name="PPNR",
                    marker_color=CARP_PALETTE["green"],
                    hovertemplate="<b>%{x}</b><br>PPNR: $%{y:,.0f}<extra></extra>",
                )
            )
            fig_pnl.add_trace(
                go.Bar(
                    x=pnl_view["quarter"],
                    y=pnl_view["provision_cecl"],
                    name="CECL Provision",
                    marker_color=CARP_PALETTE["red"],
                    hovertemplate="<b>%{x}</b><br>CECL Provision: $%{y:,.0f}<extra></extra>",
                )
            )
            fig_pnl.add_trace(
                go.Bar(
                    x=pnl_view["quarter"],
                    y=pnl_view["provision_ifrs9"],
                    name="IFRS 9 Provision",
                    marker_color=CARP_PALETTE["sky_blue"],
                    hovertemplate="<b>%{x}</b><br>IFRS 9 Provision: $%{y:,.0f}<extra></extra>",
                )
            )
            fig_pnl.update_layout(barmode="group")
            _apply_carp_layout(fig_pnl, height=370, yaxis_title="USD ($)")
            _apply_quarterly_xaxis(
                fig_pnl,
                pnl_view["quarter"].tolist(),
                year_only_labels=False,
                every_n_years=1,
            )
            st.plotly_chart(fig_pnl, width="stretch", theme=None)

        with p2:
            st.subheader(f"CET1 Capital Ratio Trajectory ({rf_scen_lbl})")
            fig_cet1 = go.Figure()
            fig_cet1.add_trace(
                go.Scatter(
                    x=pnl_view["quarter"],
                    y=pnl_view["cet1_ratio_cecl_pct"],
                    mode="lines+markers",
                    name="CET1 Ratio (CECL)",
                    line={"color": CARP_PALETTE["red"], "width": 3},
                    hovertemplate="<b>%{x}</b><br>CECL CET1: %{y:.2f}%<extra></extra>",
                )
            )
            fig_cet1.add_trace(
                go.Scatter(
                    x=pnl_view["quarter"],
                    y=pnl_view["cet1_ratio_ifrs9_pct"],
                    mode="lines+markers",
                    name="CET1 Ratio (IFRS 9)",
                    line={"color": CARP_PALETTE["sky_blue"], "width": 3, "dash": "dash"},
                    hovertemplate="<b>%{x}</b><br>IFRS 9 CET1: %{y:.2f}%<extra></extra>",
                )
            )
            fig_cet1.add_hline(
                y=7.0,
                line_dash="dash",
                line_color=CARP_PALETTE["bright_red"],
                annotation_text="7.0% Basel III Min + CCB",
                annotation_font_color=CARP_PALETTE["bright_red"],
            )
            _apply_carp_layout(fig_cet1, height=370, yaxis_title="CET1 Ratio (%)")
            _apply_quarterly_xaxis(
                fig_cet1,
                pnl_view["quarter"].tolist(),
                year_only_labels=False,
                every_n_years=1,
            )
            st.plotly_chart(fig_cet1, width="stretch", theme=None)

        st.subheader("Cumulative Multi-Quarter P&L and Capital Executive Summary")
        _render_executive_pnl_table(res.executive_summary)

    with tab4:
        st.subheader("Model Validation, OOT Backtesting & Sensitivity Diagnostics")
        st.caption(
            "Quantitative validation diagnostics inspired by foundational MRM principles "
            "(originally articulated in SR 11-7, superseded by interagency SR 26-2 on April 17, "
            "2026). Illustrative technical validation on synthetic historical panels - not formal "
            "regulatory compliance."
        )
        scorecard_df, backtest_df, vif_df = _cached_oot_diagnostics(oot_quarters=16)
        cecl_tornado_df, cet1_tornado_df = _cached_tornado(
            n_loans=int(n_loans),
            seed=int(seed),
            horizon_quarters=20,
            rollforward_quarters=int(rollforward_quarters),
            unemp_shock_pp=float(unemp_shock_pp),
            ff_shock_bps=int(ff_shock_bps),
            cpi_shock_pp=float(cpi_shock_pp),
            apply_shock_to_base=bool(apply_shock_to_base),
            w_base=weights.base,
            w_adv=weights.adverse,
            w_sev=weights.severe,
            deposit_beta=float(deposit_beta),
            initial_cet1_pct=float(initial_cet1_pct),
        )

        n_pass = int((scorecard_df["rag_status"] == "PASS").sum())
        n_watch = int((scorecard_df["rag_status"] == "WATCH").sum())
        n_fail = int((scorecard_df["rag_status"] == "FAIL").sum())
        vif_badges = "".join(
            f'<span class="carp-badge carp-badge-info">'
            f"VIF {_format_feature_label(str(r.feature))}: {r.vif:.2f} ({r.rag_status})</span>"
            for r in vif_df.itertuples(index=False)
        )
        st.markdown(
            f"""
            <div class="carp-badge-row" style="margin-bottom: 0.9rem;">
                <span class="carp-badge carp-badge-pass">MRM PASS: {n_pass}/9</span>
                <span class="carp-badge carp-badge-warn">WATCH: {n_watch}/9</span>
                <span class="carp-badge carp-badge-breach">FAIL: {n_fail}/9</span>
                {vif_badges}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            "**Model Validation Scorecard (44Q Train / 16Q OOT Holdout Accuracy; "
            "60Q Full-Sample Residual Diagnostics)**"
        )
        _render_validation_scorecard_table(scorecard_df)

        st.subheader("Chronological Out-of-Time (OOT) Satellite Backtest: Actual vs. Predicted")
        b1, b2 = st.columns(2)
        bt_seg = b1.selectbox(
            "Backtest Segment",
            options=list(VALID_SEGMENTS),
            index=0,
            format_func=_format_segment_label,
            key="bt_seg",
        )
        bt_target = b2.selectbox(
            "Risk Parameter Target",
            options=["pd", "lgd", "cure"],
            index=0,
            format_func=lambda x: TARGET_LONG_LABELS[x],
            key="bt_target",
        )
        bt_view = backtest_df.loc[
            (backtest_df["segment"] == bt_seg) & (backtest_df["target"] == bt_target)
        ].sort_values("quarter_index")
        oot_only = bt_view.loc[bt_view["split"] == "out_of_time"]
        oot_start_q = str(oot_only["quarter"].iloc[0])
        oot_end_q = str(oot_only["quarter"].iloc[-1])

        fig_bt = go.Figure()
        fig_bt.add_trace(
            go.Scatter(
                x=bt_view["quarter"],
                y=bt_view["actual"] * 100.0,
                mode="lines+markers",
                name="Realized Actual (%)",
                line={"color": CARP_PALETTE["text_primary"], "width": 2.4},
                marker={"size": 5, "color": CARP_PALETTE["sky_blue"]},
                hovertemplate="<b>%{x}</b><br>Actual: %{y:.2f}%<extra></extra>",
            )
        )
        fig_bt.add_trace(
            go.Scatter(
                x=bt_view["quarter"],
                y=bt_view["predicted"] * 100.0,
                mode="lines",
                name="Satellite Model Predicted (%)",
                line={"color": CARP_PALETTE["red"], "width": 2.8, "dash": "dash"},
                hovertemplate="<b>%{x}</b><br>Predicted: %{y:.2f}%<extra></extra>",
            )
        )
        fig_bt.add_vrect(
            x0=oot_start_q,
            x1=oot_end_q,
            fillcolor="rgba(246, 180, 14, 0.14)",
            line_width=0,
            annotation_text="OOT Holdout (16Q)",
            annotation_position="top left",
            annotation_font_color=CARP_PALETTE["yellow"],
        )
        fig_bt.add_vline(
            x=oot_start_q,
            line_dash="dot",
            line_color=CARP_PALETTE["yellow"],
            line_width=1.5,
        )
        _apply_carp_layout(
            fig_bt,
            height=380,
            title=(
                f"{_format_segment_label(bt_seg)} - "
                f"{_format_target_label(bt_target)} Chronological OOT Backtest"
            ),
            xaxis_title="Historical Quarter",
            yaxis_title="Rate (%)",
            legend_title="Series",
        )
        _apply_quarterly_xaxis(
            fig_bt,
            bt_view["quarter"].tolist(),
            year_only_labels=True,
            every_n_years=2,
        )
        st.plotly_chart(fig_bt, width="stretch", theme=None)

        st.subheader("One-at-a-Time (OAT) Tornado Sensitivity Analysis")
        t1, t2 = st.columns(2)
        with t1:
            fig_t_cecl = _build_tornado_figure(
                cecl_tornado_df,
                title=(
                    f"Weighted CECL ECL Sensitivity "
                    f"(Base: ${float(cecl_tornado_df['base_value'].iloc[0]):.2f}M)"
                ),
                xaxis_title="Change in Weighted CECL ECL ($M vs Base)",
                unit_suffix="M",
                low_color=CARP_PALETTE["sky_blue"],
                high_color=CARP_PALETTE["red"],
            )
            st.plotly_chart(fig_t_cecl, width="stretch", theme=None)

        with t2:
            fig_t_cet1 = _build_tornado_figure(
                cet1_tornado_df,
                title=(
                    f"Severe Trough CET1 Sensitivity "
                    f"(Base: {float(cet1_tornado_df['base_value'].iloc[0]):.2f}%)"
                ),
                xaxis_title="Change in Severe Trough CET1 Ratio (pp vs Base)",
                unit_suffix="%",
                low_color=CARP_PALETTE["green"],
                high_color=CARP_PALETTE["red"],
            )
            st.plotly_chart(fig_t_cet1, width="stretch", theme=None)

        with st.expander("Inspect Tornado Sensitivity & Full Satellite Regression Tables"):
            st.markdown("**Weighted CECL ECL ($M) Sensitivity Table**")
            _render_tornado_table(cecl_tornado_df, is_currency=True)
            st.markdown("**Severe Trough CET1 Ratio (%) Sensitivity Table**")
            _render_tornado_table(cet1_tornado_df, is_currency=False)
            st.markdown("**Full-Sample statsmodels Satellite Diagnostics**")
            _render_satellite_diagnostics_table(suite.diagnostics_summary())

        st.subheader("Export Stress Test & Validation Reports")
        d1, d2, d3, d4, d5 = st.columns(5)
        d1.download_button(
            "Scenario Summary (CSV)",
            data=res.acl_engine_result.scenario_summary.to_csv(index=False).encode("utf-8"),
            file_name="cecl_ifrs9_scenario_summary.csv",
            mime="text/csv",
        )
        d2.download_button(
            "ACL Roll-Forward (CSV)",
            data=res.acl_rollforward.to_csv(index=False).encode("utf-8"),
            file_name="acl_rollforward_schedule.csv",
            mime="text/csv",
        )
        d3.download_button(
            "P&L & CET1 (CSV)",
            data=res.pnl_schedule.to_csv(index=False).encode("utf-8"),
            file_name="pnl_cet1_sensitivity.csv",
            mime="text/csv",
        )
        d4.download_button(
            "Validation Scorecard (CSV)",
            data=scorecard_df.to_csv(index=False).encode("utf-8"),
            file_name="mrm_validation_scorecard.csv",
            mime="text/csv",
        )
        d5.download_button(
            "Loan ECL Tape (Parquet)",
            data=_df_to_parquet_bytes(res.acl_engine_result.loan_level_results["weighted"]),
            file_name="weighted_loan_ecl_tape.parquet",
            mime="application/octet-stream",
        )


if __name__ == "__main__":
    main()
