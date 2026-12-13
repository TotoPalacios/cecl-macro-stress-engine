"""Executive CFO & Risk Manager Simulator for CECL (ASC 326) & IFRS 9 Stress Testing.

Launch with:
    python -m streamlit run src/cecl_macro_stress_engine/dashboard/app.py
"""

from __future__ import annotations

import io

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow as pa
import pyarrow.parquet as pq
import streamlit as st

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

SCENARIO_COLORS: dict[str, str] = {
    "ttc_baseline": "#64748b",
    "base": "#2563eb",
    "adverse": "#d97706",
    "severe": "#dc2626",
    "weighted": "#0f766e",
}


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


def main() -> None:
    """Render the Streamlit CECL & IFRS 9 macroeconomic stress testing dashboard."""
    st.set_page_config(
        page_title="CECL & IFRS 9 Macro Stress Engine",
        page_icon=":bar_chart:",
        layout="wide",
    )

    st.title("CECL (ASC 326) & IFRS 9 Macroeconomic Stress Testing Engine")
    st.caption(
        "Institutional Provisioning, SICR Stage Migration, ACL Roll-Forward, "
        "and P&L / CET1 Capital Sensitivity Simulator"
    )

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
        delta=f"{float(w_row['migrated_1_to_2_share_pct']):.1f}% bal. S1->S2",
        delta_color="inverse",
    )
    k5.metric(
        "Severe Trough CET1 (CECL)",
        f"{float(sev_exec['trough_cet1_cecl_pct']):.2f}%",
        delta=f"{float(sev_exec['max_cet1_drawdown_cecl_bps']):+.0f} bps vs start",
        delta_color="normal",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "CECL vs. IFRS 9 Overview",
            "Macro Paths & Stage Migration",
            "ACL Roll-Forward & P&L / CET1",
            "Governance & Report Export",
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
            comp_df["regime"] = comp_df["regime"].map(
                {"cecl_ecl": "US GAAP CECL (Lifetime)", "ifrs9_ecl": "IFRS 9 (12m / Lifetime)"}
            )
            fig_comp = px.bar(
                comp_df,
                x="scenario",
                y="ecl",
                color="regime",
                barmode="group",
                color_discrete_sequence=["#1d4ed8", "#0d9488"],
                labels={"ecl": "Expected Credit Loss ($)", "scenario": "Scenario"},
            )
            fig_comp.update_layout(height=380, legend_title_text="Accounting Standard")
            st.plotly_chart(fig_comp, width="stretch")

        with col_b:
            st.subheader("Weighted ECL Bridge: TTC -> IFRS 9 Cliff -> CECL")
            wf_labels = [
                "TTC IFRS 9",
                "Macro Param Shock",
                "IFRS 9 SICR Cliff",
                "Weighted IFRS 9",
                "Stage 1 Lifetime Gap",
                "Weighted CECL",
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
                    increasing={"marker": {"color": "#dc2626"}},
                    totals={"marker": {"color": "#1d4ed8"}},
                )
            )
            fig_wf.update_layout(height=380, yaxis_title="Reserve Amount ($)")
            st.plotly_chart(fig_wf, width="stretch")

        st.subheader("Weighted Segment Attribution Breakdown")
        seg_w = res.acl_engine_result.segment_attribution.loc[
            res.acl_engine_result.segment_attribution["scenario"] == "weighted"
        ]
        st.dataframe(seg_w, width="stretch", hide_index=True)

    with tab2:
        st.subheader("Multi-Quarter Macroeconomic Scenario Trajectories")
        combined_macro = pd.concat(list(scenarios.values()), ignore_index=True)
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
                color="scenario",
                color_discrete_map=SCENARIO_COLORS,
                title=title_txt,
            )
            fig_m.update_layout(height=300, xaxis_title="", yaxis_title="%", legend_title="")
            col_slot.plotly_chart(fig_m, width="stretch")

        s1_col, s2_col = st.columns(2)
        with s1_col:
            st.subheader("IFRS 9 Stage Balance Mix Across Scenarios")
            stg_df = res.acl_engine_result.stage_attribution.loc[
                res.acl_engine_result.stage_attribution["scenario"].isin(VALID_SCENARIOS)
            ].copy()
            stg_df["Stage"] = "Stage " + stg_df["stressed_stage"].astype(str)
            fig_stg = px.bar(
                stg_df,
                x="scenario",
                y="balance_share_pct",
                color="Stage",
                barmode="stack",
                color_discrete_map={
                    "Stage 1": "#16a34a",
                    "Stage 2": "#f59e0b",
                    "Stage 3": "#dc2626",
                },
                labels={"balance_share_pct": "Portfolio Balance Share (%)"},
            )
            fig_stg.update_layout(height=360)
            st.plotly_chart(fig_stg, width="stretch")

        with s2_col:
            st.subheader("Markov Stage Migration Path (Quarterly Forecast)")
            c_sc, c_sg = st.columns(2)
            sel_scen: ScenarioName = c_sc.selectbox(
                "Migration Scenario",
                options=list(VALID_SCENARIOS),
                index=2,
            )
            sel_seg = c_sg.selectbox("Segment", options=list(VALID_SEGMENTS), index=0)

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
                color_discrete_map={
                    "Stage 1": "#16a34a",
                    "Stage 2": "#f59e0b",
                    "Stage 3": "#dc2626",
                },
                labels={"Share": "Balance Share (%)"},
            )
            fig_dist.update_layout(height=300, xaxis_title="")
            st.plotly_chart(fig_dist, width="stretch")

    with tab3:
        st.subheader("Quarterly Allowance for Credit Losses (ACL) Roll-Forward")
        f1, f2 = st.columns(2)
        rf_scen = f1.selectbox(
            "Roll-Forward Scenario",
            options=["weighted", "base", "adverse", "severe"],
            index=0,
        )
        rf_regime = f2.selectbox("Accounting Standard", options=["cecl", "ifrs9"], index=0)

        rf_view = res.acl_rollforward.loc[
            (res.acl_rollforward["scenario"] == rf_scen)
            & (res.acl_rollforward["regime"] == rf_regime)
        ]
        st.dataframe(rf_view, width="stretch", hide_index=True)

        p1, p2 = st.columns(2)
        pnl_view = res.pnl_schedule.loc[res.pnl_schedule["scenario"] == rf_scen]

        with p1:
            st.subheader(f"Quarterly PPNR vs. Credit Provisions ({rf_scen.upper()})")
            fig_pnl = go.Figure()
            fig_pnl.add_trace(
                go.Bar(
                    x=pnl_view["quarter"],
                    y=pnl_view["ppnr"],
                    name="PPNR",
                    marker_color="#2563eb",
                )
            )
            fig_pnl.add_trace(
                go.Bar(
                    x=pnl_view["quarter"],
                    y=pnl_view["provision_cecl"],
                    name="CECL Provision",
                    marker_color="#dc2626",
                )
            )
            fig_pnl.add_trace(
                go.Bar(
                    x=pnl_view["quarter"],
                    y=pnl_view["provision_ifrs9"],
                    name="IFRS 9 Provision",
                    marker_color="#d97706",
                )
            )
            fig_pnl.update_layout(barmode="group", height=360, yaxis_title="USD ($)")
            st.plotly_chart(fig_pnl, width="stretch")

        with p2:
            st.subheader(f"CET1 Capital Ratio Trajectory ({rf_scen.upper()})")
            fig_cet1 = go.Figure()
            fig_cet1.add_trace(
                go.Scatter(
                    x=pnl_view["quarter"],
                    y=pnl_view["cet1_ratio_cecl_pct"],
                    mode="lines+markers",
                    name="CET1 Ratio (CECL)",
                    line={"color": "#1d4ed8", "width": 3},
                )
            )
            fig_cet1.add_trace(
                go.Scatter(
                    x=pnl_view["quarter"],
                    y=pnl_view["cet1_ratio_ifrs9_pct"],
                    mode="lines+markers",
                    name="CET1 Ratio (IFRS 9)",
                    line={"color": "#0d9488", "width": 3, "dash": "dash"},
                )
            )
            fig_cet1.add_hline(
                y=7.0,
                line_dash="dot",
                line_color="#dc2626",
                annotation_text="7.0% Basel III Min + CCB",
            )
            fig_cet1.update_layout(height=360, yaxis_title="CET1 Ratio (%)")
            st.plotly_chart(fig_cet1, width="stretch")

        st.subheader("Cumulative Multi-Quarter P&L and Capital Executive Summary")
        st.dataframe(res.executive_summary, width="stretch", hide_index=True)

    with tab4:
        st.subheader("Econometric Satellite Model Diagnostics (statsmodels Logit-OLS)")
        st.dataframe(suite.diagnostics_summary(), width="stretch", hide_index=True)

        st.subheader("Export Stress Test Reports")
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button(
            "Download Scenario Summary (CSV)",
            data=res.acl_engine_result.scenario_summary.to_csv(index=False).encode("utf-8"),
            file_name="cecl_ifrs9_scenario_summary.csv",
            mime="text/csv",
        )
        d2.download_button(
            "Download ACL Roll-Forward (CSV)",
            data=res.acl_rollforward.to_csv(index=False).encode("utf-8"),
            file_name="acl_rollforward_schedule.csv",
            mime="text/csv",
        )
        d3.download_button(
            "Download P&L & CET1 Schedule (CSV)",
            data=res.pnl_schedule.to_csv(index=False).encode("utf-8"),
            file_name="pnl_cet1_sensitivity.csv",
            mime="text/csv",
        )
        d4.download_button(
            "Download Weighted Loan ECL (Parquet)",
            data=_df_to_parquet_bytes(res.acl_engine_result.loan_level_results["weighted"]),
            file_name="weighted_loan_ecl_tape.parquet",
            mime="application/octet-stream",
        )


if __name__ == "__main__":
    main()
