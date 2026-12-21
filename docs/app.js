/* Interactive static showcase for cecl-macro-stress-engine.
 * Loads precomputed verified outputs from data/showcase_snapshot.json.
 */

(function () {
  "use strict";

  const PALETTE = {
    red: "#E2211C",
    redSoft: "rgba(226, 33, 28, 0.78)",
    skyBlue: "#74ACDF",
    skyBlueSoft: "rgba(116, 172, 223, 0.78)",
    green: "#6AA746",
    greenSoft: "rgba(106, 167, 70, 0.72)",
    yellow: "#F6B40E",
    yellowSoft: "rgba(246, 180, 14, 0.72)",
    textPrimary: "#EEEEEB",
    textSecondary: "#C7C7B6",
    textMuted: "#8C8D90",
    grid: "rgba(199, 199, 182, 0.12)",
  };

  const SCENARIO_LABELS = {
    ttc_baseline: "TTC Baseline",
    base: "Base",
    adverse: "Adverse",
    severe: "Severe",
    weighted: "Weighted (50/35/15)",
  };

  const SEGMENT_LABELS = {
    consumer_unsecured: "Consumer Unsecured",
    auto: "Auto",
    sme_commercial: "SME Commercial",
  };

  const TARGET_LABELS = {
    pd: "PD",
    lgd: "LGD",
    cure: "Cure",
  };

  const FEATURE_LABELS = {
    unemployment_rate: "Unemployment Rate",
    fed_funds_rate: "Fed Funds Rate",
    cpi_yoy: "CPI Inflation YoY",
  };

  const SCENARIO_HINTS = {
    weighted: "Showing probability-weighted (50% Base / 35% Adverse / 15% Severe) results. Stage migration chart displays Adverse for single-path Markov dynamics.",
    base: "Showing Base macroeconomic scenario (benign unemployment & gradual rate normalization).",
    adverse: "Showing Adverse macroeconomic scenario (recessionary stress & elevated SICR migration).",
    severe: "Showing Severe macroeconomic scenario (deep downturn, peak SICR cliff, and CET1 drawdown below 7.0% floor).",
  };

  let snapshot = null;
  let activeScenario = "weighted";
  const charts = {};

  function fmtM(val, signed) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    const num = Number(val) / 1e6;
    const prefix = signed && num > 0 ? "+" : num < 0 ? "-" : "";
    return prefix + "$" + Math.abs(num).toFixed(2) + "M";
  }

  function fmtPct(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    const d = digits === undefined ? 2 : digits;
    return Number(val).toFixed(d) + "%";
  }

  function fmtBps(val, signed) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    const num = Number(val);
    const prefix = signed && num > 0 ? "+" : "";
    return prefix + num.toFixed(1) + " bps";
  }

  function fmtNum(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    return Number(val).toFixed(digits === undefined ? 2 : digits);
  }

  function ragBadge(status) {
    const s = String(status || "").toUpperCase();
    const cls = s === "PASS" ? "badge-pass" : s === "WATCH" ? "badge-watch" : "badge-fail";
    return '<span class="badge ' + cls + '">' + s + "</span>";
  }

  function destroyChart(key) {
    if (charts[key]) {
      charts[key].destroy();
      delete charts[key];
    }
  }

  function baseChartOptions(yTitle) {
    return {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: {
            color: PALETTE.textSecondary,
            font: { family: "Inter, sans-serif", size: 12 },
            boxWidth: 12,
          },
        },
        tooltip: {
          backgroundColor: "#1A1918",
          titleColor: PALETTE.textPrimary,
          bodyColor: PALETTE.textSecondary,
          borderColor: "#33322D",
          borderWidth: 1,
        },
      },
      scales: {
        x: {
          ticks: { color: PALETTE.textMuted, font: { size: 11 } },
          grid: { color: PALETTE.grid },
        },
        y: {
          title: yTitle ? { display: true, text: yTitle, color: PALETTE.textMuted, font: { size: 11 } } : undefined,
          ticks: { color: PALETTE.textMuted, font: { size: 11 } },
          grid: { color: PALETTE.grid },
        },
      },
    };
  }

  function populateHeroMeta() {
    const cal = snapshot.meta.calibration;
    const val = snapshot.validation.summary;
    const tests = snapshot.meta.test_suite;

    document.getElementById("meta-balance").textContent = fmtM(cal.drawn_balance, false);
    document.getElementById("meta-loans").textContent = cal.n_loans.toLocaleString() + " loans";
    document.getElementById("meta-mrm").textContent = val.pass_count + "/" + val.total_models + " PASS";
    document.getElementById("meta-tests").textContent = tests.total_tests + " pytest checks";
  }

  function updateKPIs() {
    const scenRow = snapshot.scenario_summary.find((r) => r.scenario === activeScenario);
    const execRow = snapshot.executive_summary.find((r) => r.scenario === activeScenario);
    if (!scenRow) return;

    document.getElementById("kpi-cecl-ecl").textContent = fmtM(scenRow.cecl_ecl, false);
    document.getElementById("kpi-cecl-cov").textContent = "Coverage: " + fmtPct(scenRow.cecl_coverage_pct);

    document.getElementById("kpi-ifrs9-ecl").textContent = fmtM(scenRow.ifrs9_ecl, false);
    document.getElementById("kpi-ifrs9-cov").textContent = "Coverage: " + fmtPct(scenRow.ifrs9_coverage_pct);

    document.getElementById("kpi-gap").textContent = fmtM(scenRow.cecl_vs_ifrs9_gap, true);
    document.getElementById("kpi-gap-bps").textContent = "Spread: " + fmtBps(scenRow.cecl_vs_ifrs9_gap_bps, true);

    document.getElementById("kpi-sicr").textContent = fmtM(scenRow.ifrs9_cliff_impact, true);

    if (execRow) {
      const ceclCet1 = Number(execRow.trough_cet1_cecl_pct);
      const ifrsCet1 = Number(execRow.trough_cet1_ifrs9_pct);
      document.getElementById("kpi-cet1").textContent =
        ceclCet1.toFixed(2) + "% / " + ifrsCet1.toFixed(2) + "%";
      const minFloor = snapshot.meta.calibration.basel_min_plus_ccb_pct;
      const breached = ceclCet1 < minFloor || ifrsCet1 < minFloor;
      const statusEl = document.getElementById("kpi-cet1-status");
      statusEl.innerHTML = breached
        ? '<span class="badge badge-fail">Below ' + minFloor.toFixed(1) + "% floor</span>"
        : '<span class="badge badge-pass">Above ' + minFloor.toFixed(1) + "% floor</span>";
    }

    document.getElementById("scenario-hint").textContent = SCENARIO_HINTS[activeScenario] || "";
  }

  function renderScenarioECLChart() {
    destroyChart("scenarioECL");
    const order = ["ttc_baseline", "base", "adverse", "severe", "weighted"];
    const rows = order
      .map((k) => snapshot.scenario_summary.find((r) => r.scenario === k))
      .filter(Boolean);

    const ctx = document.getElementById("chart-scenario-ecl").getContext("2d");
    charts.scenarioECL = new Chart(ctx, {
      type: "bar",
      data: {
        labels: rows.map((r) => SCENARIO_LABELS[r.scenario] || r.scenario),
        datasets: [
          {
            label: "US GAAP CECL ($M)",
            data: rows.map((r) => Number((r.cecl_ecl / 1e6).toFixed(2))),
            backgroundColor: PALETTE.redSoft,
            borderColor: PALETTE.red,
            borderWidth: 1,
            borderRadius: 4,
          },
          {
            label: "IFRS 9 ($M)",
            data: rows.map((r) => Number((r.ifrs9_ecl / 1e6).toFixed(2))),
            backgroundColor: PALETTE.skyBlueSoft,
            borderColor: PALETTE.skyBlue,
            borderWidth: 1,
            borderRadius: 4,
          },
        ],
      },
      options: baseChartOptions("Expected Credit Loss ($M)"),
    });
  }

  function renderSegmentECLChart() {
    destroyChart("segmentECL");
    document.getElementById("segment-scenario-label").textContent =
      SCENARIO_LABELS[activeScenario] || activeScenario;

    const rows = snapshot.segment_attribution.filter((r) => r.scenario === activeScenario);
    const ctx = document.getElementById("chart-segment-ecl").getContext("2d");
    charts.segmentECL = new Chart(ctx, {
      type: "bar",
      data: {
        labels: rows.map((r) => SEGMENT_LABELS[r.segment] || r.segment),
        datasets: [
          {
            label: "US GAAP CECL ($M)",
            data: rows.map((r) => Number((r.cecl_ecl / 1e6).toFixed(2))),
            backgroundColor: PALETTE.redSoft,
            borderColor: PALETTE.red,
            borderWidth: 1,
            borderRadius: 4,
          },
          {
            label: "IFRS 9 ($M)",
            data: rows.map((r) => Number((r.ifrs9_ecl / 1e6).toFixed(2))),
            backgroundColor: PALETTE.skyBlueSoft,
            borderColor: PALETTE.skyBlue,
            borderWidth: 1,
            borderRadius: 4,
          },
        ],
      },
      options: baseChartOptions("Segment ECL ($M)"),
    });
  }

  function renderScenarioSummaryTable() {
    const tbody = document.getElementById("table-scenario-summary");
    const order = ["ttc_baseline", "base", "adverse", "severe", "weighted"];
    const html = order
      .map((key) => {
        const s = snapshot.scenario_summary.find((r) => r.scenario === key);
        if (!s) return "";
        const e = snapshot.executive_summary.find((r) => r.scenario === key);
        const isHighlight = key === activeScenario ? ' class="row-highlight"' : "";
        const nim = e ? fmtPct(e.avg_nim_pct) : "-";
        const cet1 = e
          ? Number(e.trough_cet1_cecl_pct).toFixed(2) + "% / " + Number(e.trough_cet1_ifrs9_pct).toFixed(2) + "%"
          : "-";
        return (
          "<tr" + isHighlight + ">" +
          "<td>" + (SCENARIO_LABELS[key] || key) + "</td>" +
          '<td class="right num">' + fmtM(s.cecl_ecl, false) + "</td>" +
          '<td class="right num">' + fmtPct(s.cecl_coverage_pct) + "</td>" +
          '<td class="right num">' + fmtM(s.ifrs9_ecl, false) + "</td>" +
          '<td class="right num">' + fmtPct(s.ifrs9_coverage_pct) + "</td>" +
          '<td class="right num">' + fmtM(s.cecl_vs_ifrs9_gap, true) + "</td>" +
          '<td class="right num">' + fmtM(s.ifrs9_cliff_impact, true) + "</td>" +
          '<td class="right num">' + nim + "</td>" +
          '<td class="right num">' + cet1 + "</td>" +
          "</tr>"
        );
      })
      .join("");
    tbody.innerHTML = html;
  }

  function renderMacroUnempChart() {
    destroyChart("macroUnemp");
    const base = snapshot.macro_paths.base || [];
    const adverse = snapshot.macro_paths.adverse || [];
    const severe = snapshot.macro_paths.severe || [];
    const labels = base.map((r) => "Q" + r.quarter_index);

    const ctx = document.getElementById("chart-macro-unemp").getContext("2d");
    charts.macroUnemp = new Chart(ctx, {
      type: "line",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Base",
            data: base.map((r) => r.unemployment_rate),
            borderColor: PALETTE.green,
            backgroundColor: PALETTE.greenSoft,
            borderWidth: activeScenario === "base" ? 3 : 2,
            tension: 0.25,
            pointRadius: 2,
          },
          {
            label: "Adverse",
            data: adverse.map((r) => r.unemployment_rate),
            borderColor: PALETTE.yellow,
            backgroundColor: PALETTE.yellowSoft,
            borderWidth: activeScenario === "adverse" ? 3 : 2,
            tension: 0.25,
            pointRadius: 2,
          },
          {
            label: "Severe",
            data: severe.map((r) => r.unemployment_rate),
            borderColor: PALETTE.red,
            backgroundColor: PALETTE.redSoft,
            borderWidth: activeScenario === "severe" ? 3 : 2,
            tension: 0.25,
            pointRadius: 2,
          },
        ],
      },
      options: baseChartOptions("Unemployment Rate (%)"),
    });
  }

  function renderStageMigrationChart() {
    destroyChart("stageMigration");
    const singleScen = activeScenario === "weighted" ? "adverse" : activeScenario;
    document.getElementById("stage-scenario-label").textContent =
      SCENARIO_LABELS[singleScen] || singleScen;

    const rows = snapshot.stage_migrations[singleScen] || [];
    const labels = rows.map((r) => "Q" + r.quarter_index);

    const opts = baseChartOptions("Portfolio Share (%)");
    opts.scales.y.stacked = true;
    opts.scales.y.max = 100;
    opts.scales.x.stacked = true;

    const ctx = document.getElementById("chart-stage-migration").getContext("2d");
    charts.stageMigration = new Chart(ctx, {
      type: "bar",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Stage 1 (Performing)",
            data: rows.map((r) => Number((r.stage_1_share * 100).toFixed(2))),
            backgroundColor: PALETTE.greenSoft,
            borderColor: PALETTE.green,
            borderWidth: 1,
          },
          {
            label: "Stage 2 (SICR)",
            data: rows.map((r) => Number((r.stage_2_share * 100).toFixed(2))),
            backgroundColor: PALETTE.yellowSoft,
            borderColor: PALETTE.yellow,
            borderWidth: 1,
          },
          {
            label: "Stage 3 (Impaired)",
            data: rows.map((r) => Number((r.stage_3_share * 100).toFixed(2))),
            backgroundColor: PALETTE.redSoft,
            borderColor: PALETTE.red,
            borderWidth: 1,
          },
        ],
      },
      options: opts,
    });
  }

  function renderCET1Chart() {
    destroyChart("cet1Path");
    document.getElementById("cet1-scenario-label").textContent =
      SCENARIO_LABELS[activeScenario] || activeScenario;

    const rows = snapshot.pnl_schedule.filter((r) => r.scenario === activeScenario);
    const labels = rows.map((r) => r.quarter || "Q" + r.quarter_index);
    const floor = snapshot.meta.calibration.basel_min_plus_ccb_pct;

    const ctx = document.getElementById("chart-cet1-path").getContext("2d");
    charts.cet1Path = new Chart(ctx, {
      type: "line",
      data: {
        labels: labels,
        datasets: [
          {
            label: "CECL CET1 (%)",
            data: rows.map((r) => Number(r.cet1_ratio_cecl_pct.toFixed(2))),
            borderColor: PALETTE.red,
            backgroundColor: PALETTE.redSoft,
            borderWidth: 2.5,
            tension: 0.2,
            pointRadius: 3,
          },
          {
            label: "IFRS 9 CET1 (%)",
            data: rows.map((r) => Number(r.cet1_ratio_ifrs9_pct.toFixed(2))),
            borderColor: PALETTE.skyBlue,
            backgroundColor: PALETTE.skyBlueSoft,
            borderWidth: 2.5,
            tension: 0.2,
            pointRadius: 3,
          },
          {
            label: "Basel III Min + CCB (7.0%)",
            data: rows.map(() => floor),
            borderColor: PALETTE.yellow,
            borderDash: [6, 4],
            borderWidth: 1.5,
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: baseChartOptions("CET1 Ratio (%)"),
    });
  }

  function renderPPNRProvChart() {
    destroyChart("ppnrProv");
    document.getElementById("ppnr-scenario-label").textContent =
      SCENARIO_LABELS[activeScenario] || activeScenario;

    const rows = snapshot.pnl_schedule.filter((r) => r.scenario === activeScenario);
    const labels = rows.map((r) => r.quarter || "Q" + r.quarter_index);

    const ctx = document.getElementById("chart-ppnr-prov").getContext("2d");
    charts.ppnrProv = new Chart(ctx, {
      type: "bar",
      data: {
        labels: labels,
        datasets: [
          {
            label: "PPNR ($M)",
            data: rows.map((r) => Number((r.ppnr / 1e6).toFixed(2))),
            backgroundColor: PALETTE.greenSoft,
            borderColor: PALETTE.green,
            borderWidth: 1,
            borderRadius: 3,
          },
          {
            label: "CECL Provision ($M)",
            data: rows.map((r) => Number((r.provision_cecl / 1e6).toFixed(2))),
            backgroundColor: PALETTE.redSoft,
            borderColor: PALETTE.red,
            borderWidth: 1,
            borderRadius: 3,
          },
        ],
      },
      options: baseChartOptions("Quarterly Amount ($M)"),
    });
  }

  function renderRollforwardTable() {
    document.getElementById("rollforward-scenario-label").textContent =
      SCENARIO_LABELS[activeScenario] || activeScenario;

    const rows = snapshot.acl_rollforward.filter(
      (r) => r.scenario === activeScenario && r.regime === "cecl"
    );
    const tbody = document.getElementById("table-acl-rollforward");
    tbody.innerHTML = rows
      .map((r) => {
        return (
          "<tr>" +
          '<td class="num">' + (r.quarter || "Q" + r.quarter_index) + "</td>" +
          '<td class="right num">' + fmtM(r.beginning_acl, false) + "</td>" +
          '<td class="right num">' + fmtM(r.provision_expense, true) + "</td>" +
          '<td class="right num">' + fmtM(r.gross_charge_offs, false) + "</td>" +
          '<td class="right num">' + fmtM(r.recoveries, false) + "</td>" +
          '<td class="right num">' + fmtM(r.ending_acl, false) + "</td>" +
          '<td class="right num">' + fmtPct(r.ending_acl_coverage_pct) + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  function renderTornadoCharts() {
    destroyChart("tornadoCecl");
    const ceclRows = snapshot.validation.cecl_tornado;
    const ceclOpts = baseChartOptions(null);
    ceclOpts.indexAxis = "y";
    ceclOpts.scales.x.title = { display: true, text: "CECL ECL Delta ($M)", color: PALETTE.textMuted, font: { size: 11 } };

    charts.tornadoCecl = new Chart(
      document.getElementById("chart-tornado-cecl").getContext("2d"),
      {
        type: "bar",
        data: {
          labels: ceclRows.map((r) => r.driver),
          datasets: [
            {
              label: "Downside / Low Shock ($M)",
              data: ceclRows.map((r) => Number((r.low_delta / 1e6).toFixed(2))),
              backgroundColor: PALETTE.skyBlueSoft,
              borderColor: PALETTE.skyBlue,
              borderWidth: 1,
            },
            {
              label: "Upside / High Shock ($M)",
              data: ceclRows.map((r) => Number((r.high_delta / 1e6).toFixed(2))),
              backgroundColor: PALETTE.redSoft,
              borderColor: PALETTE.red,
              borderWidth: 1,
            },
          ],
        },
        options: ceclOpts,
      }
    );

    destroyChart("tornadoCet1");
    const cet1Rows = snapshot.validation.cet1_tornado;
    const cet1Opts = baseChartOptions(null);
    cet1Opts.indexAxis = "y";
    cet1Opts.scales.x.title = { display: true, text: "Severe Trough CET1 Delta (bps)", color: PALETTE.textMuted, font: { size: 11 } };

    charts.tornadoCet1 = new Chart(
      document.getElementById("chart-tornado-cet1").getContext("2d"),
      {
        type: "bar",
        data: {
          labels: cet1Rows.map((r) => r.driver),
          datasets: [
            {
              label: "Low Shock (bps)",
              data: cet1Rows.map((r) => Number((r.low_delta * 100).toFixed(1))),
              backgroundColor: PALETTE.greenSoft,
              borderColor: PALETTE.green,
              borderWidth: 1,
            },
            {
              label: "High Shock (bps)",
              data: cet1Rows.map((r) => Number((r.high_delta * 100).toFixed(1))),
              backgroundColor: PALETTE.redSoft,
              borderColor: PALETTE.red,
              borderWidth: 1,
            },
          ],
        },
        options: cet1Opts,
      }
    );
  }

  function renderMRMTables() {
    const scBody = document.getElementById("table-mrm-scorecard");
    scBody.innerHTML = snapshot.validation.scorecard
      .map((r) => {
        return (
          "<tr>" +
          "<td>" + (SEGMENT_LABELS[r.segment] || r.segment) + "</td>" +
          "<td>" + (TARGET_LABELS[r.target] || r.target) + "</td>" +
          '<td class="right num">' + fmtPct(r.oot_mape_pct) + "</td>" +
          '<td class="right num">' + fmtNum(r.oot_is_rmse_ratio, 2) + "x</td>" +
          '<td class="right num">' + fmtPct(r.oot_directional_acc_pct, 1) + "</td>" +
          '<td class="right num">' + fmtNum(r.durbin_watson, 2) + "</td>" +
          '<td class="right num">' + fmtNum(r.max_vif, 2) + "</td>" +
          '<td class="right num">' + fmtNum(r.jb_pvalue, 3) + "</td>" +
          '<td class="right num">' + fmtNum(r.bp_pvalue, 3) + "</td>" +
          '<td class="right">' + ragBadge(r.rag_status) + "</td>" +
          "</tr>"
        );
      })
      .join("");

    const vifBody = document.getElementById("table-vif");
    const vifMax = snapshot.validation.summary.thresholds.vif_pass_max;
    vifBody.innerHTML = snapshot.validation.vif_table
      .map((r) => {
        return (
          "<tr>" +
          "<td>" + (FEATURE_LABELS[r.feature] || r.feature) + "</td>" +
          '<td class="right num">' + fmtNum(r.vif, 2) + "</td>" +
          '<td class="right num">&lt;= ' + fmtNum(vifMax, 1) + "</td>" +
          '<td class="right">' + ragBadge(r.rag_status) + "</td>" +
          "</tr>"
        );
      })
      .join("");

    const ts = snapshot.meta.test_suite;
    const testEl = document.getElementById("test-suite-summary");
    testEl.innerHTML =
      '<p style="margin-top:0;color:var(--text-secondary);font-size:12.5px;">' +
      ts.note +
      "</p>" +
      '<div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:10px;">' +
      ts.test_files
        .map((f) => '<span class="badge badge-info" style="text-transform:none;">' + f + "</span>")
        .join("") +
      "</div>";
  }

  function renderScenarioDependent() {
    updateKPIs();
    renderSegmentECLChart();
    renderScenarioSummaryTable();
    renderMacroUnempChart();
    renderStageMigrationChart();
    renderCET1Chart();
    renderPPNRProvChart();
    renderRollforwardTable();
  }

  function bindScenarioSelector() {
    const container = document.getElementById("scenario-pills");
    container.addEventListener("click", function (ev) {
      const btn = ev.target.closest("button[data-scenario]");
      if (!btn) return;
      activeScenario = btn.getAttribute("data-scenario");
      container.querySelectorAll("button").forEach((b) => {
        const isActive = b === btn;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-selected", String(isActive));
      });
      renderScenarioDependent();
    });
  }

  async function init() {
    const banner = document.getElementById("status-banner");
    try {
      const resp = await fetch("data/showcase_snapshot.json", { cache: "no-store" });
      if (!resp.ok) {
        throw new Error("HTTP " + resp.status + " loading showcase_snapshot.json");
      }
      snapshot = await resp.json();
      banner.classList.add("hidden");

      populateHeroMeta();
      renderScenarioECLChart();
      renderTornadoCharts();
      renderMRMTables();
      renderScenarioDependent();
      bindScenarioSelector();
    } catch (err) {
      banner.textContent =
        "Failed to load data/showcase_snapshot.json (" +
        err.message +
        "). Serve docs/ over HTTP or open via GitHub Pages.";
      banner.style.borderColor = PALETTE.red;
      banner.style.color = PALETTE.textPrimary;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
