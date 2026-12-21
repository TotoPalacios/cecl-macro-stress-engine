/* Interactive static showcase for cecl-macro-stress-engine.
 * Loads precomputed verified outputs from data/showcase_snapshot.json.
 */

(function () {
  "use strict";

  const PALETTE = {
    crimson: "#DC2626",
    crimsonSoft: "rgba(220, 38, 38, 0.78)",
    silver: "#A1A1AA",
    silverBright: "#E4E4E7",
    silverSoft: "rgba(161, 161, 170, 0.72)",
    silverMuted: "rgba(161, 161, 170, 0.34)",
    emerald: "#22C55E",
    amber: "#F59E0B",
    textPrimary: "#F4F4F5",
    textSecondary: "#A1A1AA",
    textMuted: "#71717A",
    gridHorizontal: "rgba(255, 255, 255, 0.05)",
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
    const dotCls = s === "PASS" ? "status-dot-green" : s === "WATCH" ? "status-dot-amber" : "status-dot-red";
    return '<span class="badge ' + cls + '"><span class="status-dot ' + dotCls + '"></span>' + s + "</span>";
  }

  function destroyChart(key) {
    if (charts[key]) {
      charts[key].destroy();
      delete charts[key];
    }
  }

  /* Vertical downward gradient helper for bar charts */
  function makeVerticalGradient(ctx, topColor, bottomColor) {
    const height = ctx.canvas.clientHeight || 290;
    const grad = ctx.createLinearGradient(0, 0, 0, height);
    grad.addColorStop(0, topColor);
    grad.addColorStop(1, bottomColor);
    return grad;
  }

  /* Horizontal gradient helper for Tornado bar charts */
  function makeHorizontalGradient(ctx, leftColor, rightColor) {
    const width = ctx.canvas.clientWidth || 500;
    const grad = ctx.createLinearGradient(0, 0, width, 0);
    grad.addColorStop(0, leftColor);
    grad.addColorStop(1, rightColor);
    return grad;
  }

  /* Liquid Glass external tooltip for Chart.js (true CSS backdrop-filter) */
  function getOrCreateTooltipEl() {
    let el = document.getElementById("lg-chart-tooltip");
    if (!el) {
      el = document.createElement("div");
      el.id = "lg-chart-tooltip";
      el.className = "lg-tooltip";
      el.style.opacity = "0";
      document.body.appendChild(el);
    }
    return el;
  }

  function liquidGlassTooltip(context) {
    const { chart, tooltip } = context;
    const tooltipEl = getOrCreateTooltipEl();

    if (tooltip.opacity === 0) {
      tooltipEl.style.opacity = "0";
      return;
    }

    const titleLines = tooltip.title || [];
    const bodyLines = (tooltip.body || []).map((b) => b.lines);

    let html = "";
    if (titleLines.length) {
      html += '<div class="lg-tooltip-title">' + titleLines.join(" - ") + "</div>";
    }

    bodyLines.forEach((lines, i) => {
      const colors = tooltip.labelColors[i] || {};
      const swatch = colors.borderColor || colors.backgroundColor || PALETTE.silver;
      const raw = lines.join(" ");
      const colonIdx = raw.lastIndexOf(":");
      if (colonIdx !== -1) {
        const label = raw.slice(0, colonIdx).trim();
        const val = raw.slice(colonIdx + 1).trim();
        html +=
          '<div class="lg-tooltip-row">' +
          '<span class="lg-tooltip-label"><span class="lg-tooltip-swatch" style="background:' +
          swatch +
          '"></span>' +
          label +
          "</span>" +
          '<span class="lg-tooltip-val">' +
          val +
          "</span></div>";
      } else {
        html +=
          '<div class="lg-tooltip-row"><span class="lg-tooltip-label">' +
          raw +
          "</span></div>";
      }
    });

    tooltipEl.innerHTML = html;

    const rect = chart.canvas.getBoundingClientRect();
    const tipWidth = tooltipEl.offsetWidth || 180;
    const tipHeight = tooltipEl.offsetHeight || 64;

    let left = rect.left + tooltip.caretX + 14;
    if (left + tipWidth > window.innerWidth - 12) {
      left = rect.left + tooltip.caretX - tipWidth - 14;
    }
    let top = rect.top + tooltip.caretY - tipHeight / 2;
    if (top < 12) top = 12;
    if (top + tipHeight > window.innerHeight - 12) {
      top = window.innerHeight - tipHeight - 12;
    }

    tooltipEl.style.left = left + "px";
    tooltipEl.style.top = top + "px";
    tooltipEl.style.opacity = "1";
  }

  function baseChartOptions(yTitle, horizontal) {
    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: {
        duration: 420,
        easing: "easeOutQuart",
      },
      interaction: {
        mode: horizontal ? "nearest" : "index",
        intersect: false,
      },
      plugins: {
        legend: {
          labels: {
            color: PALETTE.textSecondary,
            font: { family: "Inter, sans-serif", size: 11.5, weight: "500" },
            usePointStyle: true,
            pointStyle: "circle",
            boxWidth: 7,
            boxHeight: 7,
            padding: 16,
          },
        },
        tooltip: {
          enabled: false,
          external: liquidGlassTooltip,
        },
      },
      scales: {
        x: {
          border: { display: false },
          ticks: {
            color: PALETTE.textMuted,
            font: { family: "Inter, sans-serif", size: 11 },
          },
          grid: {
            display: Boolean(horizontal),
            color: PALETTE.gridHorizontal,
          },
        },
        y: {
          border: { display: false },
          title: yTitle
            ? {
                display: true,
                text: yTitle,
                color: PALETTE.textMuted,
                font: { family: "Inter, sans-serif", size: 10.5, weight: "500" },
              }
            : undefined,
          ticks: {
            color: PALETTE.textMuted,
            font: { family: "Inter, sans-serif", size: 11 },
          },
          grid: {
            display: !horizontal,
            color: PALETTE.gridHorizontal,
          },
        },
      },
    };
  }

  const BAR_RADIUS = { topLeft: 4, topRight: 4, bottomLeft: 0, bottomRight: 0 };

  function populateHeroMeta() {
    const cal = snapshot.meta.calibration;
    const val = snapshot.validation.summary;
    const tests = snapshot.meta.test_suite;

    document.getElementById("meta-balance").textContent = fmtM(cal.drawn_balance, false);
    document.getElementById("meta-loans").textContent = cal.n_loans.toLocaleString() + " loans";
    const mrmDot = val.fail_count === 0 && val.watch_count === 0 ? "status-dot-green" : "status-dot-amber";
    document.getElementById("meta-mrm").innerHTML =
      '<span class="status-dot ' + mrmDot + '"></span>' +
      val.pass_count + "/" + val.total_models + " PASS";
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
        ? '<span class="badge badge-fail"><span class="status-dot status-dot-red"></span>Below ' + minFloor.toFixed(1) + "% floor</span>"
        : '<span class="badge badge-pass"><span class="status-dot status-dot-green"></span>Above ' + minFloor.toFixed(1) + "% floor</span>";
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
    const crimsonGrad = makeVerticalGradient(ctx, "rgba(220, 38, 38, 0.92)", "rgba(220, 38, 38, 0.30)");
    const silverGrad = makeVerticalGradient(ctx, "rgba(228, 228, 231, 0.72)", "rgba(161, 161, 170, 0.20)");

    charts.scenarioECL = new Chart(ctx, {
      type: "bar",
      data: {
        labels: rows.map((r) => SCENARIO_LABELS[r.scenario] || r.scenario),
        datasets: [
          {
            label: "US GAAP CECL ($M)",
            data: rows.map((r) => Number((r.cecl_ecl / 1e6).toFixed(2))),
            backgroundColor: crimsonGrad,
            borderColor: PALETTE.crimson,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
          {
            label: "IFRS 9 ($M)",
            data: rows.map((r) => Number((r.ifrs9_ecl / 1e6).toFixed(2))),
            backgroundColor: silverGrad,
            borderColor: PALETTE.silver,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
        ],
      },
      options: baseChartOptions("Expected Credit Loss ($M)", false),
    });
  }

  function renderSegmentECLChart() {
    destroyChart("segmentECL");
    document.getElementById("segment-scenario-label").textContent =
      SCENARIO_LABELS[activeScenario] || activeScenario;

    const rows = snapshot.segment_attribution.filter((r) => r.scenario === activeScenario);
    const ctx = document.getElementById("chart-segment-ecl").getContext("2d");
    const crimsonGrad = makeVerticalGradient(ctx, "rgba(220, 38, 38, 0.92)", "rgba(220, 38, 38, 0.30)");
    const silverGrad = makeVerticalGradient(ctx, "rgba(228, 228, 231, 0.72)", "rgba(161, 161, 170, 0.20)");

    charts.segmentECL = new Chart(ctx, {
      type: "bar",
      data: {
        labels: rows.map((r) => SEGMENT_LABELS[r.segment] || r.segment),
        datasets: [
          {
            label: "US GAAP CECL ($M)",
            data: rows.map((r) => Number((r.cecl_ecl / 1e6).toFixed(2))),
            backgroundColor: crimsonGrad,
            borderColor: PALETTE.crimson,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
          {
            label: "IFRS 9 ($M)",
            data: rows.map((r) => Number((r.ifrs9_ecl / 1e6).toFixed(2))),
            backgroundColor: silverGrad,
            borderColor: PALETTE.silver,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
        ],
      },
      options: baseChartOptions("Segment ECL ($M)", false),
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
            borderColor: "rgba(228, 228, 231, 0.55)",
            backgroundColor: "rgba(228, 228, 231, 0.12)",
            borderWidth: activeScenario === "base" ? 3 : 1.75,
            tension: 0.3,
            pointRadius: 0,
            pointHoverRadius: 4,
          },
          {
            label: "Adverse",
            data: adverse.map((r) => r.unemployment_rate),
            borderColor: PALETTE.silverBright,
            backgroundColor: "rgba(255, 255, 255, 0.16)",
            borderWidth: activeScenario === "adverse" ? 3 : 2,
            tension: 0.3,
            pointRadius: 0,
            pointHoverRadius: 4,
          },
          {
            label: "Severe",
            data: severe.map((r) => r.unemployment_rate),
            borderColor: PALETTE.crimson,
            backgroundColor: PALETTE.crimsonSoft,
            borderWidth: activeScenario === "severe" ? 3 : 2.25,
            tension: 0.3,
            pointRadius: 0,
            pointHoverRadius: 4,
          },
        ],
      },
      options: baseChartOptions("Unemployment Rate (%)", false),
    });
  }

  function renderStageMigrationChart() {
    destroyChart("stageMigration");
    const singleScen = activeScenario === "weighted" ? "adverse" : activeScenario;
    document.getElementById("stage-scenario-label").textContent =
      SCENARIO_LABELS[singleScen] || singleScen;

    const rows = snapshot.stage_migrations[singleScen] || [];
    const labels = rows.map((r) => "Q" + r.quarter_index);

    const opts = baseChartOptions("Portfolio Share (%)", false);
    opts.scales.y.stacked = true;
    opts.scales.y.max = 100;
    opts.scales.x.stacked = true;

    const ctx = document.getElementById("chart-stage-migration").getContext("2d");
    const stage1Grad = makeVerticalGradient(ctx, "rgba(228, 228, 231, 0.34)", "rgba(161, 161, 170, 0.14)");
    const stage2Grad = makeVerticalGradient(ctx, "rgba(161, 161, 170, 0.72)", "rgba(161, 161, 170, 0.38)");
    const stage3Grad = makeVerticalGradient(ctx, "rgba(220, 38, 38, 0.92)", "rgba(220, 38, 38, 0.55)");

    charts.stageMigration = new Chart(ctx, {
      type: "bar",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Stage 1 (Performing)",
            data: rows.map((r) => Number((r.stage_1_share * 100).toFixed(2))),
            backgroundColor: stage1Grad,
            borderColor: "rgba(228, 228, 231, 0.4)",
            borderWidth: 0,
            borderRadius: 2,
          },
          {
            label: "Stage 2 (SICR)",
            data: rows.map((r) => Number((r.stage_2_share * 100).toFixed(2))),
            backgroundColor: stage2Grad,
            borderColor: PALETTE.silver,
            borderWidth: 0,
            borderRadius: 2,
          },
          {
            label: "Stage 3 (Impaired)",
            data: rows.map((r) => Number((r.stage_3_share * 100).toFixed(2))),
            backgroundColor: stage3Grad,
            borderColor: PALETTE.crimson,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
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
            borderColor: PALETTE.crimson,
            backgroundColor: PALETTE.crimsonSoft,
            borderWidth: 2.5,
            tension: 0.25,
            pointRadius: 2.5,
            pointHoverRadius: 5,
          },
          {
            label: "IFRS 9 CET1 (%)",
            data: rows.map((r) => Number(r.cet1_ratio_ifrs9_pct.toFixed(2))),
            borderColor: PALETTE.silverBright,
            backgroundColor: PALETTE.silverSoft,
            borderWidth: 2.25,
            tension: 0.25,
            pointRadius: 2.5,
            pointHoverRadius: 5,
          },
          {
            label: "Basel III Min + CCB (7.0%)",
            data: rows.map(() => floor),
            borderColor: "rgba(255, 255, 255, 0.32)",
            borderDash: [5, 5],
            borderWidth: 1.25,
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: baseChartOptions("CET1 Ratio (%)", false),
    });
  }

  function renderPPNRProvChart() {
    destroyChart("ppnrProv");
    document.getElementById("ppnr-scenario-label").textContent =
      SCENARIO_LABELS[activeScenario] || activeScenario;

    const rows = snapshot.pnl_schedule.filter((r) => r.scenario === activeScenario);
    const labels = rows.map((r) => r.quarter || "Q" + r.quarter_index);

    const ctx = document.getElementById("chart-ppnr-prov").getContext("2d");
    const silverGrad = makeVerticalGradient(ctx, "rgba(228, 228, 231, 0.72)", "rgba(161, 161, 170, 0.20)");
    const crimsonGrad = makeVerticalGradient(ctx, "rgba(220, 38, 38, 0.92)", "rgba(220, 38, 38, 0.30)");

    charts.ppnrProv = new Chart(ctx, {
      type: "bar",
      data: {
        labels: labels,
        datasets: [
          {
            label: "PPNR ($M)",
            data: rows.map((r) => Number((r.ppnr / 1e6).toFixed(2))),
            backgroundColor: silverGrad,
            borderColor: PALETTE.silver,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
          {
            label: "CECL Provision ($M)",
            data: rows.map((r) => Number((r.provision_cecl / 1e6).toFixed(2))),
            backgroundColor: crimsonGrad,
            borderColor: PALETTE.crimson,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
        ],
      },
      options: baseChartOptions("Quarterly Amount ($M)", false),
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
    const ceclOpts = baseChartOptions(null, true);
    ceclOpts.indexAxis = "y";
    ceclOpts.scales.x.grid = {
      display: true,
      color: "rgba(255, 255, 255, 0.06)",
    };
    ceclOpts.scales.y.grid = {
      display: true,
      color: "rgba(255, 255, 255, 0.04)",
    };
    ceclOpts.scales.x.title = {
      display: true,
      text: "CECL ECL Delta ($M)",
      color: PALETTE.textMuted,
      font: { family: "Inter, sans-serif", size: 10.5, weight: "500" },
    };

    const ceclCtx = document.getElementById("chart-tornado-cecl").getContext("2d");
    const ceclSilverGrad = makeHorizontalGradient(ceclCtx, "#D4D4D8", "#F4F4F5");
    const ceclCrimsonGrad = makeHorizontalGradient(ceclCtx, "rgba(239, 68, 68, 0.92)", "#DC2626");

    charts.tornadoCecl = new Chart(ceclCtx, {
      type: "bar",
      data: {
        labels: ceclRows.map((r) => r.driver),
        datasets: [
          {
            label: "Downside / Low Shock ($M)",
            data: ceclRows.map((r) => Number(Number(r.low_delta).toFixed(2))),
            backgroundColor: ceclSilverGrad,
            borderColor: "#F4F4F5",
            borderWidth: 0,
            borderRadius: 4,
          },
          {
            label: "Upside / High Shock ($M)",
            data: ceclRows.map((r) => Number(Number(r.high_delta).toFixed(2))),
            backgroundColor: ceclCrimsonGrad,
            borderColor: "#DC2626",
            borderWidth: 0,
            borderRadius: 4,
          },
        ],
      },
      options: ceclOpts,
    });

    destroyChart("tornadoCet1");
    const cet1Rows = snapshot.validation.cet1_tornado;
    const cet1Opts = baseChartOptions(null, true);
    cet1Opts.indexAxis = "y";
    cet1Opts.scales.x.grid = {
      display: true,
      color: "rgba(255, 255, 255, 0.06)",
    };
    cet1Opts.scales.y.grid = {
      display: true,
      color: "rgba(255, 255, 255, 0.04)",
    };
    cet1Opts.scales.x.title = {
      display: true,
      text: "Severe Trough CET1 Delta (bps)",
      color: PALETTE.textMuted,
      font: { family: "Inter, sans-serif", size: 10.5, weight: "500" },
    };

    const cet1Ctx = document.getElementById("chart-tornado-cet1").getContext("2d");
    const cet1SilverGrad = makeHorizontalGradient(cet1Ctx, "#D4D4D8", "#F4F4F5");
    const cet1CrimsonGrad = makeHorizontalGradient(cet1Ctx, "rgba(239, 68, 68, 0.92)", "#DC2626");

    charts.tornadoCet1 = new Chart(cet1Ctx, {
      type: "bar",
      data: {
        labels: cet1Rows.map((r) => r.driver),
        datasets: [
          {
            label: "Low Shock (bps)",
            data: cet1Rows.map((r) => Number((Number(r.low_delta) * 100).toFixed(1))),
            backgroundColor: cet1SilverGrad,
            borderColor: "#F4F4F5",
            borderWidth: 0,
            borderRadius: 4,
          },
          {
            label: "High Shock (bps)",
            data: cet1Rows.map((r) => Number((Number(r.high_delta) * 100).toFixed(1))),
            backgroundColor: cet1CrimsonGrad,
            borderColor: "#DC2626",
            borderWidth: 0,
            borderRadius: 4,
          },
        ],
      },
      options: cet1Opts,
    });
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
      '<p style="margin-top:0;color:var(--text-secondary);font-size:12.5px;line-height:1.6;">' +
      ts.note +
      "</p>" +
      '<div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:14px;">' +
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
      const next = btn.getAttribute("data-scenario");
      if (next === activeScenario) return;
      activeScenario = next;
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
      banner.style.color = PALETTE.textPrimary;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
