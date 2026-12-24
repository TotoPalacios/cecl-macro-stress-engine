"""shared liquid glass visual system for the Streamlit dashboard.

mirrors the dark, minimalist, borderless aesthetic of the static GitHub Pages showcase
(docs/index.html, docs/styles.css, docs/app.js):
- deep obsidian canvas (#08080a) with a fixed top-right-to-bottom-left liquid silk
  SVG wave background embedded via base64 data URI so Streamlit never strips SVG filters.
- borderless translucent glass surfaces with backdrop-filter blur and saturation.
- editorial 2-column hero (title + 2x2 glass mini-metric grid) and pill-segmented tabs.
- high-contrast dual-tone crimson (#DC2626) and metallic silver (#F4F4F5 / #D4D4D8)
  chart palette with centered horizontal top legends.
"""

from __future__ import annotations

import base64

import plotly.graph_objects as go

LIQUID_GLASS_PALETTE: dict[str, str] = {
    "bg_canvas": "#08080A",
    "surface": "#101014",
    "panel_bg": "rgba(14, 14, 18, 0.64)",
    "border": "rgba(255, 255, 255, 0.06)",
    "muted_surface": "rgba(255, 255, 255, 0.14)",
    "text_primary": "#FAFAFA",
    "text_secondary": "#D4D4D8",
    "text_muted": "#B4B4BC",
    "red": "#DC2626",
    "bright_red": "#EF4444",
    "deep_red": "#7F1D1D",
    "silver": "#A1A1AA",
    "silver_mid": "#D4D4D8",
    "silver_bright": "#F4F4F5",
    "sky_blue": "#E4E4E7",
    "navy": "#18181B",
    "green": "#22C55E",
    "yellow": "#F59E0B",
}

# backwards-compatible alias for any callers importing CARP_PALETTE.
CARP_PALETTE = LIQUID_GLASS_PALETTE

_WAVE_SVG = """<svg viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="st-silk-blur" x="-25%" y="-25%" width="150%" height="150%">
      <feGaussianBlur stdDeviation="45" />
    </filter>
    <filter id="st-crest-blur" x="-25%" y="-25%" width="150%" height="150%">
      <feGaussianBlur stdDeviation="24" />
    </filter>
    <linearGradient id="st-wave-wine" x1="100%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#7F1D1D" stop-opacity="0.58" />
      <stop offset="48%" stop-color="#991B1B" stop-opacity="0.44" />
      <stop offset="100%" stop-color="#050507" stop-opacity="0.15" />
    </linearGradient>
    <linearGradient id="st-wave-obsidian" x1="100%" y1="10%" x2="5%" y2="90%">
      <stop offset="0%" stop-color="#050507" stop-opacity="0.92" />
      <stop offset="55%" stop-color="#050507" stop-opacity="0.72" />
      <stop offset="100%" stop-color="#08080A" stop-opacity="0.40" />
    </linearGradient>
    <linearGradient id="st-wave-crimson" x1="100%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#DC2626" stop-opacity="0.62" />
      <stop offset="38%" stop-color="#991B1B" stop-opacity="0.50" />
      <stop offset="76%" stop-color="#7F1D1D" stop-opacity="0.36" />
      <stop offset="100%" stop-color="#050507" stop-opacity="0" />
    </linearGradient>
    <radialGradient id="st-wave-focal-hero" cx="84%" cy="14%" r="52%">
      <stop offset="0%" stop-color="#DC2626" stop-opacity="0.64" />
      <stop offset="45%" stop-color="#991B1B" stop-opacity="0.42" />
      <stop offset="100%" stop-color="#050507" stop-opacity="0" />
    </radialGradient>
    <linearGradient id="st-wave-silver-crest" x1="100%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.26" />
      <stop offset="32%" stop-color="#E4E4E7" stop-opacity="0.22" />
      <stop offset="68%" stop-color="#FFFFFF" stop-opacity="0.08" />
      <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0" />
    </linearGradient>
  </defs>
  <rect width="1440" height="900" fill="#08080A" />
  <g filter="url(#st-silk-blur)">
    <path d="M1620,-120 C1280,-40 1100,260 680,340 C300,415 120,620 -180,860 L-180,1080 C220,980 460,740 840,660 C1220,580 1480,360 1660,180 Z" fill="url(#st-wave-wine)" />
    <path d="M1600,120 C1220,180 1020,420 620,490 C260,555 80,720 -180,920 L-180,1040 C200,920 460,680 820,610 C1180,540 1460,380 1620,260 Z" fill="url(#st-wave-obsidian)" />
    <path d="M1580,40 C1260,140 1000,40 680,210 C380,370 200,560 -140,650 L-140,820 C260,760 500,540 790,410 C1100,270 1320,320 1600,220 Z" fill="url(#st-wave-crimson)" />
    <path d="M840,-180 C1060,-100 1280,-20 1600,-120 L1620,380 C1340,420 1120,260 920,180 C760,115 740,20 840,-180 Z" fill="url(#st-wave-focal-hero)" />
  </g>
  <g filter="url(#st-crest-blur)">
    <path d="M1560,60 C1230,165 980,65 660,235 C370,390 170,555 -120,645 L-100,695 C200,610 400,445 685,295 C995,130 1235,220 1570,115 Z" fill="url(#st-wave-silver-crest)" />
    <path d="M1620,-40 C1360,80 1140,145 860,65 L870,125 C1155,205 1390,135 1640,15 Z" fill="url(#st-wave-silver-crest)" opacity="0.85" />
  </g>
</svg>"""

_WAVE_SVG_B64 = base64.b64encode(_WAVE_SVG.encode("utf-8")).decode("ascii")

# kept as empty string so app.py imports remain clean; background lives on stAppViewContainer.
AMBIENT_WAVE_HTML = ""

LIQUID_GLASS_CSS = (
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-canvas: #08080A;
        --text-primary: #FAFAFA;
        --text-secondary: #D4D4D8;
        --text-muted: #B4B4BC;
        --crimson: #DC2626;
        --crimson-pill: rgba(220, 38, 38, 0.88);
        --crimson-soft: rgba(220, 38, 38, 0.16);
        --emerald: #22C55E;
        --emerald-soft: rgba(34, 197, 94, 0.14);
        --amber: #F59E0B;
        --amber-soft: rgba(245, 158, 11, 0.14);
        --glass-elevated: linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.12) 0%,
            rgba(255, 255, 255, 0.05) 100%
        );
        --glass-elevated-hover: linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.16) 0%,
            rgba(255, 255, 255, 0.08) 100%
        );
        --glass-panel: linear-gradient(
            145deg,
            rgba(14, 14, 18, 0.64) 0%,
            rgba(10, 10, 14, 0.56) 100%
        );
        --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        --font-mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    /* Full-viewport Liquid Silk SVG Wave Background directly on Streamlit root */
    html, body {
        background-color: #08080A !important;
        color: var(--text-primary);
        font-family: var(--font-sans) !important;
        -webkit-font-smoothing: antialiased;
    }
    .stApp,
    [data-testid="stAppViewContainer"] {
        background-color: #08080A !important;
        background-image: url("data:image/svg+xml;base64,__WAVE_B64__") !important;
        background-size: cover !important;
        background-position: center center !important;
        background-attachment: fixed !important;
        background-repeat: no-repeat !important;
        color: var(--text-primary);
        font-family: var(--font-sans) !important;
    }
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    .main,
    .main .block-container {
        background: transparent !important;
    }
    .main .block-container {
        max-width: 1380px;
        padding-top: 1.75rem;
        padding-bottom: 3.5rem;
    }

    /* Top Streamlit Chrome */
    [data-testid="stHeader"] {
        background: rgba(8, 8, 10, 0.45) !important;
        backdrop-filter: blur(22px) saturate(130%) !important;
        -webkit-backdrop-filter: blur(22px) saturate(130%) !important;
        border: none !important;
    }

    h1, h2, h3, h4 {
        color: #FFFFFF !important;
        font-family: var(--font-sans) !important;
        letter-spacing: -0.02em;
    }
    p, label, .stCaption, [data-testid="stCaptionContainer"] {
        color: var(--text-secondary) !important;
        font-family: var(--font-sans) !important;
    }
    small, .carp-muted {
        color: var(--text-muted) !important;
    }

    /* Sidebar dark glass surface */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child {
        background: rgba(8, 8, 12, 0.72) !important;
        backdrop-filter: blur(24px) saturate(135%) !important;
        -webkit-backdrop-filter: blur(24px) saturate(135%) !important;
        border-right: none !important;
    }
    [data-testid="stSidebar"] hr, hr {
        border-color: rgba(255, 255, 255, 0.08) !important;
    }

    /* Editorial 2-Column Hero matching Web Showcase */
    .lg-hero {
        display: grid;
        grid-template-columns: 1.55fr 1fr;
        gap: 2rem;
        align-items: end;
        padding: 0.4rem 0 1.65rem 0;
        margin-bottom: 0.4rem;
    }
    @media (max-width: 1080px) {
        .lg-hero {
            grid-template-columns: 1fr;
            gap: 1.2rem;
        }
    }
    .lg-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--text-secondary);
        margin-bottom: 0.7rem;
    }
    .lg-eyebrow-sep {
        color: var(--crimson);
    }
    .carp-banner-title {
        color: #FFFFFF;
        font-size: clamp(2rem, 3.1vw, 2.75rem);
        font-weight: 700;
        line-height: 1.05;
        letter-spacing: -0.03em;
        margin: 0 0 0.85rem 0;
    }
    .carp-banner-sub {
        color: var(--text-secondary);
        font-size: 0.94rem;
        line-height: 1.6;
        max-width: 64ch;
        margin: 0 0 1rem 0;
    }
    .lg-hero-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
    }
    .lg-meta-pill {
        background: var(--glass-elevated);
        backdrop-filter: blur(22px) saturate(130%);
        -webkit-backdrop-filter: blur(22px) saturate(130%);
        border: none;
        border-radius: 16px;
        padding: 1rem 1.15rem;
        transition: background 0.25s ease, transform 0.25s ease;
    }
    .lg-meta-pill:hover {
        background: var(--glass-elevated-hover);
        transform: translateY(-2px);
    }
    .lg-meta-label {
        font-size: 0.64rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted);
    }
    .lg-meta-value {
        font-family: var(--font-mono);
        font-variant-numeric: tabular-nums;
        font-size: 1.08rem;
        font-weight: 600;
        color: #FFFFFF;
        margin-top: 0.35rem;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }

    /* Minimal Semantic Badges with Glowing Status Dots */
    .carp-badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        align-items: center;
    }
    .carp-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        border: none;
        backdrop-filter: blur(18px) saturate(130%);
        -webkit-backdrop-filter: blur(18px) saturate(130%);
    }
    .status-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        flex-shrink: 0;
    }
    .status-dot-green {
        background: var(--emerald);
        box-shadow: 0 0 10px rgba(34, 197, 94, 0.7);
    }
    .status-dot-amber {
        background: var(--amber);
        box-shadow: 0 0 10px rgba(245, 158, 11, 0.6);
    }
    .status-dot-red {
        background: var(--crimson);
        box-shadow: 0 0 10px rgba(220, 38, 38, 0.7);
    }
    .carp-badge-pass {
        background: var(--emerald-soft);
        color: #86EFAC;
    }
    .carp-badge-warn {
        background: var(--amber-soft);
        color: #FCD34D;
    }
    .carp-badge-breach {
        background: var(--crimson-soft);
        color: #FCA5A5;
    }
    .carp-badge-info {
        background: rgba(255, 255, 255, 0.08);
        color: var(--text-primary);
    }
    .carp-badge-neutral {
        background: rgba(255, 255, 255, 0.06);
        color: var(--text-secondary);
    }

    /* Borderless Elevated Liquid Glass KPI Cards */
    [data-testid="stMetric"] {
        background: var(--glass-elevated) !important;
        backdrop-filter: blur(22px) saturate(130%) !important;
        -webkit-backdrop-filter: blur(22px) saturate(130%) !important;
        border: none !important;
        border-radius: 16px !important;
        padding: 1.15rem 1.2rem 1.05rem !important;
        box-shadow: none !important;
        transition: background 0.25s ease, transform 0.25s ease;
    }
    [data-testid="stMetric"]:hover {
        background: var(--glass-elevated-hover) !important;
        transform: translateY(-2px);
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
        color: var(--text-muted) !important;
        font-size: 0.66rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-family: var(--font-mono) !important;
        font-variant-numeric: tabular-nums;
        font-weight: 700 !important;
        letter-spacing: -0.025em;
    }
    [data-testid="stMetricDelta"] {
        font-family: var(--font-mono) !important;
        font-variant-numeric: tabular-nums;
        font-size: 0.78rem !important;
    }

    /* Borderless Dark Liquid Glass Chart Panels, Expanders & DataFrames */
    [data-testid="stPlotlyChart"],
    [data-testid="stExpander"],
    [data-testid="stDataFrame"] {
        background: var(--glass-panel) !important;
        backdrop-filter: blur(22px) saturate(130%) !important;
        -webkit-backdrop-filter: blur(22px) saturate(130%) !important;
        border: none !important;
        border-radius: 16px !important;
        overflow: hidden;
    }
    [data-testid="stPlotlyChart"] {
        padding: 0.75rem 0.9rem;
    }
    [data-testid="stExpander"] summary {
        color: var(--text-primary) !important;
        font-weight: 600;
    }
    [data-testid="stDataFrame"] {
        padding: 0.35rem;
        font-variant-numeric: tabular-nums;
    }

    /* Segmented Pill Tabs (High-Specificity Overrides for Modern Streamlit) */
    div[data-testid="stTabs"] [data-baseweb="tab-list"],
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.3rem !important;
        padding: 4px !important;
        border-radius: 999px !important;
        background: rgba(255, 255, 255, 0.07) !important;
        backdrop-filter: blur(22px) saturate(130%) !important;
        -webkit-backdrop-filter: blur(22px) saturate(130%) !important;
        border: none !important;
        border-bottom: none !important;
        width: fit-content !important;
        max-width: 100%;
        flex-wrap: wrap;
        margin-top: 0.9rem;
        margin-bottom: 1.25rem;
    }
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] [data-baseweb="tab-border"],
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
        height: 0 !important;
        background: transparent !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"],
    .stTabs button[data-baseweb="tab"] {
        background: transparent !important;
        color: var(--text-secondary) !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.5rem 1.1rem !important;
        height: auto !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        transition: background 0.25s ease, color 0.25s ease;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover,
    .stTabs button[data-baseweb="tab"]:hover {
        background: rgba(255, 255, 255, 0.08) !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
    .stTabs button[data-baseweb="tab"][aria-selected="true"] {
        background: var(--crimson-pill) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 18px rgba(220, 38, 38, 0.30) !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p,
    .stTabs button[data-baseweb="tab"][aria-selected="true"] p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* Selectboxes, Number Inputs & Chrome Polish */
    [data-testid="stAppDeployButton"] {
        display: none !important;
    }
    [data-baseweb="select"] > div,
    [data-testid="stNumberInput"] input {
        background: rgba(14, 14, 18, 0.72) !important;
        border: none !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
    }

    /* Primary CTAs & Download Buttons */
    .stButton > button, .stDownloadButton > button {
        background: rgba(255, 255, 255, 0.09) !important;
        backdrop-filter: blur(18px) saturate(130%);
        -webkit-backdrop-filter: blur(18px) saturate(130%);
        color: var(--text-primary) !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
        padding: 0.5rem 1.1rem !important;
        transition: background 0.25s ease, transform 0.25s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: var(--crimson-pill) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }
    .stButton > button:focus, .stDownloadButton > button:focus {
        box-shadow: 0 0 0 2px rgba(220, 38, 38, 0.45) !important;
    }
</style>
""".replace("__WAVE_B64__", _WAVE_SVG_B64)
)


def apply_liquid_glass_layout(
    fig: go.Figure,
    *,
    height: int = 360,
    title: str | None = None,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    legend_title: str | None = None,
    horizontal_bars: bool = False,
) -> go.Figure:
    """apply liquid glass Plotly layout matching the static web showcase."""
    p = LIQUID_GLASS_PALETTE
    layout_kwargs: dict[str, object] = {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, sans-serif", "color": p["text_primary"]},
        "margin": {"l": 52, "r": 24, "t": 68 if title else 52, "b": 56},
        "xaxis": {
            "showgrid": horizontal_bars,
            "gridcolor": p["border"],
            "showline": False,
            "zeroline": horizontal_bars,
            "zerolinecolor": p["muted_surface"],
            "tickfont": {"family": "Inter, sans-serif", "color": p["text_muted"], "size": 11},
            "title_font": {"family": "Inter, sans-serif", "color": p["text_muted"], "size": 11},
            "automargin": True,
        },
        "yaxis": {
            "showgrid": not horizontal_bars,
            "gridcolor": p["border"],
            "showline": False,
            "zeroline": False,
            "zerolinecolor": p["muted_surface"],
            "tickfont": {"family": "Inter, sans-serif", "color": p["text_muted"], "size": 11},
            "title_font": {"family": "Inter, sans-serif", "color": p["text_muted"], "size": 11},
            "automargin": True,
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "center",
            "x": 0.5,
            "font": {"family": "Inter, sans-serif", "color": p["text_secondary"], "size": 11.5},
            "title_font": {"family": "Inter, sans-serif", "color": p["text_primary"], "size": 11.5},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
        },
        "hoverlabel": {
            "bgcolor": "rgba(10, 10, 14, 0.90)",
            "bordercolor": "rgba(255, 255, 255, 0.08)",
            "font": {"family": "Inter, sans-serif", "color": p["text_primary"], "size": 12},
        },
    }
    if title is not None:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"family": "Inter, sans-serif", "color": p["text_primary"], "size": 15},
            "y": 0.98,
        }
    if xaxis_title is not None:
        layout_kwargs["xaxis"]["title"] = xaxis_title  # type: ignore[index]
    if yaxis_title is not None:
        layout_kwargs["yaxis"]["title"] = yaxis_title  # type: ignore[index]
    if legend_title is not None:
        layout_kwargs["legend"]["title"] = {"text": ""}  # type: ignore[index]

    fig.update_layout(**layout_kwargs)
    try:
        fig.update_layout(barcornerradius=4)
    except ValueError:
        pass
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig
