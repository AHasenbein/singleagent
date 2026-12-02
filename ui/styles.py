"""Design tokens and CSS for the research desk.

Flat surfaces, one interactive blue, green/red reserved for verification
status, Inter for the interface and Source Serif 4 for reading reports.
The app is dark-only: these tokens match Streamlit's native dark theme in
.streamlit/config.toml.
"""

import streamlit as st

_DARK = """
    --bg: #111416; --surface: #181C1F; --subtle: #202529; --selected: #263340;
    --ink: #E7ECEF; --muted: #A5AFB6; --line: #343C42; --control-line: #68757F;
    --accent: #8AB4F8; --accent-hover: #A7C7FB; --on-accent: #101820;
    --pass: #89C8A8; --fail: #F3A39C; --warn: #E7C27D;
    --mark: #4A3F14;
    --brand: #2DD4BF; --brand-2: #A78BFA; --brand-3: #F472B6; --on-brand: #0B1416;
    --brand-wash: rgba(167, 139, 250, 0.08);
"""

_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;650&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
:root, .stApp, [data-baseweb="popover"], [data-testid="stPopoverBody"] { __TOKENS__ }
:root {
    --font-ui: Inter, system-ui, "Segoe UI", sans-serif;
    --font-read: "Source Serif 4", Georgia, serif;
    --font-mono: ui-monospace, "SFMono-Regular", Consolas, monospace;
}

/* ---------- Shell ---------- */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stBottom"] > div {
    background: var(--bg) !important; color: var(--ink);
}
.stApp { font-family: var(--font-ui); font-size: 14px; }
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp td, .stApp th { font-family: var(--font-ui); }
[data-testid="stHeader"] { height: 44px; border-bottom: none; }
.block-container { max-width: 100%; padding: 48px 48px 64px; }
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stWidgetLabel"] p, .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--ink); }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: var(--muted); font-size: 12px; line-height: 16px; }
.stApp h1 a, .stApp h2 a, .stApp h3 a, [data-testid="stHeaderActionElements"] { display: none !important; }
.stApp a { color: var(--accent); text-underline-offset: 2px; }
.stApp button [data-testid="stMarkdownContainer"], .stApp button [data-testid="stMarkdownContainer"] p { color: inherit; }
.st-key-question-examples button { color: var(--brand) !important; }
.st-key-question-examples button:hover { color: var(--brand-2) !important; background: var(--brand-wash) !important; }
.stApp hr { border-color: var(--line); }
:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }

/* ---------- Masthead ---------- */
.st-key-masthead { position: relative; padding-bottom: 8px; margin-bottom: 24px; min-height: 48px; }
.st-key-masthead::after { content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 2px; background: var(--brand); }
.masthead-name::before {
    content: ""; display: inline-block; width: 12px; height: 12px; margin-right: 8px; vertical-align: -1px;
    border-radius: 50%; background: var(--brand);
}
.masthead-name { font: 650 15px/20px var(--font-ui); color: var(--ink); letter-spacing: 0; }
.masthead-name span { color: var(--muted); font-weight: 400; margin-left: 8px; }
.stApp h1.page-heading { font: 650 34px/40px var(--font-ui) !important; margin: 0 0 8px; padding: 0; letter-spacing: -0.015em;
    color: var(--brand); -webkit-text-fill-color: var(--brand); }
.page-lede { color: var(--muted); font-size: 15px; line-height: 22px; max-width: 56ch; margin: 0 0 20px; }
.st-key-hero-globe iframe, .st-key-sidebar-globe iframe { display: block; }
.st-key-sidebar-globe { margin: -8px 0 4px; }

/* ---------- Buttons ---------- */
.stButton button, .stDownloadButton button, [data-testid="stPopoverButton"] {
    min-height: 36px; padding: 6px 12px; border-radius: 4px; font: 600 14px/20px var(--font-ui);
    background: var(--surface); color: var(--ink); border: 1px solid var(--control-line);
    box-shadow: none; transform: none; transition: background 120ms, border-color 120ms;
}
.stButton button:hover, .stDownloadButton button:hover, [data-testid="stPopoverButton"]:hover {
    border-color: var(--accent); color: var(--accent); background: var(--surface);
}
.stButton button p, .stDownloadButton button p, [data-testid="stPopoverButton"] p { font-size: 14px; color: inherit; }
.stButton button[kind="tertiary"] {
    min-height: 32px; border: none; background: transparent; color: var(--accent); padding: 4px 8px;
}
.stButton button[kind="tertiary"]:hover { background: var(--selected); color: var(--accent-hover); }
.st-key-research-action button:enabled, .st-key-research-action button[kind="primary"]:enabled {
    background: var(--brand); color: var(--on-brand); border: 1px solid transparent;
}
.st-key-research-action button:enabled:hover { filter: brightness(1.08); color: var(--on-brand); border-color: transparent; }
.st-key-research-action button:disabled { background: var(--subtle); color: var(--muted); border-color: var(--line); }

/* ---------- Inputs ---------- */
.stTextArea [data-baseweb="textarea"], .stTextArea [data-baseweb="base-input"],
.stTextInput [data-baseweb="input"], .stTextInput [data-baseweb="base-input"],
[data-baseweb="select"] > div {
    background: var(--surface) !important; border-color: var(--control-line) !important; border-radius: 4px !important;
}
.stTextArea textarea, .stTextInput input {
    background: var(--surface) !important; color: var(--ink) !important; -webkit-text-fill-color: var(--ink);
    font: 400 14px/20px var(--font-ui); padding: 8px 12px; caret-color: var(--ink);
}
.stTextArea textarea::placeholder, .stTextInput input::placeholder { color: var(--muted); -webkit-text-fill-color: var(--muted); }
[data-baseweb="select"] * { color: var(--ink); }
[data-baseweb="tag"] { background: var(--selected) !important; }
[data-baseweb="popover"] ul, [data-baseweb="menu"] { background: var(--surface) !important; }
[data-baseweb="popover"] li { color: var(--ink); }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: var(--selected) !important; }
.st-key-composer { max-width: 760px; }
.st-key-question-examples { gap: 4px 4px; align-items: center; justify-content: flex-start; }
.st-key-question-examples > div { flex: 0 0 auto !important; width: auto !important; }
.st-key-question-examples .examples-label { color: var(--muted); font-size: 12px; margin-right: 4px; }
.st-key-research-action { gap: 12px; align-items: center; margin-top: 8px; }

/* ---------- Sidebar: saved reports as a document list ---------- */
[data-testid="stSidebar"] { background: var(--subtle) !important; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] > div { background: transparent; }
.sidebar-heading { font: 650 15px/20px var(--font-ui); color: var(--ink); margin: 4px 0 8px; }
.st-key-history-list { gap: 0 !important; }
.st-key-history-list .stButton button {
    width: 100%; min-height: 44px; padding: 8px 10px; justify-content: flex-start; text-align: left;
    background: transparent; border: none; border-bottom: 1px solid var(--line); border-radius: 0;
    font-weight: 500; color: var(--ink);
}
.st-key-history-list .stButton button > div { justify-content: flex-start; width: 100%; }
.st-key-history-list .stButton button p {
    font-size: 13px; line-height: 18px; text-align: left; margin: 0;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
}
.st-key-history-list .stButton button p:last-child { color: var(--muted); font-size: 12px; font-weight: 400; -webkit-line-clamp: 1; font-variant-numeric: tabular-nums; }
.st-key-history-list .stButton button:hover { background: var(--selected); color: var(--ink); }
.st-key-history-list .stButton button[kind="primary"] {
    background: var(--brand-wash); border-inline-start: 3px solid var(--brand-2); color: var(--ink);
}

/* ---------- Report header ---------- */
.stApp .st-key-report-heading h1 { font: 600 32px/38px var(--font-read) !important; color: var(--ink); margin: 8px 0 8px; padding: 0; }
.report-meta { display: flex; flex-wrap: wrap; gap: 4px 16px; color: var(--muted); font-size: 12px; line-height: 16px;
    font-variant-numeric: lining-nums tabular-nums; margin-bottom: 8px; }
.report-status { font-size: 14px; line-height: 20px; color: var(--ink); margin-bottom: 16px; }
.report-status b { font-weight: 650; }
.report-status .is-pass { color: var(--pass); }
.report-status .is-fail { color: var(--fail); }
.report-status .is-muted { color: var(--muted); }
.report-status .scope { color: var(--muted); margin-left: 12px; font-size: 12px; }

/* ---------- Report body ---------- */
.st-key-report-body [data-testid="stMarkdownContainer"] p,
.st-key-report-body [data-testid="stMarkdownContainer"] li { font: 400 17px/28px var(--font-read); color: var(--ink); }
.st-key-report-body [data-testid="stMarkdownContainer"] :is(h1, h2, h3) { font: 600 22px/28px var(--font-read); margin: 24px 0 8px; }
.st-key-report-body [data-testid="stMarkdownContainer"] a { font-family: var(--font-mono); font-size: 13px; }

/* ---------- Tabs ---------- */
[data-baseweb="tab-list"] { gap: 16px; border-bottom: 1px solid var(--line); background: transparent; }
[data-baseweb="tab"] { min-height: 36px; height: 36px; padding: 0; background: transparent; color: var(--muted); }
[data-baseweb="tab"] p { font: 600 14px/20px var(--font-ui); }
[data-baseweb="tab"]:hover, [data-baseweb="tab"][aria-selected="true"] { color: var(--ink); }
[data-baseweb="tab-highlight"] { height: 2px; background: var(--brand); }
[data-baseweb="tab-border"] { display: none; }

/* ---------- Tables (evidence, sources, coverage, usage) ---------- */
.data-scroll { overflow-x: auto; margin: 8px 0 16px; border: 1px solid var(--line); border-radius: 4px; }
.data-table { width: 100%; border-collapse: collapse; background: var(--surface); font-size: 14px; line-height: 20px; }
.data-table :is(th, td) { padding: 8px 12px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; color: var(--ink); }
.data-table th { background: var(--brand-wash); font-size: 12px; line-height: 16px; font-weight: 500; color: var(--muted); white-space: nowrap; }
.data-table tr:last-child td { border-bottom: none; }
.data-table td.num, .data-table th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.data-table td.nowrap { white-space: nowrap; }
.data-table td.id { font: 500 12px/20px var(--font-mono); white-space: nowrap; color: var(--muted); }
.data-table td.claim { min-width: 320px; }
.data-table .muted { color: var(--muted); }
.data-table .tier-primary { color: var(--brand); font-weight: 650; }
.data-table .tier-reputable { color: var(--brand-2); font-weight: 650; }
.data-table .tier-secondary, .data-table .tier-unknown { color: var(--muted); }
.table-note { color: var(--muted); font-size: 12px; line-height: 16px; margin: 4px 0; }

/* ---------- Citation inspector ---------- */
.inspector { border-left: 3px solid var(--brand-2); padding: 8px 16px; margin: 8px 0 24px; background: var(--surface); }
.inspector .claim { font: 600 15px/22px var(--font-ui); color: var(--ink); margin-bottom: 8px; }
.inspector blockquote { margin: 0 0 8px; padding: 0; border: none; font: 400 16px/26px var(--font-read); color: var(--ink); }
.inspector mark { background: var(--mark); color: var(--ink); padding: 0 2px; }
.inspector .meta { color: var(--muted); font-size: 12px; line-height: 18px; }
.inspector .outcome-pass { color: var(--pass); font-weight: 600; }
.inspector .outcome-fail { color: var(--fail); font-weight: 600; }

/* ---------- Pipeline stages + progress ---------- */
.st-key-pipeline { margin: 4px 0 20px; }
.st-key-job-panel { margin: 4px 0 24px; padding: 14px 16px; border: 1px solid var(--brand-2); border-radius: 8px; background: var(--brand-wash); }
.job-heading { font: 600 14px/20px var(--font-ui); color: var(--ink); margin: 0 0 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.st-key-job-actions { gap: 8px; margin-top: 10px; }
[data-testid="stProgress"] p { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
[data-testid="stProgress"] [role="progressbar"] { background: var(--subtle); border-radius: 999px; height: 6px; overflow: hidden; }
[data-testid="stProgress"] [role="progressbar"] > div { background: transparent !important; }
[data-testid="stProgress"] [role="progressbar"] > div > div { background: var(--subtle) !important; border-radius: 999px; }
[data-testid="stProgress"] [role="progressbar"] > div > div > div { background: var(--brand) !important; border-radius: 999px; }
.stApp ol.workflow-progress-steps {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px;
    margin: 10px 0 0 !important; padding: 0 !important; list-style: none;
}
.stApp ol.workflow-progress-steps > li.workflow-step {
    margin: 0 !important; padding: 10px 12px; display: flex; flex-direction: column; gap: 6px;
    border: 1px solid var(--line); border-radius: 6px; background: var(--surface); color: var(--muted); min-width: 0;
}
.workflow-step-head { display: flex; align-items: center; gap: 8px; min-width: 0; }
.workflow-step-marker {
    flex: 0 0 20px; width: 20px; height: 20px; border-radius: 50%; display: grid; place-items: center;
    border: 1px solid var(--control-line); font: 650 11px/1 var(--font-ui); color: var(--muted); background: var(--bg);
}
.workflow-step-label { font: 600 13px/18px var(--font-ui); color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.workflow-step-detail { font-size: 12px; line-height: 16px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.stApp ol.workflow-progress-steps > li.workflow-step.is-complete { border-color: var(--brand); }
.stApp ol.workflow-progress-steps > li.workflow-step.is-complete .workflow-step-marker { background: var(--brand); border-color: var(--brand); color: var(--on-brand); }
.stApp ol.workflow-progress-steps > li.workflow-step.is-active { border-color: var(--brand-2); background: var(--brand-wash); }
.stApp ol.workflow-progress-steps > li.workflow-step.is-active .workflow-step-marker { background: var(--brand-2); border-color: var(--brand-2); color: var(--on-brand); }
.stApp ol.workflow-progress-steps > li.workflow-step.is-pending { opacity: .6; }
.stApp ol.workflow-progress-steps > li.workflow-step.is-failed { border-color: var(--fail); }
.stApp ol.workflow-progress-steps > li.workflow-step.is-failed .workflow-step-marker { background: var(--fail); border-color: var(--fail); color: var(--on-brand); }
.stApp ol.workflow-progress-steps > li.workflow-step.is-failed .workflow-step-detail { color: var(--fail); }
@media (max-width: 900px) { .stApp ol.workflow-progress-steps { grid-template-columns: repeat(2, minmax(0, 1fr)); } }

/* ---------- Native containers ---------- */
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 4px; background: var(--surface); }
[data-testid="stExpander"] summary p { font-weight: 600; color: var(--ink); }
[data-testid="stPopoverBody"] { background: var(--surface) !important; color: var(--ink); border: 1px solid var(--line); border-radius: 6px; }
[data-testid="stAlert"] > div { border-radius: 4px; }
[data-testid="stChatMessage"] { background: transparent; border-bottom: 1px solid var(--line); border-radius: 0; padding: 12px 0; }
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea { background: var(--surface) !important; color: var(--ink) !important; border-color: var(--control-line) !important; }
.stApp [data-testid="stMetric"] { background: transparent; border: none; padding: 0; }
.section-label { font: 600 14px/20px var(--font-ui); color: var(--ink); margin: 20px 0 6px; padding-left: 10px; border-left: 3px solid var(--brand); }
.plain-list { margin: 4px 0 16px; padding-left: 18px; }
.plain-list li { margin: 2px 0; }
.diff-added { color: var(--pass); }
.diff-removed { color: var(--fail); }

@media (max-width: 760px) {
    .block-container { padding: 16px 16px 48px; }
    .st-key-report-heading h1 { font-size: 26px; line-height: 32px; }
}
"""


def apply_styles() -> None:
    """The app is dark-only; tokens match .streamlit/config.toml's native dark theme."""
    css = _CSS.replace("__TOKENS__", _DARK)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
