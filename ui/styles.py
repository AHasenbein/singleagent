"""Centralized light and dark styling for the Streamlit workspace."""

import streamlit as st


def apply_styles(dark_mode: bool = False) -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #0d2236;
            --muted: #35506a;
            --blue: #0f5a97;
            --blue-deep: #0a3d66;
            --accent: #1b74c4;
            --accent-strong: #0f5a97;
            --accent-red: #d5324a;
            --line: rgba(66, 102, 134, 0.38);
            --glass: rgba(255, 255, 255, 0.78);
            --glass-strong: rgba(255, 255, 255, 0.95);
            --shadow: 0 16px 40px rgba(20, 52, 83, 0.16);
            /* 8-point spacing scale — use only these for new margins/padding/gaps. */
            --sp-1: 8px;
            --sp-2: 16px;
            --sp-3: 24px;
            --sp-4: 48px;
            --sp-5: 96px;
            /* Shared depth + shape tokens. */
            --radius-card: 18px;
            --radius-soft: 12px;
            --shadow-soft: 0 8px 30px rgba(30, 60, 120, 0.08);
            --shadow-card: 0 14px 40px rgba(30, 60, 120, 0.1);
            --border-hair: 1px solid rgba(66, 102, 134, 0.08);
            /* Width of the centered focal column (brief: ~860px). */
            --focal-width: 860px;
        }
        .stApp {
            color: var(--ink);
            /* Aurora base: drifting color blobs over a soft gradient. */
            --aurora-1: rgba(119,170,205,.5);
            --aurora-2: rgba(70,130,180,.34);
            --aurora-3: rgba(170,200,224,.44);
            --grid-line: rgba(86,124,153,.14);
            --base-top: #dce5ec;
            --base-mid: #f3f8fb;
            --base-bot: #d8e2e9;
            background:
                radial-gradient(42% 48% at 20% 24%, var(--aurora-1), transparent 60%),
                radial-gradient(46% 52% at 82% 30%, var(--aurora-2), transparent 62%),
                radial-gradient(50% 55% at 60% 82%, var(--aurora-3), transparent 64%),
                linear-gradient(160deg, var(--base-top), var(--base-mid) 48%, var(--base-bot));
            background-size: 180% 180%, 200% 200%, 190% 190%, 100% 100%;
            background-position: 0% 50%, 100% 0%, 50% 100%, center;
            background-attachment: fixed;
            animation: aurora-drift 32s ease-in-out infinite alternate;
            will-change: background-position;
            overflow-x: hidden;
        }
        /* Moving perspective grid layer for a 3D floor/space feel. */
        .stApp::before {
            content: "";
            position: fixed;
            inset: -30% -10% -10%;
            z-index: 0;
            pointer-events: none;
            background:
                repeating-linear-gradient(0deg, transparent 0 58px, var(--grid-line) 59px 60px),
                repeating-linear-gradient(90deg, transparent 0 58px, var(--grid-line) 59px 60px);
            background-size: 60px 60px;
            transform: perspective(540px) rotateX(58deg) translateY(0);
            transform-origin: 50% 100%;
            opacity: .5;
            mask-image: linear-gradient(to top, #000 8%, transparent 62%);
            -webkit-mask-image: linear-gradient(to top, #000 8%, transparent 62%);
            animation: grid-flow 18s linear infinite;
            will-change: transform, background-position;
        }
        @keyframes aurora-drift {
            0% { background-position: 0% 50%, 100% 0%, 50% 100%, center; }
            50% { background-position: 60% 40%, 40% 30%, 30% 70%, center; }
            100% { background-position: 100% 50%, 0% 60%, 70% 40%, center; }
        }
        @keyframes grid-flow {
            from { background-position: 0 0, 0 0; }
            to { background-position: 0 60px, 60px 0; }
        }
        [data-testid="stAppViewContainer"] { background: transparent; position: relative; z-index: 1; }
        [data-testid="stHeader"] {
            background: rgba(239, 246, 251, 0.56);
            backdrop-filter: blur(16px);
        }
        .block-container {
            max-width: 1440px;
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            animation: arrive 420ms ease-out both;
        }
        @keyframes arrive {
            from { opacity: 0; transform: translateY(7px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .stApp h1, .stApp h2, .stApp h3 { color: var(--ink); }
        /* Hide Streamlit's header anchor-link glyph that appears beside titles. */
        .stApp h1 a, .stApp h2 a, .stApp h3 a,
        [data-testid="stHeaderActionElements"] { display: none !important; }
        .stApp h1 {
            font-family: "Avenir Next", "Segoe UI", sans-serif;
            font-size: 2.55rem;
            font-weight: 650;
            line-height: 1.15;
            letter-spacing: 0;
            background: linear-gradient(100deg, #075985 0%, #007f9e 16%, #00a9c7 31%, #155ee8 48%, #087ea4 64%, #00a8b8 81%, #124d80 100%);
            background-size: 180% 100%;
            background-position: 0% 50%;
            background-clip: text;
            -webkit-background-clip: text;
            color: transparent;
            -webkit-text-fill-color: transparent;
            transform-origin: left center;
            transition: background-position 420ms ease, transform 220ms ease, text-shadow 220ms ease;
        }
        .stApp h1:hover {
            background-position: 100% 50%;
            transform: translateY(-1px);
            text-shadow: 0 0 8px rgba(0,183,220,.22), 0 5px 24px rgba(23,105,170,.25);
        }
        .stApp [data-testid="stCaptionContainer"] {
            color: #203853;
            font-size: 1.02rem;
            line-height: 1.5;
        }
        .workspace-kicker, .section-kicker {
            color: var(--blue-deep);
            font-size: 0.75rem;
            font-weight: 800;
            line-height: 1.4;
            letter-spacing: 0.08em;
        }
        .workspace-kicker { margin-bottom: 0.55rem; }
        .section-kicker { margin: 1.1rem 0 0.55rem; }

        .metric-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            width: 100%;
            animation: rise-in 320ms ease-out both;
        }
        .metric-tile {
            display: flex;
            min-width: 0;
            min-height: 5.9rem;
            flex-direction: column;
            justify-content: center;
            gap: 0.28rem;
            padding: 0.65rem 0.95rem;
            border: 1px solid var(--line);
            border-radius: 10px;
            /* Flattened: solid card fill over the animated background so tiles pop. */
            background: #ffffff;
            box-shadow: var(--shadow);
        }
        .metric-label {
            overflow-wrap: anywhere;
            color: var(--muted);
            font-size: 0.88rem;
            line-height: 1.25;
        }
        .metric-value {
            color: var(--ink);
            font-size: 1.8rem;
            font-weight: 650;
            line-height: 1.05;
            font-variant-numeric: tabular-nums;
        }
        .overview-grid .metric-tile { min-height: 5.6rem; }

        [data-testid="stCheckbox"]:has(input[aria-label="Mode"]) {
            position: relative;
            top: 0.9rem;
            z-index: 4;
            display: flex;
            width: 100%;
            justify-content: flex-start;
            align-items: center;
            margin-top: 0.2rem;
            margin-bottom: -1.2rem;
        }
        [data-testid="stCheckbox"]:has(input[aria-label="Mode"]) [data-testid="stWidgetLabel"] p {
            color: var(--muted) !important;
            font-size: 0.82rem;
        }
        [data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input[aria-label="Mode"]) > div:first-child {
            position: relative;
            width: 2.45rem !important;
            min-width: 2.45rem;
            height: 1.4rem;
            border: 1px solid rgba(105,145,177,.42) !important;
            border-radius: 999px !important;
            background: rgba(105,145,177,.25) !important;
            transition: background 180ms ease, border-color 180ms ease;
        }
        [data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input[aria-label="Mode"]) > div:first-child > div {
            display: none !important;
        }
        [data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input[aria-label="Mode"]) > div:first-child::after {
            content: "";
            position: absolute;
            top: 2px;
            left: 2px;
            width: 1rem;
            height: 1rem;
            border-radius: 50%;
            background: #fff;
            box-shadow: 0 1px 3px rgba(20,45,65,.25);
            transition: transform 180ms ease, background 180ms ease;
        }
        [data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input[aria-label="Mode"]:checked) > div:first-child {
            border-color: rgba(67,159,185,.72) !important;
            background: #4e97a7 !important;
        }
        [data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input[aria-label="Mode"]:checked) > div:first-child::after {
            background: #dbfbff;
            transform: translateX(1.05rem);
            box-shadow: 0 0 8px rgba(98,197,214,.36);
        }

        .stTextArea textarea,
        .stTextInput input {
            color: var(--ink);
            background: rgba(255,255,255,.82);
            border: 1px solid var(--line);
            border-radius: 9px;
            box-shadow: inset 0 1px 2px rgba(25,59,88,.04);
        }
        .stTextInput input {
            min-height: 3rem;
            padding: 0 0.9rem;
            font-size: 1rem;
        }
        .stTextArea textarea:focus,
        .stTextInput input:focus {
            border-color: var(--accent);
            box-shadow: 0 0 0 3px rgba(27,116,196,.16);
        }

        /* Centered focal column: input, progress/stage area and results read
           as one narrow, intentional stack while the hero stays full width.
           The st.container() carrying the .focal-anchor marker is centered. */
        /* Option A: one LEFT-aligned column. Hero, input card, tabs and button
           all share the same left edge and width, so nothing floats or offsets. */
        .st-key-focal-column {
            max-width: var(--focal-width);
            margin-inline: 0;
            margin-top: -1.5rem;
        }
        /* Tabs + Run button align flush to the card's left edge (no stray inset). */
        .st-key-focal-column [data-baseweb="tab-list"],
        .st-key-focal-column .stTabs,
        .st-key-focal-column .stButton {
            padding-left: 0;
            padding-right: 0;
        }
        .st-key-focal-column .stTabs { margin-top: var(--sp-2); }

        /* Input "card": the Research Question field reads as one flat rounded
           surface. .st-key-input-card is the stable class Streamlit adds for
           the keyed st.container(), so the native widget stays interactive. */
        /* Seamless: no outer card rectangle — the field sits directly on the page. */
        .st-key-input-card {
            padding: 0;
            border: none;
            border-radius: 0;
            background: transparent;
            box-shadow: none;
        }
        /* The dominant control: larger, generous padding, soft shadow, blue
           focus glow so the eye lands here after the title. */
        /* Seamless full-width field: no pill outline at rest, fills the column
           so its right edge aligns with the tabs and cards below. */
        .st-key-input-card,
        .st-key-input-card .stTextInput,
        .st-key-input-card .stTextInput > div {
            width: 100%;
        }
        /* Uniform Research Question field: full width, consistent fill,
           crisp hairline border all around, soft shadow, clean focus ring. */
        .st-key-input-card .stTextInput input {
            width: 100%;
            min-height: 3.5rem;
            padding: 0 var(--sp-2);
            font-size: 1.12rem;
            border-radius: var(--radius-soft);
            border: 1px solid var(--line);
            background: var(--glass-strong);
            box-shadow: var(--shadow-soft);
        }
        .st-key-input-card .stTextInput input::placeholder { color: var(--muted); opacity: .8; }
        .st-key-input-card .stTextInput input:hover { border-color: rgba(66,102,134,.28); }
        .st-key-input-card .stTextInput input:focus {
            border-color: var(--accent);
            box-shadow: 0 0 0 3px rgba(27,116,196,.16), var(--shadow-soft);
        }

        /* Styled empty states for the Evidence Ledger and Report tabs. */
        .empty-state {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: var(--sp-1);
            margin: var(--sp-2) auto;
            padding: var(--sp-4) var(--sp-3);
            max-width: 520px;
            text-align: center;
            border: var(--border-hair);
            border-radius: var(--radius-card);
            background: #ffffff;
            box-shadow: var(--shadow-soft);
            animation: rise-in 300ms ease-out both;
        }
        .empty-state-glyph { font-size: 1.9rem; line-height: 1; opacity: .85; }
        .empty-state-text { color: var(--muted); font-size: 0.98rem; line-height: 1.45; }

        @keyframes rise-in {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .stButton > button {
            min-height: 3rem;
            border-radius: 8px;
            border-color: rgba(105,145,177,.35);
            background: rgba(255,255,255,.66);
            color: var(--blue-deep);
            font-size: 1rem;
            font-weight: 600;
            transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
        }
        .stButton > button:hover {
            transform: translateY(-1px);
            border-color: rgba(23,105,170,.5);
            box-shadow: 0 7px 18px rgba(35,91,137,.12);
            color: var(--blue-deep);
        }
        .stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, var(--accent), var(--accent-strong));
            border-color: var(--accent-strong);
            color: #fff;
            box-shadow: 0 7px 20px rgba(15,90,151,.28);
        }
        .stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
            background: linear-gradient(135deg, #2d8bc8, #1769aa);
            border-color: #1769aa;
            color: #fff;
        }
        [data-baseweb="tab-list"] {
            gap: 1.1rem;
            padding: 0 0.55rem;
            border-bottom: 1px solid rgba(105,145,177,.28);
        }
        [data-baseweb="tab"] {
            height: 3.45rem;
            color: var(--muted);
            font-weight: 700;
            font-size: 1.02rem;
        }
        [data-baseweb="tab"]:hover { color: var(--accent-strong); }
        [data-baseweb="tab"][aria-selected="true"] { color: var(--accent-strong); }
        [data-baseweb="tab-highlight"] { height: 3px; background: var(--accent); }

        [data-testid="stProgress"] [role="progressbar"] {
            overflow: hidden;
            border-radius: 999px;
            background: rgba(99,137,167,.16);
        }
        [data-testid="stProgress"] [role="progressbar"] > div {
            background: linear-gradient(90deg, #4cb5c7, #318bd0 58%, #526dd1);
            transition: width 420ms ease;
        }
        .workflow-progress-steps {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.55rem;
            margin: 0.15rem 0 1.15rem;
        }
        .workflow-step {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            min-width: 0;
            padding: 0.65rem 0.7rem;
            border: 1px solid rgba(105,145,177,.2);
            border-radius: 8px;
            background: rgba(255,255,255,.48);
            color: #687e90;
            font-size: 0.82rem;
            line-height: 1.2;
            transition: background 180ms ease, border-color 180ms ease, color 180ms ease;
            animation: rise-in 300ms ease-out both;
        }
        .workflow-step-marker {
            display: grid;
            flex: 0 0 1.55rem;
            width: 1.55rem;
            height: 1.55rem;
            place-items: center;
            border: 1px solid rgba(105,145,177,.35);
            border-radius: 50%;
            background: rgba(255,255,255,.72);
            color: #58718a;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .workflow-step.is-active {
            border-color: rgba(44,137,198,.48);
            background: linear-gradient(120deg, rgba(224,246,250,.92), rgba(233,239,255,.88));
            color: #124d80;
            box-shadow: 0 4px 16px rgba(43,119,174,.1);
        }
        .workflow-step.is-active .workflow-step-marker {
            border-color: #318bd0;
            background: linear-gradient(145deg, #42b6c4, #367fd0);
            color: #fff;
            animation: progress-pulse 1.8s ease-in-out infinite;
        }
        .workflow-step.is-complete {
            border-color: rgba(49,154,133,.25);
            background: rgba(231,248,243,.72);
            color: #276c62;
        }
        .workflow-step.is-complete .workflow-step-marker { border-color: #3a9d8b; background: #3a9d8b; color: #fff; }
        .workflow-step.is-failed { border-color: rgba(195,86,93,.4); background: rgba(255,237,238,.84); color: #923d48; }
        .workflow-step.is-failed .workflow-step-marker { border-color: #bd5965; background: #bd5965; color: #fff; }
        @keyframes progress-pulse {
            0%, 100% { box-shadow: 0 0 0 0 rgba(49,139,208,.24); }
            50% { box-shadow: 0 0 0 5px rgba(49,139,208,0); }
        }
        [data-testid="stExpander"] {
            overflow: hidden;
            border: 1px solid rgba(105,145,177,.23);
            border-radius: 9px;
            background: rgba(255,255,255,.48);
        }
        [data-testid="stDataFrame"] {
            overflow: hidden;
            border: 1px solid rgba(105,145,177,.25);
            border-radius: 9px;
            box-shadow: 0 10px 28px rgba(37,76,110,.06);
        }
        [data-testid="stAlert"] {
            border-radius: 9px;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
        }

        @media (max-width: 700px) {
            .block-container { padding: 3.6rem 1rem 3rem; }
            .stApp h1 { font-size: 1.85rem; }
            .stApp [data-testid="stCaptionContainer"] { font-size: 0.94rem; }
            [data-baseweb="tab-list"] { gap: 0.25rem; padding: 0; }
            .workflow-progress-steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .metric-grid { gap: 0.45rem; }
            .metric-tile, .overview-grid .metric-tile { min-height: 4.7rem; padding: 0.55rem 0.58rem; }
            .overview-grid .metric-label { font-size: 0.7rem; line-height: 1.2; }
            .overview-grid .metric-value { font-size: 1.45rem; }
            .dashboard-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            iframe[data-testid="stIFrame"] { height: 225px !important; }
        }
        @media (prefers-reduced-motion: reduce) {
            .stApp, .block-container { animation: none; }
            .stApp::before { animation: none; }
            .stApp h1 { transition: none; background-position: 40% 50%; }
            .workflow-step, [data-testid="stProgress"] [role="progressbar"] > div { transition: none; }
            .workflow-step.is-active .workflow-step-marker { animation: none; }
            .workflow-step, .metric-grid, .empty-state { animation: none; }
            [data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input[aria-label="Mode"]) > div:first-child::after { transition: none; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if dark_mode:
        st.markdown(
            """
            <style>
            :root {
                --ink: #eaf0f7;
                --muted: #93a4bd;
                --blue: #38bdf8;
                --blue-deep: #7dd3fc;
                --accent: #22d3ee;
                --accent-strong: #3b82f6;
                --accent-red: #ff4d6a;
                --line: rgba(120,150,200,.16);
                --glass: rgba(18,26,46,.82);
                --glass-strong: rgba(20,30,52,.92);
                --shadow: 0 18px 48px rgba(0,0,0,.45);
            }
            .stApp {
                color: var(--ink);
                /* Deep navy base with a faint violet/blue center glow (per mock). */
                --aurora-1: rgba(56,120,220,.22);
                --aurora-2: rgba(120,70,224,.2);
                --aurora-3: rgba(34,211,238,.12);
                --grid-line: rgba(130,170,230,.06);
                --base-top: #0a0e1a;
                --base-mid: #0d1224;
                --base-bot: #070a14;
            }
            .stApp::before { opacity: .5; }
            [data-testid="stHeader"] { background: rgba(20,27,33,.82); color: var(--ink); }
            .stApp h1, .stApp h2, .stApp h3 { color: var(--ink); }
            .stApp h1 { background-image: linear-gradient(100deg, #a8c9d2 0%, #67bdcb 24%, #879cbf 50%, #6eb4b6 76%, #d0dde0 100%); }
            .stApp h1:hover { text-shadow: 0 0 10px rgba(75,204,239,.22), 0 5px 22px rgba(59,141,212,.2); }
            .stApp [data-testid="stCaptionContainer"] { color: #c3d2dd; }
            .workspace-kicker, .section-kicker { color: #8ad3df; }
            .metric-tile {
                border-color: rgba(120,150,200,.18);
                /* Dark translucent navy panel (per mock). */
                background: rgba(18,26,46,.78);
                box-shadow: 0 14px 40px rgba(0,0,0,.4);
            }
            /* Dark navy surface for empty states (input card stays seamless). */
            .empty-state {
                background: rgba(18,26,46,.82);
                border-color: rgba(120,150,200,.18);
                box-shadow: 0 16px 44px rgba(0,0,0,.42);
            }
            .st-key-input-card { background: transparent; border: none; box-shadow: none; }
            .empty-state-text { color: var(--muted); }
            .stTextArea textarea, .stTextInput input { color: #eaf0f7; background: rgba(255,255,255,.05); border-color: rgba(120,150,200,.18); }
            .stTextArea textarea:focus, .stTextInput input:focus { border-color: rgba(34,211,238,.6); box-shadow: 0 0 0 3px rgba(34,211,238,.18); }
            .st-key-input-card .stTextInput input { color: #eaf0f7 !important; background: rgba(255,255,255,.05); border-color: rgba(120,150,200,.18); box-shadow: 0 6px 20px rgba(0,0,0,.28); }
            .st-key-input-card .stTextInput input:hover { border-color: rgba(120,150,200,.3); }
            .st-key-input-card .stTextInput input::placeholder { color: var(--muted); }
            .stButton > button { color: #cfe0f5; background: rgba(24,34,56,.86); border-color: rgba(120,150,200,.24); }
            .stButton > button:hover { color: #eef5ff; border-color: rgba(59,130,246,.6); }
            .stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
                color: #fff;
                /* Pink/magenta primary. */
                background: linear-gradient(135deg, #ff5ea0, #e0348a);
                border-color: rgba(255,94,160,.7);
                box-shadow: 0 8px 24px rgba(224,52,138,.35);
            }
            .stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
                color: #fff;
                background: linear-gradient(135deg, #ff72af, #f0479a);
                border-color: #ff7eb3;
                box-shadow: 0 10px 30px rgba(224,52,138,.5);
            }
            [data-baseweb="tab-list"] { border-bottom-color: rgba(120,150,200,.22); }
            [data-baseweb="tab"] { color: var(--muted); }
            [data-baseweb="tab"]:hover { color: var(--blue-deep); }
            [data-baseweb="tab"][aria-selected="true"] { color: var(--blue-deep); }
            [data-baseweb="tab-highlight"] { background: var(--accent); }
            [data-testid="stProgress"] [role="progressbar"] > div {
                background: linear-gradient(90deg, #22d3ee, #3b82f6);
            }
            [data-testid="stExpander"] { border-color: rgba(161,192,210,.2); background: rgba(33,44,53,.74); }
            [data-testid="stDataFrame"] { border-color: rgba(161,192,210,.22); }
            [data-testid="stWidgetLabel"] p { color: var(--ink) !important; }
            [data-testid="stCheckbox"]:has(input[aria-label="Mode"]) [data-testid="stWidgetLabel"] p { color: var(--ink) !important; }
            [data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input[aria-label="Mode"]:checked) > div:first-child {
                border-color: rgba(102,207,219,.68) !important;
                background: #4f8995 !important;
                box-shadow: 0 0 12px rgba(75,190,207,.15);
            }
            </style>
            """,
            unsafe_allow_html=True,
        )