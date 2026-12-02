"""Centralized light and dark styling for the Streamlit workspace."""

import streamlit as st


def apply_styles(dark_mode: bool = False) -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #172d45;
            --muted: #58718a;
            --blue: #1769aa;
            --blue-deep: #124d80;
            --line: rgba(105, 145, 177, 0.25);
            --glass: rgba(255, 255, 255, 0.66);
            --glass-strong: rgba(255, 255, 255, 0.84);
            --shadow: 0 16px 38px rgba(37, 76, 110, 0.08);
        }
        .stApp {
            color: var(--ink);
            background:
                linear-gradient(112deg, transparent 12%, rgba(255,255,255,.82) 23%, rgba(179,197,211,.44) 30%, rgba(250,253,255,.88) 37%, rgba(133,166,190,.3) 44%, rgba(255,255,255,.72) 51%, transparent 63%),
                radial-gradient(ellipse at 22% 30%, rgba(255,255,255,.94), transparent 40%),
                radial-gradient(ellipse at 78% 68%, rgba(119,170,205,.28), transparent 42%),
                repeating-linear-gradient(0deg, transparent 0 54px, rgba(86,124,153,.045) 55px),
                repeating-linear-gradient(90deg, transparent 0 54px, rgba(86,124,153,.045) 55px),
                linear-gradient(145deg, #dce5ec, #f8fbfd 42%, #d8e2e9 73%, #edf3f7);
            background-size: 220% 220%, 150% 150%, 160% 160%, 100% 100%, 100% 100%, 100% 100%;
            background-position: 0% 50%, 0% 0%, 100% 100%, center, center, center;
            background-attachment: fixed;
            animation: silver-drift 34s ease-in-out infinite alternate;
            will-change: background-position;
        }
        @keyframes silver-drift {
            from { background-position: 0% 50%, 0% 0%, 100% 100%, center, center, center; }
            to { background-position: 100% 50%, 100% 30%, 0% 70%, center, center, center; }
        }
        [data-testid="stAppViewContainer"] { background: transparent; }
        [data-testid="stHeader"] {
            background: rgba(239, 246, 251, 0.56);
            backdrop-filter: blur(16px);
        }
        .block-container {
            max-width: 1440px;
            padding-top: 3rem;
            padding-bottom: 4rem;
            animation: arrive 420ms ease-out both;
        }
        @keyframes arrive {
            from { opacity: 0; transform: translateY(7px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .stApp h1, .stApp h2, .stApp h3 { color: var(--ink); }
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
            color: var(--muted);
            font-size: 1.02rem;
            line-height: 1.5;
        }
        .workspace-kicker, .section-kicker {
            color: var(--blue);
            font-size: 0.72rem;
            font-weight: 750;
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
        }
        .metric-tile {
            display: flex;
            min-width: 0;
            min-height: 5.9rem;
            flex-direction: column;
            justify-content: center;
            gap: 0.28rem;
            padding: 0.65rem 0.95rem;
            border: 1px solid rgba(255,255,255,.92);
            border-radius: 10px;
            background: linear-gradient(145deg, var(--glass-strong), rgba(230,241,249,.72));
            box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,.92);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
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
            top: -1.25rem;
            z-index: 4;
            display: flex;
            width: 100%;
            justify-content: flex-end;
            padding-bottom: 0.25rem;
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

        .stTextArea textarea {
            min-height: 7.5rem;
            color: var(--ink);
            background: rgba(255,255,255,.78);
            border: 1px solid rgba(105,145,177,.34);
            border-radius: 9px;
            box-shadow: inset 0 1px 2px rgba(25,59,88,.04);
        }
        .stTextArea textarea:focus {
            border-color: rgba(23,105,170,.72);
            box-shadow: 0 0 0 3px rgba(23,105,170,.12);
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
            background: linear-gradient(135deg, #247fbd, #155f9b);
            border-color: #1c6da8;
            color: #fff;
            box-shadow: 0 7px 18px rgba(27,96,149,.2);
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
            font-weight: 600;
        }
        [data-baseweb="tab"][aria-selected="true"] { color: var(--blue-deep); }
        [data-baseweb="tab-highlight"] { height: 3px; background: var(--blue); }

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
            .stApp h1 { transition: none; background-position: 40% 50%; }
            .workflow-step, [data-testid="stProgress"] [role="progressbar"] > div { transition: none; }
            .workflow-step.is-active .workflow-step-marker { animation: none; }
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
                --ink: #e3eaee;
                --muted: #9eacb6;
                --blue: #62c5d6;
                --blue-deep: #8bd1dd;
                --line: rgba(165,190,207,.16);
                --glass: rgba(33,40,46,.82);
                --glass-strong: rgba(39,47,54,.92);
                --shadow: 0 18px 48px rgba(0,0,0,.2);
            }
            .stApp {
                color: var(--ink);
                background:
                    linear-gradient(112deg, transparent 12%, rgba(196,224,240,.045) 23%, rgba(109,143,164,.085) 31%, rgba(220,239,249,.055) 39%, rgba(66,104,128,.1) 48%, transparent 64%),
                    radial-gradient(ellipse at 18% 16%, rgba(76,128,159,.12), transparent 38%),
                    radial-gradient(ellipse at 86% 74%, rgba(35,101,139,.13), transparent 42%),
                    repeating-linear-gradient(0deg, transparent 0 54px, rgba(160,197,217,.022) 55px),
                    repeating-linear-gradient(90deg, transparent 0 54px, rgba(160,197,217,.022) 55px),
                    linear-gradient(145deg, #171b20, #20262c 45%, #171d22 76%, #252d34);
            }
            [data-testid="stHeader"] { background: rgba(20,27,33,.82); color: var(--ink); }
            .stApp h1, .stApp h2, .stApp h3 { color: var(--ink); }
            .stApp h1 { background-image: linear-gradient(100deg, #a8c9d2 0%, #67bdcb 24%, #879cbf 50%, #6eb4b6 76%, #d0dde0 100%); }
            .stApp h1:hover { text-shadow: 0 0 10px rgba(75,204,239,.22), 0 5px 22px rgba(59,141,212,.2); }
            .stApp [data-testid="stCaptionContainer"] { color: var(--muted); }
            .workspace-kicker, .section-kicker { color: #77becb; }
            .metric-tile {
                border-color: rgba(188,219,236,.13);
                background: linear-gradient(145deg, rgba(43,50,56,.9), rgba(31,38,44,.92));
                box-shadow: 0 14px 36px rgba(0,0,0,.17), inset 0 1px 0 rgba(230,246,255,.06);
            }
            .stTextArea textarea { color: #e3eaee; background: rgba(30,37,43,.96); border-color: rgba(154,185,204,.24); }
            .stTextArea textarea:focus { border-color: rgba(91,205,235,.58); box-shadow: 0 0 0 3px rgba(62,177,219,.12); }
            .stButton > button { color: #d4e0e5; background: rgba(43,51,58,.86); border-color: rgba(157,189,209,.22); }
            .stButton > button:hover { color: #eff8fa; border-color: rgba(102,210,239,.48); }
            .stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
                color: #e9f4f6;
                background: linear-gradient(135deg, #426c79, #365866);
                border-color: rgba(106,192,207,.58);
                box-shadow: 0 0 16px rgba(76,184,203,.13);
            }
            .stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
                color: #f3fcfd;
                background: linear-gradient(135deg, #4a7b88, #3e6474);
                border-color: #73c5d2;
                box-shadow: 0 0 20px rgba(76,184,203,.22);
            }
            [data-baseweb="tab-list"] { border-bottom-color: rgba(161,192,210,.22); }
            [data-baseweb="tab"] { color: var(--muted); }
            [data-baseweb="tab"][aria-selected="true"] { color: #86d4df; }
            [data-baseweb="tab-highlight"] { background: #6bc6d4; }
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