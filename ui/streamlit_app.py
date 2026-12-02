"""Streamlit front end for the Team 1 research agent.

This is the only module that imports Streamlit. It loads settings, builds the
services once per server process, and renders one section per workflow.
"""

from collections import Counter
from pathlib import Path
from typing import List

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from research_agent.config import MissingSettingsError, Settings
from research_agent.pipeline import (
    Services,
    build_evidence_graph,
    build_report_graph,
    build_response_graph,
    build_services,
    initial_evidence_state,
    initial_report_state,
    initial_research_state,
)
from research_agent.report import build_evidence_packet
from research_agent.types import EvidenceRecord
from ui.styles import apply_styles

DEFAULT_QUESTION = "How is NVIDIA positioning itself against AMD in the AI chip market?"
_GLOBE_SLOT = None
WORKFLOW_STEPS = {
    "response": [
        ("plan", "Plan"),
        ("research", "Research Sources"),
        ("respond", "Write Response"),
    ],
    "evidence": [
        ("plan", "Plan"),
        ("research", "Research Sources"),
        ("evidence", "Verify Evidence"),
    ],
    "report": [
        ("plan", "Plan"),
        ("research", "Research Sources"),
        ("evidence", "Verify Evidence"),
        ("report", "Write Report"),
    ],
}


@st.cache_resource
def _services() -> Services:
    load_dotenv()
    return build_services(Settings.from_env())


@st.cache_resource
def _graphs() -> dict:
    services = _services()
    return {
        "response": build_response_graph(services),
        "evidence": build_evidence_graph(services),
        "report": build_report_graph(services),
    }


def _run_with_progress(workflow: str, initial_state: dict) -> dict:
    steps = WORKFLOW_STEPS[workflow]
    step_labels = dict(steps)
    completed = set()
    progress = st.progress(0, text="Preparing workflow...")
    step_display = st.empty()

    def render_progress(active_stage: str = "", failed_stage: str = "") -> None:
        finished = len(completed)
        percent = int(finished * 100 / len(steps))
        if failed_stage:
            message = f"Stopped during {step_labels[failed_stage]} · {percent}% complete"
        elif active_stage:
            message = f"{finished} of {len(steps)} stages complete · {step_labels[active_stage]} in progress"
        elif finished == len(steps):
            message = "All stages complete"
        else:
            message = "Preparing workflow..."
        progress.progress(percent, text=message)

        rendered_steps = []
        for index, (stage, label) in enumerate(steps, start=1):
            if stage in completed:
                state = "is-complete"
                marker = "&#10003;"
            elif stage == failed_stage:
                state = "is-failed"
                marker = "!"
            elif stage == active_stage:
                state = "is-active"
                marker = str(index)
            else:
                state = "is-pending"
                marker = str(index)
            current = ' aria-current="step"' if stage == active_stage else ""
            rendered_steps.append(
                f'<div class="workflow-step {state}"{current}>'
                f'<span class="workflow-step-marker">{marker}</span>'
                f'<span>{label}</span></div>'
            )
        step_display.markdown(
            '<div class="workflow-progress-steps" aria-label="Workflow stages">'
            + "".join(rendered_steps)
            + "</div>",
            unsafe_allow_html=True,
        )

    render_progress(active_stage=steps[0][0])
    render_network_globe(active=True, progress=0.0)
    result = dict(initial_state)
    try:
        for update in _graphs()[workflow].stream(initial_state, stream_mode="updates"):
            if not isinstance(update, dict):
                continue
            for stage, values in update.items():
                if stage not in step_labels:
                    continue
                if isinstance(values, dict):
                    result.update(values)
                completed.add(stage)
                next_stage = next(
                    (name for name, _ in steps if name not in completed), ""
                )
                render_progress(active_stage=next_stage)
                render_network_globe(
                    active=True,
                    progress=len(completed) / len(steps),
                )
    except Exception:
        active_stage = next((name for name, _ in steps if name not in completed), steps[-1][0])
        render_progress(failed_stage=active_stage)
        render_network_globe(progress=len(completed) / len(steps))
        raise

    progress.progress(100, text="All stages complete")
    render_progress()
    render_network_globe(progress=1.0)
    return result


def render_research_section(question: str) -> None:
    if not st.button("Run research", type="primary", disabled=not question):
        return

    try:
        result = _run_with_progress("response", initial_research_state(question))
    except Exception as error:
        st.error(f"The workflow could not finish: {error}")
        return

    st.subheader("Research Response")
    st.write(result["response"])
    with st.expander("Planner output"):
        st.json(result["research_plan"])
    with st.expander("Research results"):
        st.json(result["research_results"])


def render_evidence_section(question: str) -> None:
    if st.button("Build evidence ledger", type="primary", disabled=not question):
        try:
            result = _run_with_progress("evidence", initial_evidence_state(question))
            st.subheader("New Evidence Records")
            st.json(result["evidence_records"])
        except Exception as error:
            st.error(f"The evidence workflow could not finish: {error}")

    store = _services().store
    stored_records = store.load_evidence()
    st.subheader("Evidence Ledger")
    if stored_records:
        render_dashboard(stored_records)
        st.dataframe(stored_records, width="stretch", hide_index=True)
        st.caption(f"{len(stored_records)} records · SQLite: {store.db_path}")
    else:
        render_empty_state("🔗", "Run a research question to see sources here.")


def render_dashboard(evidence_records: List[EvidenceRecord]) -> None:
    by_type = Counter(record.get("source_type") for record in evidence_records)
    by_confidence = Counter(record.get("confidence") for record in evidence_records)
    unique_sources = {record["url"] for record in evidence_records if record.get("url")}

    st.subheader("Research Dashboard")
    render_metric_grid(
        [
            ("Evidence Records", len(evidence_records)),
            ("Unique Sources", len(unique_sources)),
            ("SEC Filings", by_type["filings"]),
            ("Web Evidence", by_type["web"]),
            ("Financial Evidence", by_type["financials"]),
            ("High Confidence", by_confidence["high"]),
        ],
        "dashboard-grid",
    )

    st.caption(
        f"Confidence breakdown: {by_confidence['high']} high, "
        f"{by_confidence['medium']} medium, {by_confidence['low']} low"
    )


def render_empty_state(glyph: str, message: str) -> None:
    st.markdown(
        f'<div class="empty-state"><span class="empty-state-glyph">{glyph}</span>'
        f'<span class="empty-state-text">{message}</span></div>',
        unsafe_allow_html=True,
    )


def render_metric_grid(metrics: List[tuple], class_name: str) -> None:
    tiles = "".join(
        f'<div class="metric-tile"><span class="metric-label">{label}</span>'
        f'<span class="metric-value">{value}</span></div>'
        for label, value in metrics
    )
    st.markdown(
        f'<div class="metric-grid {class_name}">{tiles}</div>',
        unsafe_allow_html=True,
    )


def render_report_section(question: str) -> None:
    run = st.button("Generate report", type="primary", disabled=not question)
    if not run:
        if not _services().store.load_reports():
            render_empty_state(
                "📄", "Run the report workflow to generate your first report."
            )
        return

    try:
        result = _run_with_progress("report", initial_report_state(question))
    except Exception as error:
        st.error(f"The report pipeline could not finish: {error}")
        return

    store = _services().store
    st.success(f"Report #{result['report_id']} saved.")
    render_dashboard(result["evidence_records"])
    st.markdown(result["report_markdown"])

    with st.expander(f"Evidence Used ({len(result['evidence_records'])} Records)"):
        st.json(build_evidence_packet(result["evidence_records"]))

    with st.expander("Saved Reports"):
        saved_reports = store.load_reports()
        if not saved_reports:
            st.info("No saved reports yet.")
        for saved in saved_reports:
            st.markdown(
                f"**#{saved['id']}** — {saved['question']}  \n"
                f"{saved['evidence_count']} Evidence Records · {saved['created_at']}"
            )


def render_network_globe(active: bool = False, progress: float = 0.0) -> None:
    globe_html = (Path(__file__).parent / "network_globe.html").read_text(encoding="utf-8")
    globe_html = globe_html.replace("__RESEARCH_ACTIVE__", str(active).lower())
    globe_html = globe_html.replace("__RESEARCH_PROGRESS__", f"{max(0.0, min(progress, 1.0)):.3f}")
    globe_slot = _GLOBE_SLOT
    if globe_slot is None:
        components.html(globe_html, height=320, scrolling=False)
        return

    globe_slot.empty()
    with globe_slot.container():
        components.html(globe_html, height=320, scrolling=False)


def main() -> None:
    st.set_page_config(page_title="Signal Research", page_icon="🔎", layout="wide")
    st.session_state.setdefault("dark_mode", True)
    apply_styles(dark_mode=st.session_state["dark_mode"])

    # Mode toggle pinned to the top-right, above the hero.
    _, toggle_col = st.columns([0.8, 0.2], vertical_alignment="center")
    with toggle_col:
        st.toggle("Mode", key="dark_mode")

    hero_copy, hero_visual = st.columns([0.64, 0.36], gap="small", vertical_alignment="center")
    with hero_copy:
        st.markdown('<div class="workspace-kicker">SINGLE AGENT TEAM · RESEARCH INTELLIGENCE</div>', unsafe_allow_html=True)
        st.title("Signal Research")
        st.caption("Evidence-led market intelligence, from question to report.")
    with hero_visual:
        global _GLOBE_SLOT
        _GLOBE_SLOT = st.empty()
        render_network_globe()

    try:
        services = _services()
    except MissingSettingsError as error:
        st.error(str(error))
        st.stop()

    evidence_records = services.store.load_evidence()
    saved_reports = services.store.load_reports()
    unique_sources = {
        record.get("url") for record in evidence_records if record.get("url")
    }

    # Centered focal column: input card, progress/stages and results read as
    # one narrow, intentional stack (the hero above stays full width). The
    # 'key' gives each container a stable st-key-* class for CSS targeting.
    focal = st.container(key="focal-column")
    with focal:
        # Input "card": the dominant Research Question control on a flat surface.
        input_card = st.container(key="input-card")
        with input_card:
            question = st.text_input(
                "Research Question",
                value=DEFAULT_QUESTION,
                placeholder="What would you like to investigate?",
            ).strip()

        # Tab labels carry stored-state badges so people know where to look next.
        source_count = len(unique_sources)
        evidence_label = (
            f"Evidence Ledger · {source_count} sources" if source_count else "Evidence Ledger"
        )
        report_label = (
            f"Report ✓ Ready · {len(saved_reports)}" if saved_reports else "Report"
        )

        research_tab, evidence_tab, report_tab = st.tabs(
            ["Research", evidence_label, report_label]
        )
        with research_tab:
            render_research_section(question)
        with evidence_tab:
            render_evidence_section(question)
        with report_tab:
            render_report_section(question)

    st.markdown('<div class="section-kicker">WORKSPACE OVERVIEW</div>', unsafe_allow_html=True)
    render_metric_grid(
        [
            ("Evidence Records", len(evidence_records)),
            ("Unique Sources", len(unique_sources)),
            ("Saved Reports", len(saved_reports)),
        ],
        "overview-grid",
    )


if __name__ == "__main__":
    main()
