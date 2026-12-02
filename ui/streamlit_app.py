"""Streamlit front end for the research desk.

Ask a question, watch the verified pipeline run, then read the report with
inspectable citations, browse evidence and sources (with credibility and
disagreements), ask follow-ups that persist with the report, see what the run
cost, compare against another saved report, and export. This is the only
module that imports Streamlit.
"""

import html
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# `streamlit run ui/streamlit_app.py` puts only ui/ on sys.path; add the project
# root so `research_agent` imports however the app is launched.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from research_agent import verification as verification_mod
from research_agent.compare import compare_reports
from research_agent.config import MissingSettingsError, Settings
from research_agent.dates import date_from_url
from research_agent.credibility import annotate, domain, find_disagreements
from research_agent.evidence import coverage_gaps, describe_gap
from research_agent.export import report_bundle, report_html, safe_csv
from research_agent.followup import run_followup
from research_agent.pipeline import (
    Services,
    build_services,
    build_verified_report_graph,
    initial_verified_report_state,
)
from research_agent.verification import citation_check, cited_evidence_ids
from ui.formatting import evidence_rows, for_display, link_citations, short, source_rows, without_sources
from ui.styles import apply_styles

APP_NAME = "Research desk"

# Short label shown on the button -> full question loaded into the composer.
EXAMPLE_QUESTIONS = [
    ("NVIDIA vs. AMD", "How is NVIDIA positioning itself against AMD in the AI chip market?"),
    ("Tesla market-share risks", "What are the main risks to Tesla's EV market share in 2026?"),
    ("Enterprise AI assistants", "How are Microsoft and Google competing in enterprise AI assistants?"),
]

# Session-state keys
QUESTION = "question"          # the composer text area
RUN = "current_run"            # {"question", "result", "seconds", "log", "origin", "metrics"}
RUN_EVIDENCE = "run_evidence"  # report evidence + anything follow-ups added
FOLLOWUPS = "followups"        # follow-up answers, oldest first
WORKSPACE = "workspace"
PAGE_SIZE = 25

METHODOLOGY = """
1. **Plan.** The question becomes at most six research tasks across web news, market data, and SEC filings.
2. **Research and ground.** Each passage the model quotes is matched against the fetched source text.
   A quote whose numbers, signs, or negations differ from the source is dropped.
3. **Write.** A nine-section report cites evidence as [E1], [E2], …
4. **Verify.** Every section's citations are checked against their evidence. Failing sections are
   rewritten and re-checked up to twice.
5. **Approve.** Only a report that passes, has substantive findings, and cites linkable sources
   can be downloaded.

Follow-ups answer from the report's evidence first, run at most one extra research pass, and are
citation-checked before they are shown. This is a citation check, not independent fact-checking.
"""

STAGES = [
    ("plan", "Plan", "Splitting into tasks…"),
    ("research", "Research", "Searching sources…"),
    ("evidence", "Evidence", "Matching quotes to sources…"),
    ("report", "Write", "Drafting sections…"),
    ("verify", "Verify", "Checking citations…"),
]
_STAGE_LABEL = {node: label for node, label, _ in STAGES}


# ---------------- Services ----------------
@st.cache_resource
def _base_services() -> Services:
    load_dotenv()
    return build_services(Settings.from_env())


@st.cache_resource
def _settings() -> Settings:
    load_dotenv()
    return Settings.from_env()


def _workspace() -> str:
    if WORKSPACE not in st.session_state:
        settings = _settings()
        private = getattr(settings, "private_sessions", False)
        st.session_state[WORKSPACE] = (
            f"session-{uuid.uuid4().hex[:12]}" if private else getattr(settings, "workspace", "default")
        )
    return st.session_state[WORKSPACE]


@st.cache_resource
def _scoped_services(workspace: str) -> Services:
    services = _base_services()
    store = services.store
    if hasattr(store, "for_workspace") and getattr(store, "workspace", "default") != workspace:
        store = store.for_workspace(workspace)
    return replace(services, store=store)


def _services() -> Services:
    return _scoped_services(_workspace())


@st.cache_resource
def _graph(workspace: str):
    return build_verified_report_graph(_scoped_services(workspace))


def _meter():
    return getattr(_services(), "meter", None)


# ---------------- Approval ----------------
def approval(result: dict) -> dict:
    decide = getattr(verification_mod, "approval_decision", None)
    if decide:
        return decide(result)
    approved = verification_mod.is_report_approved(result)
    return {"approved": approved, "reasons": [] if approved else ["Citation check did not pass."]}


def outcomes(verification: dict) -> Dict[str, List[dict]]:
    fn = getattr(verification_mod, "citation_outcomes", None)
    if fn:
        return fn(verification or {})
    by_id: Dict[str, List[dict]] = {}
    for issue in (verification or {}).get("issues") or []:
        if issue.get("evidence_id"):
            by_id.setdefault(issue["evidence_id"], []).append(issue)
    return by_id


# ---------------- Formatting helpers ----------------
def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def nice_date(value: Optional[str], with_time: bool = False) -> str:
    if not value:
        return "—"
    text = str(value)
    if len(text) == 7 and text[4] == "-":  # month-only dates, e.g. 2026-09
        try:
            return datetime.strptime(text, "%Y-%m").strftime("%b %Y")
        except ValueError:
            return text
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text[:10]
    text = f"{parsed.day} {parsed.strftime('%b %Y')}"
    return f"{text}, {parsed.strftime('%H:%M')} UTC" if with_time else text


def http_url(url) -> str:
    url = str(url or "")
    return url if url.startswith(("http://", "https://")) else ""


def link(url, text) -> str:
    url = http_url(url)
    if not url:
        return esc(text)
    return f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer">{esc(text)}</a>'


def table(headers: List[tuple], rows: List[List[str]]) -> None:
    """headers: (label, css class). rows: pre-escaped HTML cells."""
    head = "".join(f'<th class="{cls}">{esc(label)}</th>' for label, cls in headers)
    body = "".join(
        "<tr>" + "".join(f'<td class="{headers[i][1]}">{cell}</td>' for i, cell in enumerate(row)) + "</tr>"
        for row in rows
    )
    st.markdown(
        f'<div class="data-scroll"><table class="data-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def dash(value) -> str:
    return esc(value) if value not in (None, "", "None", "—") else '<span class="muted">—</span>'


# ---------------- Globe (brand mark; lights up as a run progresses) ----------------
_GLOBE_HTML = Path(__file__).parent / "network_globe.html"


def render_globe(slot, active: bool = False, progress: float = 0.0, height: int = 300) -> None:
    page = _GLOBE_HTML.read_text(encoding="utf-8")
    page = page.replace("__RESEARCH_ACTIVE__", str(active).lower())
    page = page.replace("__RESEARCH_PROGRESS__", f"{max(0.0, min(progress, 1.0)):.3f}")
    with slot.container():
        components.html(page, height=height, scrolling=False)


# ---------------- Running ----------------
def _describe_step(node: str, update: dict) -> str:
    if node == "plan":
        return f"{len(update.get('research_plan') or [])} tasks planned"
    if node == "research":
        results = update.get("research_results") or []
        sources = sum(len(item.get("results") or []) for item in results)
        errors = sum(1 for item in results for r in item.get("results") or [] if "error" in r)
        return f"{sources - errors} sources · {errors} errors"
    if node == "evidence":
        records = update.get("evidence_records") or []
        gaps = coverage_gaps(update.get("coverage") or [])
        note = f" · {len(gaps)} gaps" if gaps else ""
        return f"{len(records)} evidence records{note}"
    if node == "report":
        return "9 sections drafted"
    if node == "verify":
        v = update.get("verification") or {}
        rounds = len(v.get("revisions") or [])
        return (f"{v.get('overall_status', 'FAIL')} · {v.get('initial_issue_count', 0)} found · "
                f"{v.get('issue_count', 0)} open")
    return node


def render_stages(slot, done: dict, active: str = "", failed: str = "",
                  active_seconds: Optional[float] = None) -> None:
    """One card per pipeline stage: done (with its result), active, failed, or waiting."""
    cards = []
    for index, (node, label, doing) in enumerate(STAGES, start=1):
        if node in done:
            state, marker, detail = "is-complete", "&#10003;", done[node]
        elif node == failed:
            state, marker, detail = "is-failed", "!", "Stopped here"
        elif node == active:
            state, marker, detail = "is-active", str(index), doing
            if active_seconds is not None:
                detail = f"{doing} {active_seconds:.0f}s"
        else:
            state, marker, detail = "is-pending", str(index), "Waiting"
        current = ' aria-current="step"' if node == active else ""
        cards.append(
            f'<li class="workflow-step {state}"{current} title="{esc(label)}: {esc(detail)}">'
            f'<span class="workflow-step-head"><span class="workflow-step-marker">{marker}</span>'
            f'<span class="workflow-step-label">{esc(label)}</span></span>'
            f'<span class="workflow-step-detail">{esc(detail)}</span></li>'
        )
    slot.markdown(f'<ol class="workflow-progress-steps" aria-label="Pipeline stages">{"".join(cards)}</ol>',
                  unsafe_allow_html=True)


def saved_stage_details(result: dict) -> dict:
    """Stage results for a reopened report (the live log isn't stored)."""
    evidence = result.get("evidence_records") or []
    verification = result.get("verification") or {}
    done = {
        "plan": "Plan completed",
        "research": f"{len(source_rows(evidence))} sources used",
        "evidence": f"{len(evidence)} evidence records",
        "report": "9 sections drafted",
    }
    if verification:
        done["verify"] = _describe_step("verify", {"verification": verification})
    return done


def render_pipeline(run: dict) -> None:
    """Completed stage cards and progress bar shown above an opened report."""
    order = [node for node, _, _ in STAGES]
    done = run.get("stages") or saved_stage_details(run["result"])
    finished = sum(1 for node in order if node in done)
    with st.container(key="pipeline"):
        text = f"{finished} of {len(order)} stages complete"
        if run.get("seconds"):
            text += f" · {run['seconds']:.0f}s"
        st.progress(int(finished * 100 / len(order)), text=text)
        render_stages(st.empty(), done)


# ---------------- Background research jobs ----------------
# A run lives in a worker thread, not in the page script, so the user can open
# other reports while it works. The page polls the job from a fragment that
# refreshes every second. Workers never call Streamlit.
JOB = "active_job"            # session key: id of this session's running/finished job
JOB_STATUS = "job_status"     # mirrors the job status for tests and reruns
JOB_SEEN = "_job_seen_stages"  # stages seen at the last full-page refresh
BROWSED = "_browsed_during_job"


@dataclass
class ResearchJob:
    question: str
    started: float = field(default_factory=time.perf_counter)
    status: str = "running"  # running | done | error
    done: dict = field(default_factory=dict)
    log: List[str] = field(default_factory=list)
    stage_usage: List[dict] = field(default_factory=list)
    state: dict = field(default_factory=dict)
    error: str = ""
    failed_stage: str = ""
    seconds: float = 0.0
    stage_started: float = field(default_factory=time.perf_counter)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def next_stage(self) -> str:
        return next((node for node, _, _ in STAGES if node not in self.done), "")

    def fraction(self) -> float:
        return len(self.done) / len(STAGES)


@st.cache_resource
def _jobs() -> Dict[str, ResearchJob]:
    return {}


def _active_job() -> Optional[ResearchJob]:
    job_id = st.session_state.get(JOB)
    return _jobs().get(job_id) if job_id else None


def _work(job: ResearchJob, graph, meter, store) -> None:
    """Worker thread: stream the graph and record progress on the job."""
    last_snapshot = meter.snapshot() if meter else None
    try:
        for chunk in graph.stream(dict(job.state), stream_mode="updates"):
            for node, update in chunk.items():
                now = time.perf_counter()
                line = _describe_step(node, update or {})
                usage = {"stage": _STAGE_LABEL.get(node, node), "seconds": round(now - job.stage_started, 1)}
                if meter:
                    from research_agent.llm import diff_usage
                    snapshot = meter.snapshot()
                    usage.update(diff_usage(last_snapshot, snapshot))
                    last_snapshot = snapshot
                with job.lock:
                    job.state.update(update or {})
                    job.log.append(f"{_STAGE_LABEL.get(node, node)}: {line}")
                    job.stage_usage.append(usage)
                    if node in _STAGE_LABEL:
                        job.done[node] = line
                    job.stage_started = now
        seconds = round(time.perf_counter() - job.started, 1)
        report_id = job.state.get("report_id")
        if report_id and hasattr(store, "save_run_metrics"):
            try:
                store.save_run_metrics(report_id, {"seconds": seconds, "stages": job.stage_usage})
            except Exception:
                pass
        with job.lock:
            job.seconds, job.status = seconds, "done"
    except Exception as error:
        with job.lock:
            job.failed_stage = job.next_stage() or STAGES[-1][0]
            from research_agent.llm import friendly_error
            job.error, job.status = friendly_error(error), "error"
            job.seconds = round(time.perf_counter() - job.started, 1)


def start_research(question: str) -> None:
    """Start a background run for this session (one at a time)."""
    job = ResearchJob(question=question, state=dict(initial_verified_report_state(question)))
    job_id = uuid.uuid4().hex
    _jobs()[job_id] = job
    st.session_state[JOB] = job_id
    st.session_state[JOB_STATUS] = "running"
    st.session_state[JOB_SEEN] = 0
    st.session_state[BROWSED] = False
    services = _services()
    threading.Thread(
        target=_work,
        args=(job, _graph(_workspace()), getattr(services, "meter", None), services.store),
        daemon=True,
        name="research-run",
    ).start()


def _open_job() -> None:
    """Open the finished job's report and forget the job."""
    job = _active_job()
    if not job or job.status != "done":
        return
    with job.lock:
        _open_run({
            "question": job.question,
            "result": job.state,
            "seconds": job.seconds,
            "log": list(job.log),
            "origin": "live",
            "metrics": {"seconds": job.seconds, "stages": list(job.stage_usage)},
            "stages": dict(job.done),
        })
    _dismiss_job()


def _dismiss_job() -> None:
    job_id = st.session_state.pop(JOB, None)
    if job_id:
        _jobs().pop(job_id, None)
    st.session_state[JOB_STATUS] = "idle"


def job_globe_state(default_progress: float) -> tuple:
    """(active, progress) for the globe: follows a running job, else the default."""
    job = _active_job()
    if job and job.status == "running":
        return True, job.fraction()
    return False, default_progress


@st.fragment(run_every=1.0)
def render_job_panel() -> None:
    """Live progress for this session's background run; refreshes every second."""
    job = _active_job()
    if not job:
        return
    with job.lock:
        status, done, question = job.status, dict(job.done), job.question
        elapsed = (job.seconds if status != "running" else time.perf_counter() - job.started)
        stage_elapsed = time.perf_counter() - job.stage_started
        error, failed = job.error, job.failed_stage
    st.session_state[JOB_STATUS] = status
    order = [node for node, _, _ in STAGES]

    with st.container(key="job-panel"):
        st.markdown(f'<div class="job-heading">{"Researching" if status == "running" else "Run"} · '
                    f"{esc(question)}</div>", unsafe_allow_html=True)
        if status == "running":
            text = f"{len(done)} of {len(order)} stages · {elapsed:.0f}s elapsed"
        elif status == "done":
            text = f"All {len(order)} stages complete · {elapsed:.0f}s"
        else:
            text = f"Stopped during {_STAGE_LABEL[failed]} · {elapsed:.0f}s"
        st.progress(int(len(done) * 100 / len(order)), text=text)
        active = next((n for n in order if n not in done), "") if status == "running" else ""
        render_stages(st.empty(), done, active=active, failed=failed if status == "error" else "",
                      active_seconds=stage_elapsed if status == "running" else None)

        if status == "running":
            # Refresh the whole page once per finished stage so the globe follows along.
            if len(done) != st.session_state.get(JOB_SEEN, 0):
                st.session_state[JOB_SEEN] = len(done)
                st.rerun(scope="app")
        elif status == "done":
            if not st.session_state.get(BROWSED):
                _open_job()  # user stayed put: show the new report right away
                st.rerun(scope="app")
            with st.container(horizontal=True, vertical_alignment="center", key="job-actions"):
                st.button("Open new report", key="open_job", type="primary", on_click=_open_job)
                st.button("Dismiss", key="dismiss_job", type="tertiary", on_click=_dismiss_job)
        else:
            st.error(f"Research stopped; no report was produced. {error}")
            st.button("Dismiss", key="dismiss_job", type="tertiary", on_click=_dismiss_job)


def _open_run(run: dict, followups: Optional[List[dict]] = None, evidence: Optional[List[dict]] = None) -> None:
    st.session_state[RUN] = run
    st.session_state[RUN_EVIDENCE] = list(evidence or run["result"].get("evidence_records") or [])
    st.session_state[FOLLOWUPS] = list(followups or [])


def _open_saved(report_id: int) -> None:
    if _active_job():
        st.session_state[BROWSED] = True  # don't yank the user away when the run finishes
    store = _services().store
    saved = store.get_report(report_id)
    if not saved:
        st.toast("That report could not be found.")
        return
    result = {
        "question": saved["question"],
        "report_id": saved["id"],
        "report": {},
        "report_markdown": saved["report_markdown"],
        "final_report_markdown": saved["report_markdown"] if saved["status"] == "PASS" else "",
        "verification": saved["verification"],
        "evidence_records": saved["evidence_records"],
        "coverage": [],
        "status": saved["status"],
    }
    metrics = store.get_run_metrics(saved["id"]) if hasattr(store, "get_run_metrics") else None
    thread = store.load_followup_thread(saved["id"]) if hasattr(store, "load_followup_thread") else {}
    _open_run(
        {
            "question": saved["question"],
            "result": result,
            "seconds": (metrics or {}).get("seconds"),
            "log": [],
            "origin": "saved",
            "created_at": saved["created_at"],
            "metrics": metrics,
        },
        followups=(thread or {}).get("followups"),
        evidence=(thread or {}).get("evidence_records") or None,
    )
    st.session_state[QUESTION] = saved["question"]


# ---------------- Masthead ----------------
def render_masthead() -> None:
    with st.container(key="masthead"):
        name, methods = st.columns([10, 2], vertical_alignment="center", gap="small")
        name.markdown(
            f'<div class="masthead-name">{APP_NAME}<span>Citation-checked market research</span></div>',
            unsafe_allow_html=True,
        )
        with methods.popover("Methodology", width="stretch"):
            st.markdown(METHODOLOGY)


# ---------------- Sidebar ----------------
_STATUS_TEXT = {"PASS": "PASS", "FAIL": "FAIL", "pending": "Pending", "interrupted": "Interrupted"}


def _history_status(store, report: dict) -> str:
    """PASS only if the report still meets today's approval rule (older PASSes may not)."""
    if report["status"] != "PASS":
        return _STATUS_TEXT.get(report["status"], "Draft")
    saved = store.get_report(report["id"])
    if not saved:
        return "PASS"
    result = {**saved, "final_report_markdown": saved["report_markdown"], "report": {}}
    return "PASS" if approval(result)["approved"] else "Not approved"


def render_sidebar(show_globe: bool = False):
    """Saved-report list; returns (globe slot, height) when the compact globe is shown.

    With a report open, the globe rests on the "done" color (green) if the report is
    approved, or on the verify-stage color (amber) if it failed the citation check.
    """
    store = _services().store
    globe = None
    with st.sidebar:
        if show_globe:
            run = st.session_state.get(RUN) or {}
            resting = 1.0 if approval(run.get("result") or {})["approved"] else 0.8
            active, progress = job_globe_state(resting)
            with st.container(key="sidebar-globe"):
                slot = st.empty()
                render_globe(slot, active=active, progress=progress, height=170)
            globe = (slot, 170)
        st.markdown('<div class="sidebar-heading">Saved reports</div>', unsafe_allow_html=True)
        query = st.text_input("Search saved reports", key="history_search", placeholder="Search questions",
                              label_visibility="collapsed")
        try:
            reports = store.list_reports(limit=30, query=query.strip() or None)
        except TypeError:
            reports = store.list_reports(limit=30)
        if not reports:
            st.caption("No saved reports yet." if not query else "No matching reports.")
        current = (st.session_state.get(RUN) or {}).get("result", {}).get("report_id")
        with st.container(key="history-list", gap=None):
            for report in reports:
                status = _history_status(store, report)
                st.button(
                    f"{report['question']}\n\n#{report['id']} · {nice_date(report['created_at'])} · {status}",
                    key=f"history_{report['id']}",
                    help=report["question"],
                    on_click=_open_saved,
                    args=(report["id"],),
                    type="primary" if report["id"] == current else "secondary",
                    width="stretch",
                )
    return globe


# ---------------- Composer ----------------
def _start_from_composer() -> None:
    """Run-button callback: starts before the page redraws, so the button is
    already disabled (and the live panel visible) on the very next render."""
    question = (st.session_state.get(QUESTION) or "").strip()
    if question and not _active_job():
        start_research(question)


def _use_example(question: str) -> None:
    st.session_state[QUESTION] = question


def render_composer() -> str:
    """The question box, examples, and Run button (which starts a background run)."""
    st.session_state.setdefault(QUESTION, "")
    with st.container(key="composer"):
        with st.container(key="input-card"):
            question = st.text_area(
                "Research question",
                key=QUESTION,
                height=90,
                placeholder="Name a company, market, or event.",
            ).strip()
        with st.container(key="question-examples", horizontal=True, vertical_alignment="center"):
            st.markdown('<span class="examples-label">Examples</span>', unsafe_allow_html=True)
            for index, (label, full) in enumerate(EXAMPLE_QUESTIONS):
                st.button(label, key=f"example_{index}", help=full, on_click=_use_example,
                          args=(full,), type="tertiary")
        with st.container(key="research-action", horizontal=True, vertical_alignment="center"):
            busy = _active_job() is not None
            st.button("Run research", type="primary", disabled=not question or busy,
                      key="run", width="content", on_click=_start_from_composer)
            st.caption("A run is in progress below" if busy else "Typically 3–4 min")
    return question


# ---------------- Results ----------------
def render_run(question: str) -> None:
    run = st.session_state[RUN]
    result = run["result"]
    evidence = result.get("evidence_records") or []
    verification = result.get("verification") or {}
    decision = approval(result)
    approved = decision["approved"]
    if not approved:
        # A failed report's approved text is blank by design; explain the real cause.
        stored = (verification.get("approval") or {}).get("reasons")
        draft = approval({**result, "final_report_markdown": result.get("report_markdown", "")})
        decision = {"approved": False, "reasons": stored or draft["reasons"]}

    with st.container(key="report-heading"):
        st.markdown(f"# {esc(run['question'])}")
    report_id = result.get("report_id")
    when = nice_date(run.get("created_at"), with_time=True) if run.get("created_at") else "Just now"
    meta = [f"Report #{report_id}" if report_id else "Unsaved report", when,
            f"{len(source_rows(evidence))} sources", f"{len(evidence)} evidence records"]
    if run.get("seconds"):
        meta.append(f"{run['seconds']:.0f}s run")
    st.markdown('<div class="report-meta">' + "".join(f"<span>{esc(m)}</span>" for m in meta) + "</div>",
                unsafe_allow_html=True)

    status = verification.get("overall_status")
    open_issues = verification.get("issue_count", 0)
    if approved:
        line = (f'Citation check · <b class="is-pass">PASS</b> · {open_issues} open issues'
                f'<span class="scope">Independent fact-checking is outside scope.</span>')
    elif status:
        reasons = "; ".join(decision.get("reasons") or []) or "See Verification for details."
        line = f'Citation check · <b class="is-fail">FAIL</b> · {esc(reasons)}'
    else:
        line = '<b class="is-muted">Unverified</b> · this report predates citation checking.'
    st.markdown(f'<div class="report-status">{line}</div>', unsafe_allow_html=True)

    render_pipeline(run)

    if run["question"] != question and question:
        st.warning("Question edited. Run research to update the report; the report below answers the earlier question.")

    run_evidence = st.session_state.get(RUN_EVIDENCE) or []
    followups = st.session_state.get(FOLLOWUPS) or []
    tabs = st.tabs([
        "Report",
        f"Evidence · {len(run_evidence)}",
        f"Sources · {len(source_rows(evidence))}",
        f"Follow-ups · {len(followups)}",
        "Verification",
        "Run cost",
        "Compare",
    ])
    with tabs[0]:
        render_report(run, result, approved, verification)
    with tabs[1]:
        render_evidence(run_evidence, verification)
    with tabs[2]:
        render_sources(evidence)
    with tabs[3]:
        render_followups(result, approved)
    with tabs[4]:
        render_quality(run, result, verification, decision)
    with tabs[5]:
        render_cost(run)
    with tabs[6]:
        render_compare(result)


def render_report(run: dict, result: dict, approved: bool, verification: dict) -> None:
    evidence = result.get("evidence_records") or []
    if not approved:
        st.caption("This draft did not pass the citation check, so it cannot be downloaded.")
        with st.expander("Unapproved draft (for inspection only, not downloadable)"):
            with st.container(key="report-body-draft"):
                st.markdown(for_display(without_sources(result.get("report_markdown", "")), evidence))
        return

    text = result["final_report_markdown"]
    rid = result.get("report_id", 0)
    thread_items = [{k: v for k, v in item.items() if k != "evidence_records"}
                    for item in st.session_state.get(FOLLOWUPS) or []]
    with st.container(horizontal=True, key="downloads"):
        st.download_button("Report (.md)", data=link_citations(text, evidence),
                           file_name=f"research_report_{rid}.md", mime="text/markdown", key="download_report")
        st.download_button("Evidence (.csv)", data=safe_csv(evidence_rows(evidence)),
                           file_name=f"research_evidence_{rid}.csv", mime="text/csv", key="download_evidence")
        st.download_button("Printable (.html)", data=report_html(result),
                           file_name=f"research_report_{rid}.html", mime="text/html", key="download_html")
        st.download_button("Bundle (.json)",
                           data=report_bundle(result, metrics=run.get("metrics"), followups=thread_items),
                           file_name=f"research_bundle_{rid}.json", mime="application/json",
                           key="download_bundle")

    cited = [cid for cid in dict.fromkeys(cited_evidence_ids(text)) if _evidence_index(cid, evidence) is not None]
    if cited:
        render_inspector(evidence, verification, cited, key="report_inspect", label="Inspect a citation")
    with st.container(key="report-body"):
        st.markdown(for_display(without_sources(text), evidence))


def _evidence_index(evidence_id: str, evidence: list) -> Optional[int]:
    try:
        index = int(str(evidence_id).lstrip("E")) - 1
    except ValueError:
        return None
    return index if 0 <= index < len(evidence) else None


def _highlight(context: str, passage: str, record: Optional[dict] = None) -> str:
    """Escape the source context and mark the quoted passage inside it.

    Uses the exact grounded span when the record has one; falls back to a text search.
    """
    span = (record or {}).get("source_span") or {}
    offset = (record or {}).get("source_context_start")
    if context and isinstance(offset, int) and isinstance(span.get("start"), int):
        start, end = span["start"] - offset, span["end"] - offset
        if 0 <= start < end <= len(context):
            return f"{esc(context[:start])}<mark>{esc(context[start:end])}</mark>{esc(context[end:])}"
    if not context:
        return esc(passage)
    start = context.lower().find((passage or "").lower()) if passage else -1
    if start == -1:
        return esc(context)
    end = start + len(passage)
    return f"{esc(context[:start])}<mark>{esc(context[start:end])}</mark>{esc(context[end:])}"


def render_inspector(evidence: list, verification: dict, ids: List[str], key: str, label: str) -> None:
    by_id = outcomes(verification)
    choice = st.selectbox(
        label, ids, key=key, index=None, placeholder="Choose an evidence ID",
        format_func=lambda cid: f"{cid} · {short(evidence[_evidence_index(cid, evidence)].get('claim'), 70)}",
    )
    if not choice:
        return
    record = evidence[_evidence_index(choice, evidence)]
    issues = by_id.get(choice) or []
    if issues:
        outcome = '<span class="outcome-fail">Flagged by verifier</span>: ' + esc(
            "; ".join(f"{i.get('type', 'issue')} — {i.get('explanation', '')}" for i in issues))
    elif verification:
        outcome = '<span class="outcome-pass">No verifier issues</span>'
    else:
        outcome = "No verification record"
    cred = annotate([record])[0]
    passage = record.get("evidence") or ""
    context = record.get("source_context") or ""
    source = record.get("source") or domain(record.get("url") or "") or "Unknown source"
    st.markdown(
        f'<div class="inspector"><div class="claim">{esc(choice)} · {esc(record.get("claim"))}</div>'
        f"<blockquote>{_highlight(context, passage, record)}</blockquote>"
        f'<div class="meta">{link(record.get("url"), source)} · {esc(record.get("source_type") or "—")} · '
        f'{esc(nice_date(record.get("publication_date") or date_from_url(record.get("url"))))} · confidence {esc(record.get("confidence") or "—")} · '
        f'source tier {esc(cred.get("tier", "unknown"))}</div>'
        f'<div class="meta">{outcome}</div></div>',
        unsafe_allow_html=True,
    )


def render_followups(result: dict, approved: bool) -> None:
    st.caption("Answers come from this report's evidence first; if that isn't enough, one targeted research "
               "pass runs. Every answer is citation-checked before it is shown, and the thread is saved with the report.")
    if not approved:
        st.warning("The report did not pass the citation check, so follow-ups are not certified.")

    for item in st.session_state.get(FOLLOWUPS) or []:
        render_followup_answer(item)

    asked = st.chat_input("Ask a follow-up about this report", key="followup_input")
    if not asked:
        return
    with st.chat_message("user"):
        st.markdown(asked)
    base = {**result, "evidence_records": st.session_state.get(RUN_EVIDENCE) or []}
    history = [{"question": f["followup_question"], "answer": f.get("answer", "")}
               for f in st.session_state.get(FOLLOWUPS) or []]
    try:
        with st.spinner("Checking the evidence"):
            try:
                answer = run_followup(_services(), asked, base, history=history)
            except TypeError:
                answer = run_followup(_services(), asked, base)
    except Exception as error:
        st.error(f"Follow-up could not be answered: {error}")
        return
    st.session_state[RUN_EVIDENCE] = answer["evidence_records"]
    st.session_state[FOLLOWUPS] = (st.session_state.get(FOLLOWUPS) or []) + [
        {**answer, "followup_question": asked.strip(), "question": asked.strip(), "evidence_records": None}
    ]
    store = _services().store
    if result.get("report_id") and hasattr(store, "save_followup_thread"):
        try:
            store.save_followup_thread(result["report_id"], st.session_state[FOLLOWUPS],
                                       st.session_state[RUN_EVIDENCE])
        except Exception:
            pass
    st.rerun()


def render_followup_answer(item: dict) -> None:
    evidence = st.session_state.get(RUN_EVIDENCE) or []
    with st.chat_message("user"):
        st.markdown(item["followup_question"])
    with st.chat_message("assistant"):
        if item.get("supported"):
            st.markdown(for_display(item["answer"], evidence))
        else:
            st.error(item["answer"])
            for issue in (item.get("verification") or {}).get("issues") or []:
                st.markdown(f"- **{issue.get('type', 'issue')}** ({issue.get('evidence_id') or 'no evidence ID'}): "
                            f"{issue.get('explanation', '')}")
        meta = ["extra research: " + ("yes" if item.get("additional_research_performed") else "no")]
        if item.get("new_evidence_count"):
            meta.append(f"{item['new_evidence_count']} new evidence records")
        if item.get("cited_ids"):
            meta.append("cited " + ", ".join(item["cited_ids"]))
        st.caption(" · ".join(meta))
        if item.get("research_error"):
            st.caption(f"Research note: {item['research_error']}")


def render_sources(evidence: list) -> None:
    rows = source_rows(evidence)
    if not rows:
        st.caption("No sources were recorded for this report.")
        return
    cred_by_id = {c["id"]: c for c in annotate(evidence)}
    table_rows = []
    for row in rows:
        first = row["labels"].split(", ")[0]
        cred = cred_by_id.get(first, {})
        tier = cred.get("tier", "unknown")
        table_rows.append([
            link(row["url"], row["source"] or domain(row["url"] or "") or "Unknown"),
            dash(domain(row["url"] or "")),
            f'<span class="tier-{esc(tier)}">{esc(tier.capitalize())}</span>',
            esc(cred.get("score", "—")),
            dash(nice_date(row["date"]) if row["date"] else None),
            esc(row["records"]),
            f'<span class="muted">{esc(short(row["labels"], 40))}</span>',
        ])
    st.markdown('<div class="table-note">Tier: primary filings and market data, reputable outlets, other sites. '
                "Score combines tier, freshness, and extraction confidence.</div>", unsafe_allow_html=True)
    table([("Source", ""), ("Domain", "nowrap"), ("Tier", "nowrap"), ("Score", "num"), ("Date", "nowrap"),
           ("Records", "num"), ("Cited as", "")], table_rows)

    disagreements = find_disagreements(evidence)
    st.markdown(f'<div class="section-label">Where sources disagree · {len(disagreements)}</div>',
                unsafe_allow_html=True)
    if not disagreements:
        st.caption("No conflicting numbers or contradicting claims were detected.")
        return
    items = []
    for d in disagreements:
        claims = []
        for cid in d["ids"]:
            index = _evidence_index(cid, evidence)
            if index is None:
                continue
            record = evidence[index]
            claims.append(f"<li>{esc(cid)} · {esc(record.get('claim'))} "
                          f'<span class="muted">({esc(domain(record.get("url") or ""))})</span></li>')
        items.append(f"<li><b>{esc(d.get('topic'))}</b> — {esc(d.get('explanation'))}<ul>{''.join(claims)}</ul></li>")
    st.markdown(f'<ul class="plain-list">{"".join(items)}</ul>', unsafe_allow_html=True)


def render_evidence(evidence: list, verification: dict) -> None:
    rows = evidence_rows(evidence)
    if not rows:
        st.caption("No evidence was recorded for this report.")
        return
    with st.container(horizontal=True):
        search = st.text_input("Search", key="evidence_search", placeholder="Claims, passages, sources")
        picked_conf = st.multiselect("Confidence", sorted({r["confidence"] or "unrated" for r in rows}),
                                     key="evidence_conf")
        picked_type = st.multiselect("Source type", sorted({r["type"] or "unknown" for r in rows}),
                                     key="evidence_type")
        sort = st.selectbox("Sort", ["Evidence ID", "Source", "Date (newest)"], key="evidence_sort")

    needle = search.strip().lower()
    shown = [
        r for r in rows
        if (not needle or needle in f"{r['claim']} {r['evidence']} {r['source']}".lower())
        and (not picked_conf or (r["confidence"] or "unrated") in picked_conf)
        and (not picked_type or (r["type"] or "unknown") in picked_type)
    ]
    if sort == "Source":
        shown.sort(key=lambda r: str(r["source"] or "").lower())
    elif sort == "Date (newest)":
        shown.sort(key=lambda r: str(r["date"] or ""), reverse=True)

    pages = max(1, (len(shown) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = 1
    if pages > 1:
        page = int(st.number_input("Page", min_value=1, max_value=pages, value=1, step=1, key="evidence_page"))
    chunk = shown[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]
    count = (f"{len(rows)} evidence records" if len(shown) == len(rows)
             else f"{len(shown)} of {len(rows)} evidence records")
    if pages > 1:
        count += f" · page {page} of {pages}"
    st.markdown(f'<div class="table-note">{esc(count)}</div>', unsafe_allow_html=True)
    table(
        [("ID", "id"), ("Claim", "claim"), ("Source", ""), ("Confidence", "nowrap"), ("Date", "nowrap")],
        [[esc(r["id"]), esc(r["claim"]), link(r["url"], r["source"] or domain(r["url"] or "") or "Source"),
          dash(r["confidence"]), dash(nice_date(r["date"]) if r["date"] else None)] for r in chunk],
    )
    if shown:
        render_inspector(evidence, verification, [r["id"] for r in shown], key="evidence_inspect",
                         label="Inspect evidence")


_ISSUE_LABEL = {"missing_section": "Section not generated"}


def render_quality(run: dict, result: dict, verification: dict, decision: dict) -> None:
    if not verification:
        st.caption("This saved report has no verification record (it was created before verification existed).")
        return
    initial = verification.get("initial_issue_count", verification.get("issue_count", 0))
    remaining = verification.get("issue_count", 0)
    st.markdown('<div class="section-label">Citation check</div>', unsafe_allow_html=True)
    lines = [f"Status: {verification.get('overall_status', '—')}",
             f"Issues fixed by revision: {max(initial - remaining, 0)} of {initial}"]
    if decision.get("reasons"):
        lines.append("Approval blocked: " + "; ".join(decision["reasons"]))
    for item in verification.get("withheld") or []:
        lines.append(f"Withheld section: {item['title']} ({len(item.get('issues') or [])} unverifiable claims)")
    st.markdown('<ul class="plain-list">' + "".join(f"<li>{esc(l)}</li>" for l in lines) + "</ul>",
                unsafe_allow_html=True)

    issues = verification.get("issues") or []
    st.markdown(f'<div class="section-label">Open issues · {len(issues)}</div>', unsafe_allow_html=True)
    if issues:
        table([("Section", ""), ("Type", "nowrap"), ("Evidence", "id"), ("Explanation", "")],
              [[esc(i.get("section", "—")), esc(_ISSUE_LABEL.get(i.get("type"), i.get("type", "issue"))),
                dash(i.get("evidence_id")),
                esc(i.get("explanation", ""))] for i in issues])
    else:
        st.caption("No open citation issues.")

    revisions = verification.get("revisions") or []
    if revisions:
        st.markdown('<div class="section-label">Revision history</div>', unsafe_allow_html=True)
        table([("Round", "num"), ("Rewrote", ""), ("Re-checked", ""), ("Issues", "num")],
              [[esc(r["round"]), esc(", ".join(r.get("revised_sections") or []) or "—"),
                esc(", ".join(r.get("reverified_sections") or []) or "—"),
                esc(f"{r['issues_before']} → {r['issues_after']}")] for r in revisions])

    coverage = result.get("coverage") or []
    if coverage:
        gaps = coverage_gaps(coverage)
        st.markdown('<div class="section-label">Research coverage'
                    + (f" · {len(gaps)} tasks without evidence" if gaps else "") + "</div>", unsafe_allow_html=True)
        if gaps:
            st.markdown('<ul class="plain-list">' + "".join(f"<li>{esc(describe_gap(g))}</li>" for g in gaps)
                        + "</ul>", unsafe_allow_html=True)
        table([("Task", ""), ("Type", "nowrap"), ("Sources", "num"), ("Kept", "num"),
               ("Ungrounded", "num"), ("Malformed", "num"), ("Tool errors", "num")],
              [[esc(e["task"]), esc(e["source_type"]), esc(e["sources_attempted"]), esc(e["records"]),
                esc(e["ungrounded_dropped"]), esc(e.get("malformed_dropped", 0)), esc(len(e["tool_errors"]))]
               for e in coverage])

    if run.get("log"):
        st.markdown('<div class="section-label">Run log</div>', unsafe_allow_html=True)
        st.markdown('<ul class="plain-list">' + "".join(f"<li>{esc(l)}</li>" for l in run["log"]) + "</ul>",
                    unsafe_allow_html=True)

    with st.expander("Raw verification data"):
        if result.get("report"):
            st.json(citation_check(result))
        st.json(verification)


def render_cost(run: dict) -> None:
    metrics = run.get("metrics") or {}
    stages = metrics.get("stages") or []
    if not stages:
        st.caption("No cost data was recorded for this report. Runs from this version onward are metered.")
        return
    try:
        from research_agent.llm import estimate_cost_usd
        settings = _settings()
        prices = {"input_price": getattr(settings, "llm_input_price_per_m", None),
                  "output_price": getattr(settings, "llm_output_price_per_m", None)}
    except ImportError:
        estimate_cost_usd, prices = None, {}

    def cost(s: dict) -> float:
        return estimate_cost_usd(s, **prices) if estimate_cost_usd and "prompt_tokens" in s else 0.0

    total = {k: sum(s.get(k, 0) or 0 for s in stages)
             for k in ("seconds", "llm_calls", "prompt_tokens", "completion_tokens", "tool_calls", "tool_errors")}
    total_cost = sum(cost(s) for s in stages)
    st.markdown(
        f'<div class="report-meta"><span>{total["seconds"]:.0f}s total</span><span>{total["llm_calls"]} model calls</span>'
        f'<span>{total["prompt_tokens"] + total["completion_tokens"]:,} tokens</span>'
        f'<span>{total["tool_calls"]} tool calls</span><span>est. ${total_cost:.4f}</span></div>',
        unsafe_allow_html=True,
    )
    rows = [[esc(s["stage"]), esc(f"{s.get('seconds', 0):.1f}s"), esc(s.get("llm_calls", "—")),
             esc(f"{(s.get('prompt_tokens', 0) or 0):,}"), esc(f"{(s.get('completion_tokens', 0) or 0):,}"),
             esc(s.get("tool_calls", "—")), esc(s.get("tool_errors", "—")), esc(f"${cost(s):.4f}")]
            for s in stages]
    table([("Stage", ""), ("Time", "num"), ("Model calls", "num"), ("Input tokens", "num"),
           ("Output tokens", "num"), ("Tool calls", "num"), ("Tool errors", "num"), ("Est. cost", "num")], rows)
    st.caption("Cost is estimated from token counts at list prices (set LLM_INPUT_PRICE_PER_M / "
               "LLM_OUTPUT_PRICE_PER_M to override). Search and data API fees are not included.")


def render_compare(result: dict) -> None:
    store = _services().store
    report_id = result.get("report_id")
    if not report_id:
        st.caption("Only saved reports can be compared.")
        return
    others = [r for r in store.list_reports(limit=50) if r["id"] != report_id]
    if not others:
        st.caption("Save another report to compare against.")
        return
    question = str(result.get("question", "")).strip().lower()
    same = [r for r in others if r["question"].strip().lower() == question]
    ordered = same + [r for r in others if r not in same]
    choice = st.selectbox(
        "Compare with", ordered, index=None, key="compare_with", placeholder="Choose a saved report",
        format_func=lambda r: f"#{r['id']} · {nice_date(r['created_at'])} · {short(r['question'], 60)}",
    )
    if not choice:
        if same:
            st.caption(f"{len(same)} earlier runs of this same question are listed first.")
        return
    old, new = store.get_report(choice["id"]), store.get_report(report_id)
    if not old or not new:
        st.caption("One of these reports could not be loaded.")
        return
    diff = compare_reports(old, new)
    st.markdown(
        f'<div class="report-meta"><span>#{esc(old["id"])} {esc(diff["status"]["old"])} → '
        f'#{esc(new["id"])} {esc(diff["status"]["new"])}</span>'
        f'<span>{len(diff["added"])} findings added</span><span>{len(diff["removed"])} removed</span>'
        f'<span>{len(diff["changed"])} changed</span><span>{diff["unchanged_count"]} unchanged</span></div>',
        unsafe_allow_html=True,
    )

    def claim_of(item) -> str:
        return item.get("claim", "") if isinstance(item, dict) else str(item)

    for title, items, cls in (("Added findings", diff["added"], "diff-added"),
                              ("Removed findings", diff["removed"], "diff-removed")):
        st.markdown(f'<div class="section-label">{esc(title)} · {len(items)}</div>', unsafe_allow_html=True)
        if items:
            st.markdown('<ul class="plain-list">' + "".join(
                f'<li class="{cls}">{esc(claim_of(i))}</li>' for i in items[:30]) + "</ul>",
                unsafe_allow_html=True)
        else:
            st.caption("None.")
    if diff["changed"]:
        st.markdown(f'<div class="section-label">Changed findings · {len(diff["changed"])}</div>',
                    unsafe_allow_html=True)
        table([("Before", ""), ("After", "")],
              [[esc(c.get("old_claim")), esc(c.get("new_claim"))] for c in diff["changed"][:30]])
    if diff.get("sections_changed"):
        st.caption("Sections whose text changed: " + ", ".join(diff["sections_changed"]))
    if diff["sources_added"] or diff["sources_removed"]:
        st.caption(f"Sources added: {len(diff['sources_added'])} · removed: {len(diff['sources_removed'])}")


# ---------------- Page ----------------
def main() -> None:
    st.set_page_config(page_title=APP_NAME, page_icon=":material/menu_book:", layout="wide")
    apply_styles()
    render_masthead()

    try:
        _services()
    except MissingSettingsError as error:
        st.error(str(error))
        st.stop()

    if not st.session_state.get("_stale_checked"):
        store = _services().store
        if hasattr(store, "mark_stale_pending"):
            store.mark_stale_pending()
        st.session_state["_stale_checked"] = True

    report_open = bool(st.session_state.get(RUN))
    render_sidebar(show_globe=report_open)
    if report_open:
        with st.expander("New research", expanded=False):
            question = render_composer()
        render_job_panel()  # live progress while you keep reading this report
        render_run(question)
    else:
        left, right = st.columns([0.62, 0.38], gap="large", vertical_alignment="center")
        with right, st.container(key="hero-globe"):
            hero = st.empty()
            active, progress = job_globe_state(0.0)
            render_globe(hero, active=active, progress=progress, height=340)
        with left:
            st.markdown('<h1 class="page-heading">New research</h1>'
                        '<p class="page-lede">Ask a market question. Every claim in the report is tied to a '
                        "quoted source passage and citation-checked before you can download it.</p>",
                        unsafe_allow_html=True)
            render_composer()
        render_job_panel()  # full width, below the hero


if __name__ == "__main__":
    main()
