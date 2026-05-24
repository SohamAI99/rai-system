"""
frontend/app.py — AI Research Assistant Streamlit frontend.
Communicates with FastAPI backend at BACKEND_URL (default: http://localhost:8000).

Screens (routed via st.session_state['screen']):
  'home'       → Topic / PDF input form
  'processing' → Agent status stepper with auto-polling
  'report'     → Rendered markdown report + sidebar metadata
  'error'      → Error state with retry / new research actions
"""
import time
import os
import httpx
import streamlit as st

# ── Constants ──────────────────────────────────────────────────────────────────
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
POLLING_INTERVAL = 3        # seconds between status polls
MAX_POLL_ATTEMPTS = 40      # 40 × 3s = 120 seconds max wait

# ── Page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*='css'] {
    font-family: 'Inter', sans-serif;
    background-color: #F8FAFC;
    color: #1A1A1A;
}

/* ── Hide Streamlit chrome ────────────────────────────────────────────────── */
#MainMenu  { visibility: hidden; }
footer     { visibility: hidden; }
header     { visibility: hidden; }

/* ── Layout ───────────────────────────────────────────────────────────────── */
.main .block-container {
    max-width: 1100px;
    padding: 2rem 2rem;
}

/* ── Header bar ───────────────────────────────────────────────────────────── */
.rai-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 1rem 0;
    border-bottom: 2px solid #E2E8F0;
    margin-bottom: 2rem;
}
.rai-logo {
    font-size: 1.5rem;
    font-weight: 700;
    color: #1F4E79;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.rai-nav a {
    color: #64748B;
    text-decoration: none;
    font-size: 0.875rem;
    font-weight: 500;
}
.rai-nav a:hover { color: #1F4E79; }

/* ── Hero section ─────────────────────────────────────────────────────────── */
.rai-hero {
    text-align: center;
    padding: 2rem 0 2.5rem;
}
.rai-hero h1 {
    font-size: 2.5rem;
    font-weight: 700;
    color: #1F4E79;
    margin-bottom: 0.75rem;
    line-height: 1.2;
}
.rai-hero p {
    font-size: 1.125rem;
    color: #64748B;
    max-width: 600px;
    margin: 0 auto;
}

/* ── Cards ────────────────────────────────────────────────────────────────── */
.rai-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 2rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05), 0 1px 2px rgba(0,0,0,0.04);
    margin-bottom: 1.5rem;
}

/* ── Sample query chips ───────────────────────────────────────────────────── */
.sample-query {
    display: inline-block;
    background: #E8F4FD;
    color: #2E75B6;
    padding: 0.4rem 0.875rem;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 500;
    margin: 0.25rem;
    cursor: pointer;
    border: 1px solid #BFDBFE;
    transition: all 0.2s;
}
.sample-query:hover {
    background: #2E75B6;
    color: white;
}

/* ── Agent stepper ────────────────────────────────────────────────────────── */
.step-item {
    display: flex;
    align-items: flex-start;
    gap: 1rem;
    padding: 1rem 0;
    border-bottom: 1px solid #F1F5F9;
}
.step-item:last-child { border-bottom: none; }

.step-icon {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1rem;
    flex-shrink: 0;
    font-weight: 600;
    line-height: 1;
}
.step-queued .step-icon {
    background: #F1F5F9;
    color: #94A3B8;
    border: 2px solid #E2E8F0;
}
.step-running .step-icon {
    background: #EFF6FF;
    color: #2E75B6;
    border: 2px solid #BFDBFE;
}
.step-done .step-icon {
    background: #DCFCE7;
    color: #16A34A;
    border: 2px solid #86EFAC;
}
.step-failed .step-icon {
    background: #FEE2E2;
    color: #DC2626;
    border: 2px solid #FCA5A5;
}
.step-label   { font-weight: 600; color: #1A1A1A; font-size: 0.95rem; }
.step-sublabel { font-size: 0.8rem; color: #64748B; margin-top: 0.15rem; }
.step-status  { font-size: 0.8rem; margin-top: 0.25rem; }

/* ── Badges ───────────────────────────────────────────────────────────────── */
.badge-cached {
    display: inline-block;
    background: #DCFCE7;
    color: #16A34A;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    border: 1px solid #86EFAC;
}
.badge-source {
    display: inline-block;
    background: #E8F4FD;
    color: #2E75B6;
    padding: 0.15rem 0.5rem;
    border-radius: 10px;
    font-size: 0.7rem;
    font-weight: 500;
    margin-left: 0.3rem;
    vertical-align: middle;
}

/* ── Primary button override ──────────────────────────────────────────────── */
.stButton > button[kind="primary"] {
    background-color: #1F4E79 !important;
    color: white !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    border: none !important;
    padding: 0.6rem 1.5rem !important;
    transition: background-color 0.2s !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #2E75B6 !important;
}
.stButton > button {
    border-radius: 6px !important;
    font-weight: 500 !important;
}

/* ── Report content ───────────────────────────────────────────────────────── */
.report-wrapper {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    line-height: 1.7;
}
.report-wrapper h2 {
    font-family: 'Inter', sans-serif;
    color: #1F4E79;
    font-size: 1.25rem;
    font-weight: 600;
    border-bottom: 2px solid #E8F4FD;
    padding-bottom: 0.5rem;
    margin-top: 2rem;
}
.report-wrapper table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
}
.report-wrapper th {
    background: #1F4E79;
    color: white;
    padding: 0.5rem 0.75rem;
    text-align: left;
}
.report-wrapper td {
    padding: 0.5rem 0.75rem;
    border-bottom: 1px solid #E2E8F0;
}
.report-wrapper tr:nth-child(even) td { background: #F8FAFC; }

/* ── Query block ──────────────────────────────────────────────────────────── */
.query-block {
    background: #1E293B;
    color: #E2E8F0;
    padding: 1rem 1.25rem;
    border-radius: 8px;
    font-family: 'JetBrains Mono', 'Courier New', monospace;
    font-size: 0.875rem;
    margin-bottom: 1.5rem;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-word;
}

/* ── Progress bar ─────────────────────────────────────────────────────────── */
.time-bar-container {
    height: 4px;
    background: #E2E8F0;
    border-radius: 2px;
    margin-top: 1.5rem;
    overflow: hidden;
}
.time-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #1F4E79, #2E75B6);
    border-radius: 2px;
    transition: width 0.3s ease;
}

/* ── Feature cards (home) ─────────────────────────────────────────────────── */
.feature-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1.25rem 1rem;
    text-align: center;
    height: 100%;
}
.feature-card .icon { font-size: 1.75rem; margin-bottom: 0.5rem; }
.feature-card h4 { color: #1F4E79; font-size: 0.9rem; font-weight: 600; margin: 0.25rem 0; }
.feature-card p  { color: #64748B; font-size: 0.78rem; margin: 0; }

/* ── Divider text ─────────────────────────────────────────────────────────── */
.section-title {
    font-size: 0.75rem;
    font-weight: 600;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 1rem 0 0.5rem;
}
</style>
""",
    unsafe_allow_html=True,
)

# ── Session state initialization ───────────────────────────────────────────────
def init_session() -> None:
    """Initialize all session state keys with safe defaults."""
    defaults: dict = {
        "screen": "home",
        "job_id": None,
        "query": "",
        "report_data": None,
        "error_msg": None,
        "poll_count": 0,
        "job_start_time": None,
        "sample_query": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session()


# ── Shared: Header ─────────────────────────────────────────────────────────────
def render_header() -> None:
    st.markdown(
        """
        <div class="rai-header">
            <div class="rai-logo">🔬 RAI System</div>
            <div class="rai-nav">
                <a href="https://github.com/SohamAI99/rai-system" target="_blank">⭐ GitHub</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── API helpers ────────────────────────────────────────────────────────────────
def api_post_research(query: str, max_papers: int, sources: list[str]) -> dict:
    """Submit a research topic to the backend and return the job metadata dict."""
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            f"{BACKEND_URL}/api/v1/research",
            json={"query": query, "max_papers": max_papers, "sources": sources},
        )
        resp.raise_for_status()
        return resp.json()


def api_post_upload(
    file_bytes: bytes, filename: str, query: str | None, max_papers: int
) -> dict:
    """Upload a PDF file to the backend and return the job metadata dict."""
    with httpx.Client(timeout=60.0) as client:
        files = {"file": (filename, file_bytes, "application/pdf")}
        data: dict[str, str] = {"max_papers": str(max_papers)}
        if query:
            data["query"] = query
        resp = client.post(f"{BACKEND_URL}/api/v1/upload", files=files, data=data)
        resp.raise_for_status()
        return resp.json()


def api_get_status(job_id: str) -> dict:
    """Fetch the current processing status for a job."""
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(f"{BACKEND_URL}/api/v1/status/{job_id}")
        resp.raise_for_status()
        return resp.json()


def api_get_report(job_id: str) -> dict:
    """Fetch the completed research report for a job."""
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(f"{BACKEND_URL}/api/v1/report/{job_id}")
        resp.raise_for_status()
        return resp.json()


# ── Screen 1: Home ─────────────────────────────────────────────────────────────
SAMPLE_QUERIES: list[str] = [
    "transformer attention mechanisms in NLP",
    "diffusion models for image generation",
    "large language models reasoning and planning",
]


def render_home() -> None:
    render_header()

    # ── Hero ──────────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="rai-hero">
            <h1>Autonomous Research Intelligence</h1>
            <p>Upload a paper or enter a topic. AI agents retrieve, analyze,
               and synthesize academic research for you.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Feature pills (informational) ─────────────────────────────────────────
    f1, f2, f3, f4 = st.columns(4)
    features = [
        ("🔍", "Live Retrieval", "arXiv + Semantic Scholar"),
        ("🤖", "Multi-Agent", "LangGraph orchestration"),
        ("📊", "RAG Analysis", "GPT-4o + vector search"),
        ("⚡", "Redis Cache", "Sub-second repeat queries"),
    ]
    for col, (icon, title, desc) in zip([f1, f2, f3, f4], features):
        with col:
            st.markdown(
                f'<div class="feature-card">'
                f'<div class="icon">{icon}</div>'
                f"<h4>{title}</h4><p>{desc}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Input card (centred column) ───────────────────────────────────────────
    _, input_col, _ = st.columns([1, 3, 1])

    with input_col:
        tab_topic, tab_pdf = st.tabs(["🔍 Topic Search", "📄 Upload PDF"])

        # ── Tab 1: Topic ──────────────────────────────────────────────────────
        with tab_topic:
            default_query: str = st.session_state.get("sample_query") or ""
            query: str = st.text_area(
                "Research topic",
                value=default_query,
                placeholder="e.g. transformer attention mechanisms in NLP",
                height=110,
                label_visibility="collapsed",
                key="topic_textarea",
            )
            # Clear the one-shot sample_query flag after it has been consumed
            if st.session_state.get("sample_query"):
                st.session_state["sample_query"] = None

        # ── Tab 2: PDF ────────────────────────────────────────────────────────
        with tab_pdf:
            pdf_file = st.file_uploader(
                "Upload a research paper PDF (max 10 MB)",
                type=["pdf"],
                help="Drop a text-based PDF here. Scanned images are not supported.",
                key="pdf_uploader",
            )
            supp_query: str = st.text_input(
                "Optional topic to supplement the PDF",
                placeholder="e.g. vision transformers",
                key="supp_query_input",
            )

        st.divider()

        # ── Options row ───────────────────────────────────────────────────────
        st.markdown('<div class="section-title">Options</div>', unsafe_allow_html=True)
        opt_left, opt_right = st.columns(2)
        with opt_left:
            sources: list[str] = []
            if st.checkbox("arXiv", value=True, key="src_arxiv"):
                sources.append("arxiv")
            if st.checkbox("Semantic Scholar", value=True, key="src_ss"):
                sources.append("semantic_scholar")
            if not sources:
                sources = ["arxiv"]

        with opt_right:
            max_papers: int = st.slider(
                "Max papers to analyze",
                min_value=3,
                max_value=10,
                value=5,
                key="max_papers_slider",
            )

        # ── Submit button ─────────────────────────────────────────────────────
        submitted: bool = st.button(
            "🚀  Generate Report",
            use_container_width=True,
            type="primary",
            key="submit_btn",
        )

        if submitted:
            # Prefer PDF if uploaded, otherwise topic query
            if pdf_file is not None:
                _handle_pdf_submit(pdf_file, supp_query, max_papers)
            elif query and len(query.strip()) >= 3:
                _handle_topic_submit(query.strip(), max_papers, sources)
            else:
                st.warning(
                    "⚠️  Please enter a research topic (at least 3 characters) or upload a PDF."
                )

    # ── Sample query chips ────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    _, chip_col, _ = st.columns([1, 3, 1])
    with chip_col:
        st.markdown(
            '<div class="section-title">Try a sample query</div>',
            unsafe_allow_html=True,
        )
        chip_cols = st.columns(len(SAMPLE_QUERIES))
        for i, sq in enumerate(SAMPLE_QUERIES):
            with chip_cols[i]:
                if st.button(
                    sq,
                    key=f"sample_btn_{i}",
                    use_container_width=True,
                    help=f"Pre-fill the query box with: {sq}",
                ):
                    st.session_state["sample_query"] = sq
                    st.rerun()


def _handle_pdf_submit(pdf_file, supp_query: str, max_papers: int) -> None:
    """Handle PDF upload submission."""
    try:
        with st.spinner("Uploading and indexing PDF…"):
            result = api_post_upload(
                pdf_file.read(),
                pdf_file.name,
                supp_query.strip() or None,
                max_papers,
            )
        st.session_state["job_id"] = result["job_id"]
        st.session_state["query"] = f"PDF: {pdf_file.name}"
        st.session_state["job_start_time"] = time.time()
        st.session_state["poll_count"] = 0
        st.session_state["screen"] = "processing"
        st.rerun()
    except httpx.HTTPStatusError as exc:
        st.error(
            f"❌ Upload failed (HTTP {exc.response.status_code}): "
            f"{exc.response.text[:200]}"
        )
    except Exception as exc:
        st.error(f"❌ Upload failed: {exc}")


def _handle_topic_submit(query: str, max_papers: int, sources: list[str]) -> None:
    """Handle topic search submission."""
    try:
        with st.spinner("Starting research pipeline…"):
            result = api_post_research(query, max_papers, sources)
        st.session_state["job_id"] = result["job_id"]
        st.session_state["query"] = query
        st.session_state["job_start_time"] = time.time()
        st.session_state["poll_count"] = 0
        st.session_state["screen"] = "processing"
        st.rerun()
    except httpx.ConnectError:
        st.error(
            "❌ Cannot connect to the backend API. "
            "Make sure it is running at "
            f"`{BACKEND_URL}` (`uvicorn app.main:app --reload`)."
        )
    except httpx.HTTPStatusError as exc:
        st.error(
            f"❌ API error (HTTP {exc.response.status_code}): "
            f"{exc.response.text[:200]}"
        )
    except Exception as exc:
        st.error(f"❌ Unexpected error: {exc}")


# ── Screen 2: Processing ───────────────────────────────────────────────────────
# Maps backend status strings → which step index (0-based) is currently active.
# -1 = nothing started yet, 3 = all done
_STATUS_TO_STEP: dict[str, int] = {
    "queued": -1,
    "retrieving": 0,
    "analysing": 1,
    "generating": 2,
    "completed": 3,
    "failed": -2,
}

_STEPS: list[tuple[str, str]] = [
    ("Retrieval Agent", "Searching arXiv + Semantic Scholar…"),
    ("Analysis Agent", "Extracting methodology and findings with GPT-4o…"),
    ("Report Agent", "Generating structured 7-section markdown report…"),
]


def render_processing() -> None:
    render_header()

    job_id: str = st.session_state["job_id"]
    query: str = st.session_state.get("query", "")
    poll_count: int = st.session_state.get("poll_count", 0)
    start_time: float = st.session_state.get("job_start_time") or time.time()
    elapsed: float = time.time() - start_time

    st.markdown("## ⏳  Processing Your Research Request")
    st.markdown(
        f'<div class="query-block">🔍  {query}</div>', unsafe_allow_html=True
    )

    # ── Timeout guard ─────────────────────────────────────────────────────────
    if poll_count >= MAX_POLL_ATTEMPTS:
        st.session_state["error_msg"] = (
            "Request timed out after 120 seconds. "
            "The pipeline may still be running — try refreshing the page."
        )
        st.session_state["screen"] = "error"
        st.rerun()
        return

    # ── Poll backend ──────────────────────────────────────────────────────────
    current_status = "queued"
    error_msg: str | None = None
    try:
        status_data = api_get_status(job_id)
        current_status = status_data.get("status", "queued")
        error_msg = status_data.get("error")
    except Exception as exc:
        st.warning(f"⚠️  Status check failed: {exc}. Retrying…")

    # ── Handle terminal states ─────────────────────────────────────────────────
    if current_status == "completed":
        try:
            report_data = api_get_report(job_id)
            st.session_state["report_data"] = report_data
            st.session_state["screen"] = "report"
            st.rerun()
            return
        except Exception as exc:
            st.error(f"❌  Could not fetch completed report: {exc}")

    if current_status == "failed":
        st.session_state["error_msg"] = (
            error_msg or "The research pipeline encountered an error."
        )
        st.session_state["screen"] = "error"
        st.rerun()
        return

    # ── Determine active step ─────────────────────────────────────────────────
    active_idx: int = _STATUS_TO_STEP.get(current_status, -1)

    # ── Render stepper ────────────────────────────────────────────────────────
    stepper_html = ""
    for i, (label, sublabel) in enumerate(_STEPS):
        if i < active_idx:
            state_cls = "step-done"
            icon_html = "✓"
            status_html = '<span style="color:#16A34A;font-weight:500">✓ Completed</span>'
        elif i == active_idx:
            state_cls = "step-running"
            icon_html = "⟳"
            status_html = (
                f'<span style="color:#2E75B6;font-weight:500">'
                f"⟳ Running… ({int(elapsed)}s elapsed)</span>"
            )
        else:
            state_cls = "step-queued"
            icon_html = str(i + 1)
            status_html = '<span style="color:#94A3B8">Queued</span>'

        stepper_html += f"""
        <div class="step-item {state_cls}">
            <div class="step-icon">{icon_html}</div>
            <div>
                <div class="step-label">{label}</div>
                <div class="step-sublabel">{sublabel}</div>
                <div class="step-status">{status_html}</div>
            </div>
        </div>
        """

    # Progress bar
    if active_idx < 0:
        progress_pct = 5
    elif active_idx >= 3:
        progress_pct = 100
    else:
        progress_pct = int((active_idx + 0.5) / len(_STEPS) * 100)

    stepper_html += f"""
    <div class="time-bar-container">
        <div class="time-bar-fill" style="width:{progress_pct}%;"></div>
    </div>
    <p style="text-align:center;color:#64748B;font-size:0.8rem;margin-top:0.5rem;">
        Estimated time: ~60 seconds &nbsp;|&nbsp; Elapsed: {int(elapsed)}s
    </p>
    """

    st.markdown(stepper_html, unsafe_allow_html=True)

    # ── Cancel button ─────────────────────────────────────────────────────────
    if st.button("✕  Cancel / Start New Research", key="cancel_btn"):
        _reset_to_home()

    # ── Auto-poll ─────────────────────────────────────────────────────────────
    st.session_state["poll_count"] = poll_count + 1
    time.sleep(POLLING_INTERVAL)
    st.rerun()


# ── Screen 3: Report ───────────────────────────────────────────────────────────
def render_report() -> None:
    render_header()

    report_data: dict = st.session_state.get("report_data") or {}
    report_md: str = report_data.get("report", "")
    sources: list[dict] = report_data.get("sources", [])
    token_usage: int = report_data.get("token_usage", 0)
    latency_ms: int = report_data.get("latency_ms", 0)
    cached: bool = report_data.get("cached", False)
    query: str = st.session_state.get("query", "")

    sidebar_col, report_col = st.columns([3, 7])

    # ── Left sidebar: metadata ────────────────────────────────────────────────
    with sidebar_col:
        st.markdown("### 📊 Report Details")

        if cached:
            st.markdown(
                '<span class="badge-cached">⚡ Cached Result</span>',
                unsafe_allow_html=True,
            )
            st.markdown("")  # spacing

        st.markdown(f"**Query**")
        st.markdown(f"_{query}_")
        st.markdown("")

        meta_cols = st.columns(2)
        with meta_cols[0]:
            st.metric("Papers", len(sources))
            st.metric("Tokens", f"{token_usage:,}")
        with meta_cols[1]:
            st.metric("Time", f"{latency_ms / 1000:.1f}s")

        st.divider()

        # Source list
        if sources:
            st.markdown("**📚 Sources**")
            for src in sources[:10]:
                src_name = src.get("source", "")
                title = src.get("title", "Unknown Title")
                display_title = title[:45] + "…" if len(title) > 45 else title
                url = src.get("url", "#")
                badge_html = (
                    f'<span class="badge-source">{src_name}</span>'
                    if src_name
                    else ""
                )
                st.markdown(
                    f"- [{display_title}]({url}) {badge_html}",
                    unsafe_allow_html=True,
                )

        st.divider()

        # Download
        st.download_button(
            label="⬇  Download Report (.md)",
            data=report_md,
            file_name="research_report.md",
            mime="text/markdown",
            use_container_width=True,
            key="download_btn",
        )

        # Copy-friendly expander with raw markdown
        with st.expander("📋 Raw Markdown"):
            st.code(report_md, language="markdown")

        st.markdown("")
        if st.button("🔄  New Research", use_container_width=True, key="new_research_btn"):
            _reset_to_home()

    # ── Right column: rendered report ─────────────────────────────────────────
    with report_col:
        st.markdown("### 📝 Research Report")

        if report_md:
            # Wrap in styled div for nicer typography
            st.markdown(
                '<div class="report-wrapper">', unsafe_allow_html=True
            )
            st.markdown(report_md)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.warning("⚠️  The report content is empty. The pipeline may have encountered an issue.")
            if st.button("← Back", key="back_btn"):
                _reset_to_home()


# ── Screen 4: Error ────────────────────────────────────────────────────────────
def render_error() -> None:
    render_header()

    error_msg: str = (
        st.session_state.get("error_msg") or "An unknown error occurred."
    )

    st.markdown("## ❌  Something Went Wrong")
    st.error(f"**Error:** {error_msg}")

    st.markdown(
        """
**What to try:**
- Use broader or more specific search terms
- Check that the backend API is running: `uvicorn app.main:app --reload --port 8000`
- For PDFs, ensure the file is text-based (not a scanned image)
- Check your `.env` file for a valid `OPENAI_API_KEY`
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        # Only show "Try Again" if there is a job to retry
        if st.session_state.get("job_id"):
            if st.button("🔄  Try Again", use_container_width=True, key="retry_btn"):
                st.session_state["screen"] = "processing"
                st.session_state["poll_count"] = 0
                st.rerun()
    with col2:
        if st.button("🏠  New Research", use_container_width=True, key="home_btn"):
            _reset_to_home()


# ── Shared helpers ─────────────────────────────────────────────────────────────
def _reset_to_home() -> None:
    """Clear job state and navigate back to the home screen."""
    for key in ("job_id", "query", "report_data", "error_msg"):
        st.session_state[key] = None
    st.session_state["poll_count"] = 0
    st.session_state["screen"] = "home"
    st.rerun()


# ── Router ─────────────────────────────────────────────────────────────────────
_SCREEN = st.session_state.get("screen", "home")

if _SCREEN == "home":
    render_home()
elif _SCREEN == "processing":
    render_processing()
elif _SCREEN == "report":
    render_report()
elif _SCREEN == "error":
    render_error()
else:
    # Fallback — should never happen
    render_home()
