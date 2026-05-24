"""
app/agents/report_agent.py — Report generation node.
Generates structured 7-section markdown report using GPT-4o.
Falls back to Claude 3.5 Sonnet if GPT-4o fails.
"""
import time

import anthropic
from openai import AsyncOpenAI

from app.agents.state import AgentState
from app.config import settings
from app.services.cache_service import cache_service
from app.utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_SECTIONS = [
    "## Executive Summary",
    "## Papers Retrieved",
    "## Methodology Analysis",
    "## Key Findings",
    "## Research Gaps and Open Problems",
    "## Suggested Next Steps",
    "## Citations",
]

_REPORT_SYSTEM_PROMPT = (
    "You are a professional academic research writer. Generate comprehensive, "
    "well-structured research reports in markdown format."
)


def _build_report_prompt(state: AgentState) -> str:
    """Construct the full report generation prompt from pipeline state."""
    analysis = state.get("analysis")
    papers = state.get("retrieved_papers", [])
    query = state["query"]

    # Markdown table of top 10 papers
    papers_table = (
        "| Title | Authors | Year | Source |\n"
        "|-------|---------|------|--------|\n"
    )
    for p in papers[:10]:
        authors = ", ".join(p.authors[:2])
        if len(p.authors) > 2:
            authors += " et al."
        papers_table += (
            f"| [{p.title[:50]}]({p.url}) | {authors} | {p.year} | {p.source} |\n"
        )

    analysis_text = ""
    if analysis:
        findings_str = "\n".join(f"- {f}" for f in analysis.key_findings)
        limitations_str = "\n".join(f"- {l}" for l in analysis.limitations)
        gaps_str = "\n".join(f"- {g}" for g in analysis.research_gaps)
        benchmarks_str = ", ".join(analysis.benchmarks)
        analysis_text = (
            f"\nMethodology: {analysis.methodology}\n"
            f"Key Findings:\n{findings_str}\n"
            f"Limitations:\n{limitations_str}\n"
            f"Research Gaps:\n{gaps_str}\n"
            f"Benchmarks: {benchmarks_str}"
        )

    citations = "\n".join(
        f"{i + 1}. {p.title} — {', '.join(p.authors[:2])} ({p.year}) "
        f"— [{p.url}]({p.url})"
        for i, p in enumerate(papers[:10])
    )

    return f"""Generate a comprehensive research report for the query: "{query}"

Papers found:
{papers_table}

Analysis results:
{analysis_text}

Write a professional markdown research report with EXACTLY these 7 section headers \
(use these exact strings):

## Executive Summary
(2-3 paragraph summary of the research area and key findings)

## Papers Retrieved
(Use the table above, enhanced with brief descriptions)

## Methodology Analysis
(Detailed methodology breakdown from the analysis)

## Key Findings
(Bullet-pointed findings, 5-8 points)

## Research Gaps and Open Problems
(Current limitations and future research opportunities)

## Suggested Next Steps
(Actionable recommendations for a researcher in this area)

## Citations
{citations}

Write in formal academic tone. Be specific and technical. All 7 sections are REQUIRED."""


async def report_node(state: AgentState) -> AgentState:
    """
    LangGraph node: generate the final markdown research report.

    Tries GPT-4o first, falls back to Claude 3.5 Sonnet.
    Stores the completed report in Redis (per-job and per-query cache).
    """
    job_id = state["job_id"]

    try:
        await cache_service.set_job_status(job_id, "generating", "Report Agent")
        logger.info("[%s] Report agent starting.", job_id)

        prompt = _build_report_prompt(state)
        report_content: str | None = None

        # ── Try GPT-4o ──────────────────────────────────────────────────────
        try:
            client = AsyncOpenAI(api_key=settings.openai_api_key)
            resp = await client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": _REPORT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=4000,
                temperature=0.4,
            )
            report_content = resp.choices[0].message.content
            if resp.usage:
                state["metadata"]["token_usage"] = (
                    state["metadata"].get("token_usage", 0) + resp.usage.total_tokens
                )
        except Exception as gpt_exc:
            logger.warning(
                "[%s] GPT-4o report failed: %s. Trying Claude.", job_id, gpt_exc
            )
            try:
                cl_client = anthropic.AsyncAnthropic(
                    api_key=settings.anthropic_api_key
                )
                msg = await cl_client.messages.create(
                    model="claude-3-5-sonnet-20241022",
                    max_tokens=4000,
                    messages=[{"role": "user", "content": prompt}],
                )
                report_content = msg.content[0].text
            except Exception as claude_exc:
                state["error"] = (
                    f"Report generation failed: {str(claude_exc)}"
                )
                await cache_service.set_job_status(job_id, "failed", "")
                return state

        # ── Validate required sections ──────────────────────────────────────
        missing = [s for s in REQUIRED_SECTIONS if s not in (report_content or "")]
        if missing:
            logger.warning("[%s] Report missing sections: %s", job_id, missing)

        state["report"] = report_content

        # ── Persist to Redis ────────────────────────────────────────────────
        elapsed_ms = int(
            (time.time() - state.get("start_time", time.time())) * 1000
        )
        state["metadata"]["latency_ms"] = elapsed_ms

        report_data = {
            "job_id": job_id,
            "status": "completed",
            "report": report_content,
            "sources": state["metadata"].get("sources", []),
            "token_usage": state["metadata"].get("token_usage", 0),
            "latency_ms": elapsed_ms,
            "cached": False,
        }
        await cache_service.set_job_report(job_id, report_data)
        await cache_service.set_cached_query(state["query"], report_data)
        await cache_service.set_job_status(job_id, "completed", "")

        logger.info("[%s] Report complete. Latency: %d ms", job_id, elapsed_ms)
        return state

    except Exception as exc:
        logger.error(
            "[%s] Report node error: %s", job_id, exc, exc_info=True
        )
        state["error"] = f"Report generation failed: {str(exc)}"
        await cache_service.set_job_status(job_id, "failed", "")
        return state
