"""
app/agents/analysis_agent.py — GPT-4o analysis node.
Extracts methodology, findings, limitations, gaps, benchmarks.
Falls back to Claude if GPT-4o fails.
"""
import asyncio
import json
from typing import List, Tuple

import anthropic
from openai import AsyncOpenAI

from app.agents.state import AgentState
from app.config import settings
from app.models import AnalysisOutput, VectorResult
from app.services.cache_service import cache_service
from app.utils.logger import get_logger

logger = get_logger(__name__)

ANALYSIS_SYSTEM_PROMPT = (
    "You are an expert academic research analyst. Analyze the provided research "
    "papers and extract structured information. Respond ONLY with valid JSON "
    "matching the exact schema provided."
)


def _build_context(results: List[VectorResult]) -> str:
    """Build a condensed context string from the top 3 vector results."""
    parts = []
    for i, r in enumerate(results[:3], 1):
        parts.append(
            f"Paper {i}: {r.title} ({r.year})\nAbstract: {r.chunk_text[:1500]}"
        )
    return "\n\n---\n\n".join(parts)


def _build_analysis_prompt(query: str, context: str) -> str:
    return f"""Research query: "{query}"

Papers to analyze:
{context}

Extract and return ONLY this JSON structure (no markdown, no explanation):
{{
  "methodology": "Detailed description of techniques, architectures, and approaches used across these papers",
  "key_findings": ["Finding 1", "Finding 2", "Finding 3"],
  "limitations": ["Limitation 1", "Limitation 2"],
  "research_gaps": ["Gap 1", "Gap 2"],
  "benchmarks": ["Dataset or metric 1", "Dataset or metric 2"],
  "confidence_score": 0.85
}}"""


async def _call_gpt4o(prompt: str) -> Tuple[str, int]:
    """Call GPT-4o and return (content, total_tokens)."""
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    resp = await client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        max_tokens=2000,
        temperature=0.3,
    )
    usage = resp.usage.total_tokens if resp.usage else 0
    return resp.choices[0].message.content, usage


async def _call_claude(prompt: str) -> Tuple[str, int]:
    """Call Claude 3.5 Sonnet as fallback and return (content, 0)."""
    client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    msg = await client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=2000,
        system=ANALYSIS_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text, 0


async def analysis_node(state: AgentState) -> AgentState:
    """
    LangGraph node: analyze retrieved papers with GPT-4o (Claude fallback).

    Populates state['analysis'] with an AnalysisOutput containing:
    methodology, key_findings, limitations, research_gaps, benchmarks,
    confidence_score.
    """
    job_id = state["job_id"]

    try:
        await cache_service.set_job_status(job_id, "analysing", "Analysis Agent")
        logger.info("[%s] Analysis agent starting.", job_id)

        vector_results = state.get("vector_results", [])
        if not vector_results:
            # Fallback: construct VectorResults from raw PaperChunks
            papers = state.get("retrieved_papers", [])
            vector_results = [
                VectorResult(
                    paper_id=p.paper_id,
                    title=p.title,
                    score=1.0,
                    abstract=p.abstract,
                    chunk_text=p.chunk_text,
                    chunk_index=p.chunk_index,
                    source=p.source,
                    url=p.url,
                    year=p.year,
                    citation_count=p.citation_count,
                )
                for p in papers
            ]

        context = _build_context(vector_results)
        prompt = _build_analysis_prompt(state["query"], context)
        content: str = ""
        token_usage: int = 0

        # Try GPT-4o first, then Claude
        try:
            content, token_usage = await _call_gpt4o(prompt)
            logger.info("[%s] GPT-4o analysis succeeded.", job_id)
        except Exception as gpt_exc:
            logger.warning(
                "[%s] GPT-4o failed: %s. Trying Claude.", job_id, gpt_exc
            )
            await asyncio.sleep(5)
            try:
                content, token_usage = await _call_claude(prompt)
                logger.info("[%s] Claude fallback succeeded.", job_id)
            except Exception as claude_exc:
                logger.error(
                    "[%s] Both LLMs failed. GPT: %s  Claude: %s",
                    job_id,
                    gpt_exc,
                    claude_exc,
                )
                state["error"] = f"Analysis failed: {str(claude_exc)}"
                await cache_service.set_job_status(job_id, "failed", "")
                return state

        # Parse and validate JSON response
        raw = json.loads(content)
        analysis = AnalysisOutput(
            methodology=raw.get("methodology", ""),
            key_findings=raw.get("key_findings", []),
            limitations=raw.get("limitations", []),
            research_gaps=raw.get("research_gaps", []),
            benchmarks=raw.get("benchmarks", []),
            confidence_score=float(raw.get("confidence_score", 0.0)),
        )

        state["analysis"] = analysis
        state["metadata"]["token_usage"] = (
            state["metadata"].get("token_usage", 0) + token_usage
        )
        logger.info(
            "[%s] Analysis complete. Confidence: %.2f",
            job_id,
            analysis.confidence_score,
        )
        return state

    except Exception as exc:
        logger.error(
            "[%s] Analysis node error: %s", job_id, exc, exc_info=True
        )
        state["error"] = f"Analysis failed: {str(exc)}"
        await cache_service.set_job_status(job_id, "failed", "")
        return state
