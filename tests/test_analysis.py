"""
tests/test_analysis.py — Unit tests for analysis and report agents.

Tests:
1. test_analysis_node_success          — GPT-4o mock returns valid AnalysisOutput
2. test_analysis_node_claude_fallback  — GPT-4o fails, Claude mock succeeds
3. test_report_contains_required_sections — validates 7-section structure
"""
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents.state import initial_state
from app.models import VectorResult

# ── Shared mock payload ───────────────────────────────────────────────────────

MOCK_JSON = json.dumps({
    "methodology": "Transformer-based self-attention with multi-head attention.",
    "key_findings": ["Finding 1", "Finding 2", "Finding 3"],
    "limitations": ["Limitation 1"],
    "research_gaps": ["Gap 1"],
    "benchmarks": ["GLUE", "SQuAD"],
    "confidence_score": 0.87,
})


def _make_state(job_id: str = "test-job") -> dict:
    state = initial_state(
        job_id=job_id,
        query="transformer attention mechanisms",
        max_papers=5,
        sources=["arxiv"],
    )
    state["vector_results"] = [
        VectorResult(
            paper_id="p1", title="Attention Is All You Need", score=0.95,
            abstract="We propose the Transformer architecture.",
            chunk_text="We propose the Transformer, based solely on attention mechanisms.",
            source="arxiv", url="https://arxiv.org/abs/1706.03762",
            year=2017, citation_count=80000,
        )
    ]
    return state


# ── Test 1: GPT-4o analysis succeeds ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_analysis_node_success():
    """
    GIVEN GPT-4o returns valid JSON matching AnalysisOutput
    WHEN  analysis_node is called
    THEN  state['analysis'] is a valid AnalysisOutput, no error.
    """
    from app.agents.analysis_agent import analysis_node

    mock_choice = MagicMock()
    mock_choice.message.content = MOCK_JSON
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    mock_resp.usage.total_tokens = 600

    with patch("app.agents.analysis_agent.AsyncOpenAI") as MockOAI, \
         patch("app.services.cache_service.cache_service.set_job_status",
               new_callable=AsyncMock):
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        MockOAI.return_value = mock_client

        result = await analysis_node(_make_state())

    assert result.get("error") is None
    assert result.get("analysis") is not None
    assert result["analysis"].methodology == "Transformer-based self-attention with multi-head attention."
    assert len(result["analysis"].key_findings) == 3
    assert result["analysis"].confidence_score == pytest.approx(0.87)


# ── Test 2: GPT-4o fails → Claude fallback ────────────────────────────────────

@pytest.mark.asyncio
async def test_analysis_node_claude_fallback():
    """
    GIVEN GPT-4o raises an exception
    WHEN  analysis_node is called
    THEN  Claude fallback is used, analysis still succeeds.
    """
    from app.agents.analysis_agent import analysis_node

    with patch("app.agents.analysis_agent.AsyncOpenAI") as MockOAI, \
         patch("app.agents.analysis_agent.asyncio.sleep", new_callable=AsyncMock), \
         patch("app.agents.analysis_agent._call_claude",
               new_callable=AsyncMock,
               return_value=(MOCK_JSON, 0)), \
         patch("app.services.cache_service.cache_service.set_job_status",
               new_callable=AsyncMock):

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=Exception("GPT-4o quota exceeded")
        )
        MockOAI.return_value = mock_client

        result = await analysis_node(_make_state())

    assert result.get("error") is None
    assert result.get("analysis") is not None
    assert result["analysis"].confidence_score == pytest.approx(0.87)


# ── Test 3: Report structure validation ──────────────────────────────────────

def test_report_contains_required_sections():
    """
    GIVEN a sample markdown report string
    WHEN  we check for the 7 required section headers
    THEN  all sections are present.
    """
    from app.agents.report_agent import REQUIRED_SECTIONS

    sample_report = (
        "## Executive Summary\n"
        "Summary of the research.\n\n"
        "## Papers Retrieved\n"
        "| Title | Authors | Year | Source |\n"
        "|-------|---------|------|--------|\n\n"
        "## Methodology Analysis\n"
        "Detailed methodology.\n\n"
        "## Key Findings\n"
        "- Finding 1\n- Finding 2\n\n"
        "## Research Gaps and Open Problems\n"
        "- Gap 1\n\n"
        "## Suggested Next Steps\n"
        "- Step 1\n\n"
        "## Citations\n"
        "1. Author (2023) — URL\n"
    )

    missing = [s for s in REQUIRED_SECTIONS if s not in sample_report]
    assert missing == [], f"Report is missing required sections: {missing}"
