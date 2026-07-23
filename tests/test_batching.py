"""
Tests for LLM request economy.

On a rate-limited tier the binding constraint is request *count*, not context
size. Shortlisted resumes are small (median ~130 tokens), so the whole shortlist
fits in one request -- these tests pin that batching in place so it cannot
silently regress into one call per candidate.
"""

from typing import cast

from langchain_core.runnables import RunnableConfig
import pytest

from src.agents.state import AgentState
from src.agents.graph import create_agent_graph
from src.agents.nodes import evaluate_candidates
from src.services.llm_factory import parse_retry_after, is_rate_limit_error

JD = """
Job Description: Senior Backend Engineer
Must have 5+ years of experience with Python and REST APIs.
Nice to have knowledge of Kubernetes and Go.
"""


def _initial_state(job_description=JD) -> AgentState:
    return {
        "messages": [],
        "job_description": job_description,
        "requirements": {"must_have": [], "nice_to_have": []},
        "candidates": [],
        "previous_rankings": {},
        "ranking_history": {},
        "feedback": "",
        "current_step": "",
    }


def test_initial_run_uses_two_requests(llm_calls):
    """One extraction call plus one batched evaluation call -- not one per candidate."""
    graph = create_agent_graph()
    state = graph.invoke(_initial_state(), cast(RunnableConfig, {"configurable": {"thread_id": "batch_initial"}}))

    assert len(state["candidates"]) > 1, "need a multi-candidate shortlist to prove batching"
    assert llm_calls.count("CandidateEvaluations") == 1
    assert llm_calls.count("CandidateEvaluation") == 0, "fell back to per-candidate scoring"
    assert len(llm_calls) == 2, f"expected 2 requests, got {len(llm_calls)}: {llm_calls}"


def test_batched_evaluation_scores_every_candidate(llm_calls):
    """A single batched call must return a score for each candidate."""
    graph = create_agent_graph()
    state = graph.invoke(_initial_state(), cast(RunnableConfig, {"configurable": {"thread_id": "batch_cover"}}))

    for cand in state["candidates"]:
        assert cand["overall_score"] > 0
        assert cand["match_reasoning"]


def test_refinement_round_batches_explanations(llm_calls):
    """Rank-shift explanations go out as one request, not one per mover."""
    graph = create_agent_graph()
    config: RunnableConfig = {"configurable": {"thread_id": "batch_refine"}}
    graph.invoke(_initial_state(), config)

    llm_calls.clear()
    graph.update_state(config, {
        "requirements": {"must_have": ["Go", "Kubernetes", "Docker"], "nice_to_have": ["Python"]},
        "feedback": "Switch focus to container orchestration.",
    })
    state = None
    for event in graph.stream(None, config, stream_mode="values"):
        state = event

    assert state is not None
    movers = [c for c in state["candidates"] if c.get("rank_delta")]
    assert movers, "expected rank movement to trigger explanations"
    assert llm_calls.count("RankShiftExplanations") == 1
    assert llm_calls.count("CandidateEvaluations") == 1
    assert len(llm_calls) == 2, f"expected 2 requests, got {len(llm_calls)}: {llm_calls}"


def test_evaluation_cache_avoids_repeat_requests(llm_calls):
    """Re-scoring identical inputs must cost no additional requests."""
    candidates = [{"candidate_id": "a"}, {"candidate_id": "b"}]
    resumes = {"a": "Python and REST APIs.", "b": "Go and Kubernetes."}
    reqs = {"must_have": ["Python"], "nice_to_have": []}

    first = evaluate_candidates(candidates, resumes, reqs, "")
    calls_after_first = len(llm_calls)
    assert calls_after_first >= 1

    second = evaluate_candidates(candidates, resumes, reqs, "")
    assert len(llm_calls) == calls_after_first, "cached round issued new requests"
    assert {k: v.overall_score for k, v in first.items()} == {k: v.overall_score for k, v in second.items()}


def test_changed_criteria_bypasses_the_cache(llm_calls):
    """Different requirements must not reuse a cached evaluation."""
    candidates = [{"candidate_id": "a"}]
    resumes = {"a": "Python and REST APIs."}

    evaluate_candidates(candidates, resumes, {"must_have": ["Python"], "nice_to_have": []}, "")
    before = len(llm_calls)
    evaluate_candidates(candidates, resumes, {"must_have": ["Rust"], "nice_to_have": []}, "")
    assert len(llm_calls) > before


@pytest.mark.parametrize("text,expected", [
    ('{"error": {"message": "Rate limit reached. Please try again in 6.38s"}}', 6.38),
    ("429 Too Many Requests; retry-after: 12", 12.0),
    ("Please try again in 350ms", 0.35),
    ("Rate limit reached, no hint supplied", None),
])
def test_parse_retry_after(text, expected):
    """The server's own retry hint is preferred over guessed backoff."""
    assert parse_retry_after(text) == expected


def test_retry_after_is_capped():
    """An absurd hint must not park the CLI for hours."""
    assert parse_retry_after("retry-after: 99999") == 60.0


@pytest.mark.parametrize("text,expected", [
    ("Error code: 429", True),
    ("rate_limit_exceeded", True),
    ("Rate limit reached", True),
    ("400 Bad Request: invalid schema", False),
])
def test_is_rate_limit_error(text, expected):
    assert is_rate_limit_error(text) is expected
