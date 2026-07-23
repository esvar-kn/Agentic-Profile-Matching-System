"""
Tests for hire/no-hire verdicts and improvement suggestions (brief, Part C).

Part C.1 requires "final hire/no-hire recommendations with quantitative and
qualitative backup"; Part C.2 requires "actionable improvement suggestions for
borderline or high-potential candidates". Both ride along in the existing
batched evaluation request, so these tests also pin that they cost no extra
API quota.
"""

from typing import cast

import pytest
from langchain_core.runnables import RunnableConfig

from src.agents.graph import create_agent_graph
from src.agents.nodes import RECOMMENDATION_LEVELS, normalise_recommendation
from src.agents.state import AgentState
from src.display import render_verdict

JD = """
Job Description: Senior Backend Engineer
Must have 5+ years of experience with Python and REST APIs.
Nice to have knowledge of Kubernetes and Go.
"""


def _initial_state(job_description=JD) -> AgentState:
    return cast(AgentState, {
        "messages": [],
        "job_description": job_description,
        "requirements": {"must_have": [], "nice_to_have": []},
        "candidates": [],
        "previous_rankings": {},
        "ranking_history": {},
        "feedback": "",
        "current_step": "",
    })


@pytest.fixture
def report_run():
    graph = create_agent_graph()
    state = graph.invoke(
        _initial_state(),
        cast(RunnableConfig, {"configurable": {"thread_id": "reco_flow"}}),
    )
    return state, state["messages"][-1].content


# --- verdict normalisation -------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("Strong Hire", "Strong Hire"),
    ("strong hire", "Strong Hire"),
    ("STRONG HIRE", "Strong Hire"),
    ("Hire", "Hire"),
    ("No Hire", "No Hire"),
    ("no hire", "No Hire"),
    ("Borderline", "Borderline"),
    ("I would say: strong hire, clearly.", "Strong Hire"),
])
def test_normalise_recommendation_accepts_model_variants(raw, expected):
    assert normalise_recommendation(raw) == expected


@pytest.mark.parametrize("raw", ["", None, "maybe?", "unclear", 42])
def test_unrecognised_verdicts_fall_back_to_borderline(raw):
    """Borderline is the honest default; never silently 'Hire' or 'No Hire'."""
    assert normalise_recommendation(raw) == "Borderline"


def test_no_hire_is_not_read_as_hire():
    """Substring matching must not turn a rejection into an offer."""
    assert normalise_recommendation("No Hire") == "No Hire"
    assert normalise_recommendation("no hire - lacks every must-have") == "No Hire"


def test_strong_hire_beats_hire_substring():
    assert normalise_recommendation("Strong Hire") == "Strong Hire"


# --- A1: hire / no-hire ----------------------------------------------------

def test_every_candidate_receives_a_verdict(report_run):
    state, _ = report_run
    for cand in state["candidates"]:
        assert cand["recommendation"] in RECOMMENDATION_LEVELS
        assert cand["recommendation_rationale"], "verdict must carry a rationale"


def test_report_contains_hiring_recommendations_section(report_run):
    _, report = report_run
    assert "## Hiring Recommendations" in report
    assert "Advance to interview:" in report


def test_report_groups_candidates_by_verdict(report_run):
    state, report = report_run
    for cand in state["candidates"]:
        assert cand["name"] in report
    # The verdict table lists each level that actually occurs.
    present = {c["recommendation"] for c in state["candidates"]}
    for level in present:
        assert f"**{level}**" in report


def test_advance_line_lists_only_positive_verdicts(report_run):
    state, report = report_run
    advancing = [c["name"] for c in state["candidates"]
                 if c["recommendation"] in ("Strong Hire", "Hire")]
    line = [ln for ln in report.splitlines() if ln.startswith("**Advance to interview:**")][0]
    for name in advancing:
        assert name in line
    for cand in state["candidates"]:
        if cand["recommendation"] == "No Hire":
            assert cand["name"] not in line


# --- A2: improvement suggestions -------------------------------------------

def test_candidates_with_gaps_get_improvement_suggestions(report_run):
    state, _ = report_run
    with_gaps = [c for c in state["candidates"]
                 if c["gaps"] and c["gaps"] != ["None identified"]]
    assert with_gaps, "expected at least one candidate with a gap"
    for cand in with_gaps:
        assert cand["improvement_suggestions"], f"{cand['name']} has gaps but no suggestions"


def test_report_renders_suggested_actions(report_run):
    _, report = report_run
    assert "**Suggested Actions:**" in report


# --- cost --------------------------------------------------------------------

def test_recommendations_cost_no_extra_requests(llm_calls):
    """Verdicts and suggestions ride the existing batched call."""
    graph = create_agent_graph()
    graph.invoke(_initial_state(),
                 cast(RunnableConfig, {"configurable": {"thread_id": "reco_cost"}}))
    assert llm_calls.count("CandidateEvaluations") == 1
    assert len(llm_calls) == 2, f"expected 2 requests, got {llm_calls}"


# --- display -----------------------------------------------------------------

def test_verdicts_are_distinguishable_without_colour():
    symbols = {render_verdict(level).split()[0] for level in RECOMMENDATION_LEVELS}
    assert len(symbols) == len(RECOMMENDATION_LEVELS), "verdicts differ only by colour"


def test_missing_verdict_renders_placeholder():
    assert "—" in render_verdict("")
    assert "—" in render_verdict(None)


def test_report_labels_are_not_absorbed_into_bullet_lists(report_run):
    """
    Each bold label needs a blank line before it.

    Placed directly after a bullet, a bold line is absorbed into that final list
    item by any Markdown renderer, producing "- Kubernetes Suggested Actions:"
    instead of a new heading.
    """
    _, report = report_run
    for label in ("**Gaps:**", "**Suggested Actions:**", "**Strengths:**"):
        if label not in report:
            continue
        for line in report.split(label)[:-1]:
            assert line.endswith("\n\n"), f"{label} must be preceded by a blank line"
