"""
Regression tests for rank-change tracking across refinement rounds.

These pin the behaviour the CLI leaderboard and the report's "Rank Shift
Explanations" section depend on. They previously failed as strict xfails: the old
search_resumes_node overwrote state["candidates"] with rank=UNRANKED records
before rank_candidates_node snapshotted the prior ranks, so previous_rankings was
always empty and every rank_delta came back None.
"""

from typing import cast

from langchain_core.runnables import RunnableConfig
from src.agents.state import AgentState
from src.agents.graph import create_agent_graph
from src.agents.nodes import search_resumes_node

JD = """
Job Description: Senior Backend Engineer
Must have 5+ years of experience with Python and REST APIs.
Nice to have knowledge of Kubernetes and Go.
"""


def _initial_state(job_description) -> AgentState:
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


def _run_refinement(thread_id, requirements, feedback):
    """Runs the pipeline once, then re-runs it with adjusted criteria."""
    graph = create_agent_graph()
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    first = graph.invoke(_initial_state(JD), config)

    graph.update_state(config, {"requirements": requirements, "feedback": feedback})
    second = None
    for event in graph.stream(None, config, stream_mode="values"):
        second = event

    assert second is not None
    return first, second


def test_carried_over_candidates_have_a_previous_rank():
    """A candidate present in both rounds must remember where it previously ranked."""
    first, second = _run_refinement(
        "rank_tracking_same_criteria",
        {"must_have": ["Python", "REST APIs"], "nice_to_have": ["Kubernetes", "Go"]},
        "Re-run with the same criteria.",
    )

    first_ranks = {c["candidate_id"]: c["rank"] for c in first["candidates"]}
    carried_over = [c for c in second["candidates"] if c["candidate_id"] in first_ranks]
    assert carried_over, "expected overlap between the two rounds"

    for cand in carried_over:
        assert cand["previous_rank"] == first_ranks[cand["candidate_id"]]
        assert cand["rank_delta"] == first_ranks[cand["candidate_id"]] - cand["rank"]


def test_report_explains_rank_shifts_after_criteria_change():
    """Changing the must-haves should reorder candidates and explain why."""
    _, second = _run_refinement(
        "rank_tracking_changed_criteria",
        {"must_have": ["Go", "Kubernetes", "Docker"], "nice_to_have": ["Python"]},
        "Switch focus to Go and Kubernetes.",
    )

    moved = [c for c in second["candidates"] if c.get("rank_delta")]
    assert moved, "expected at least one candidate to change rank"
    assert "Rank Shift Explanations" in second["messages"][-1].content


def test_previous_rankings_survive_into_state():
    """previous_rankings must be populated once a second round has run."""
    first, second = _run_refinement(
        "rank_tracking_state",
        {"must_have": ["Python"], "nice_to_have": []},
        "Narrow to Python only.",
    )
    assert second["previous_rankings"], "previous_rankings must not be empty after round 2"
    for cand in first["candidates"]:
        assert second["previous_rankings"][cand["candidate_id"]] == cand["rank"]


def test_new_candidates_have_no_rank_history():
    """A candidate appearing for the first time must not fabricate a rank change."""
    first, second = _run_refinement(
        "rank_tracking_new_entrants",
        {"must_have": ["Swift", "iOS"], "nice_to_have": []},
        "Pivot to mobile engineering.",
    )

    seen_before = {c["candidate_id"] for c in first["candidates"]}
    newcomers = [c for c in second["candidates"] if c["candidate_id"] not in seen_before]
    assert newcomers, "expected the pivot to surface at least one new candidate"

    for cand in newcomers:
        assert cand["previous_rank"] is None
        assert cand["rank_delta"] is None


def test_rank_history_survives_retrieval_churn():
    """A candidate that drops out of the shortlist and returns keeps its rank history."""
    graph = create_agent_graph()
    config: RunnableConfig = {"configurable": {"thread_id": "rank_tracking_churn"}}

    first = graph.invoke(_initial_state("React and JavaScript frontend developer."), config)
    round_one = {c["candidate_id"]: c["rank"] for c in first["candidates"]}

    # Round 2 pivots far enough away to flush the original shortlist entirely.
    graph.update_state(config, {
        "requirements": {"must_have": ["Kubernetes", "Terraform"], "nice_to_have": []},
        "feedback": "Devops only.",
    })
    for event in graph.stream(None, config, stream_mode="values"):
        pass

    # Round 3 pivots back; returning candidates should recall their round-1 rank.
    graph.update_state(config, {
        "requirements": {"must_have": ["React", "JavaScript"], "nice_to_have": []},
        "feedback": "Back to frontend.",
    })
    third = None
    for event in graph.stream(None, config, stream_mode="values"):
        third = event

    assert third is not None
    returning = [c for c in third["candidates"] if c["candidate_id"] in round_one]
    assert returning, "expected some round-1 candidates to return in round 3"
    for cand in returning:
        assert cand["previous_rank"] == round_one[cand["candidate_id"]]


def test_feedback_steers_retrieval():
    """The recruiter's refinement must change which resumes are retrieved."""
    base = {
        "requirements": {"must_have": ["Python"], "nice_to_have": []},
        "candidates": [],
        "ranking_history": {},
    }

    without = search_resumes_node(cast(AgentState, {**base, "feedback": ""}))
    with_feedback = search_resumes_node(cast(AgentState, {
        **base,
        "feedback": "must have iOS and Swift mobile experience",
    }))

    ids_without = [c["candidate_id"] for c in without["candidates"]]
    ids_with = [c["candidate_id"] for c in with_feedback["candidates"]]
    assert ids_without != ids_with, "feedback must influence retrieval, not just routing"


def test_feedback_is_echoed_in_the_report():
    """The report should show the refinement that produced it."""
    _, second = _run_refinement(
        "rank_tracking_echo",
        {"must_have": ["Python"], "nice_to_have": []},
        "Focus on backend API depth.",
    )
    report = second["messages"][-1].content
    assert "Recruiter Refinement Applied" in report
    assert "Focus on backend API depth." in report
