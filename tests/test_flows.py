
from langchain_core.runnables import RunnableConfig
import pytest
from src.agents.state import AgentState
from src.agents.graph import create_agent_graph
from src.tools.comparer import compare_candidates
from src.tools.question_gen import generate_interview_questions

@pytest.fixture
def test_jd():
    return """
    Job Description: Senior Backend Engineer
    Must have 5+ years of experience with Python and REST APIs.
    Nice to have knowledge of Kubernetes and Go.
    """

def test_flow_1_initial_jd_matching(test_jd):
    graph = create_agent_graph()
    config: RunnableConfig = {"configurable": {"thread_id": "flow_1_thread"}}

    initial_state: AgentState = {
        "messages": [],
        "job_description": test_jd,
        "requirements": {"must_have": [], "nice_to_have": []},
        "candidates": [],
        "previous_rankings": {},
        "ranking_history": {},
        "feedback": "",
        "current_step": ""
    }

    final_state = graph.invoke(initial_state, config)

    # Assert requirements extraction and RAG search matched candidates
    assert final_state["job_description"] == test_jd.strip()
    assert len(final_state["requirements"]["must_have"]) > 0
    assert len(final_state["candidates"]) > 0
    assert final_state["candidates"][0]["rank"] == 1
    assert final_state["current_step"] == "generate_report"

    # Save the output of flow 1 for documentation
    report = final_state["messages"][-1].content
    assert "# Job Profile Matching Report" in report

def test_flow_2_interactive_refinement(test_jd):
    graph = create_agent_graph()
    config: RunnableConfig = {"configurable": {"thread_id": "flow_2_thread"}}

    # Step 1: Initial JD. Run for its side effect -- it seeds the checkpointer so
    # the refinement below resumes from a populated state.
    graph.invoke({
        "messages": [],
        "job_description": test_jd,
        "requirements": {"must_have": [], "nice_to_have": []},
        "candidates": [],
        "previous_rankings": {},
        "ranking_history": {},
        "feedback": "",
        "current_step": ""
    }, config)

    # The before/after rank comparison this flow once gestured at is asserted
    # properly in tests/test_rank_tracking.py, which checks previous_rank and
    # rank_delta across rounds. This test covers the refinement round-trip itself.

    # Step 2: Refinement - add "Go" as must-have and remove "Python"
    refinement_feedback = "Must have experience with Go and Kubernetes. Python is nice to have."
    update_data = {
        "requirements": {
            "must_have": ["Go", "Kubernetes"],
            "nice_to_have": ["Python"]
        },
        "feedback": refinement_feedback
    }

    # Update checkpointer state
    graph.update_state(config, update_data)

    # Stream the graph to run again starting from search_resumes_node
    final_state = None
    for event in graph.stream(None, config, stream_mode="values"):
        final_state = event

    assert final_state is not None

    # Check that re-ranking was calculated and delta is present
    assert len(final_state["candidates"]) > 0
    candidate_records = final_state["candidates"]

    # Every candidate must carry the delta annotations, not merely one of them.
    assert all("rank_delta" in c for c in candidate_records)
    assert all("previous_rank" in c for c in candidate_records)

    # Ranks must be a contiguous 1..n ordering
    assert [c["rank"] for c in candidate_records] == list(range(1, len(candidate_records) + 1))

    report = final_state["messages"][-1].content
    assert "Job Profile Matching Report" in report

def test_flow_3_side_by_side_comparison():
    candidate_ids = ["alice_smith_resume", "bob_jones_resume"]
    comparison = compare_candidates(candidate_ids)

    assert isinstance(comparison, str)
    assert "|" in comparison
    assert "Alice Smith" in comparison or "Bob Jones" in comparison

def test_flow_4_interview_questions():
    candidate_id = "alice_smith_resume"
    jd = "React developer with 3+ years experience. Knowledge of Docker is preferred."
    questions = generate_interview_questions(candidate_id, jd)

    assert isinstance(questions, str)
    assert len(questions) > 50
    assert "Alice" in questions or "Docker" in questions

def test_flow_5_multi_round_screening():
    # Verify vector searches pull candidate pool (Round 1: 100 -> 10)
    # Then nodes.py rank_candidates_node score limits to top recommendation (Round 2 & 3: 10 -> 3 -> Final)
    graph = create_agent_graph()
    config: RunnableConfig = {"configurable": {"thread_id": "flow_5_thread"}}

    jd = "Kubernetes DevOps Engineer with Docker automated pipelines."
    final_state = graph.invoke({
        "messages": [],
        "job_description": jd,
        "requirements": {"must_have": [], "nice_to_have": []},
        "candidates": [],
        "previous_rankings": {},
        "ranking_history": {},
        "feedback": "",
        "current_step": ""
    }, config)

    candidates = final_state["candidates"]
    assert len(candidates) > 0
    # Ranks are fully assigned
    assert all(c["rank"] <= len(candidates) for c in candidates)
    # Verify that the report recommends the top matches
    report = final_state["messages"][-1].content
    assert "Top Candidates Ranking" in report
