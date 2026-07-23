from typing import cast

from langchain_core.runnables import RunnableConfig
from src.agents.state import AgentState
from src.agents.graph import create_agent_graph
from src.agents.nodes import parse_jd_node, extract_requirements_node

def test_graph_compilation():
    graph = create_agent_graph()
    assert graph is not None
    # Verify graph can list nodes
    assert "parse_jd" in graph.nodes
    assert "extract_requirements" in graph.nodes
    assert "search_resumes" in graph.nodes
    assert "rank_candidates" in graph.nodes
    assert "generate_report" in graph.nodes

def test_parse_jd_node():
    state: AgentState = {
        "messages": [],
        "job_description": "  \n  Clean job description text   \n",
        "requirements": {"must_have": [], "nice_to_have": []},
        "candidates": [],
        "previous_rankings": {},
        "ranking_history": {},
        "feedback": "",
        "current_step": ""
    }
    result = parse_jd_node(state)
    assert result["job_description"] == "Clean job description text"
    assert result["current_step"] == "parse_jd"

def test_parse_jd_node_with_list():
    # Deliberately violates the AgentState contract (job_description is typed str)
    # to exercise _extract_text's defensive branch, hence the cast.
    state = cast(AgentState, {
        "messages": [],
        "job_description": ["Python Developer", "5+ years experience"],
        "requirements": {"must_have": [], "nice_to_have": []},
        "candidates": [],
        "previous_rankings": {},
        "ranking_history": {},
        "feedback": "",
        "current_step": ""
    })
    result = parse_jd_node(state)
    assert result["job_description"] == "Python Developer\n5+ years experience"

    # Test list of message content dict blocks
    class MockMessage:
        content = [{"type": "text", "text": "React Developer needed"}]

    state_msg = cast(AgentState, {
        "messages": [MockMessage()],
        "job_description": "",
        "requirements": {"must_have": [], "nice_to_have": []},
        "candidates": [],
        "previous_rankings": {},
        "ranking_history": {},
        "feedback": "",
        "current_step": ""
    })
    result_msg = parse_jd_node(state_msg)
    assert result_msg["job_description"] == "React Developer needed"

def test_extract_requirements_node():
    state: AgentState = {
        "messages": [],
        "job_description": "We need a Senior Python Developer with 5+ years of experience. Docker is nice to have.",
        "requirements": {"must_have": [], "nice_to_have": []},
        "candidates": [],
        "previous_rankings": {},
        "ranking_history": {},
        "feedback": "",
        "current_step": ""
    }
    result = extract_requirements_node(state)
    assert "requirements" in result
    assert result["current_step"] == "extract_requirements"
    assert len(result["requirements"]["must_have"]) > 0

def test_full_graph_simulated_run():
    graph = create_agent_graph()

    input_jd = """
    Job Description: Web developer
    Must have experience with React and JavaScript.
    Nice to have Docker.
    """

    # Run the graph using a thread configuration checkpointer
    config: RunnableConfig = {"configurable": {"thread_id": "test_thread_1"}}

    initial_state: AgentState = {
        "messages": [],
        "job_description": input_jd,
        "requirements": {"must_have": [], "nice_to_have": []},
        "candidates": [],
        "previous_rankings": {},
        "ranking_history": {},
        "feedback": "",
        "current_step": ""
    }

    # Run graph execution synchronously
    final_state = graph.invoke(initial_state, config)

    # Assert state keys updated correctly
    assert final_state["job_description"] == input_jd.strip()
    assert len(final_state["requirements"]["must_have"]) > 0
    assert len(final_state["candidates"]) > 0
    assert final_state["current_step"] == "generate_report"

    # Verify report message was added
    messages = final_state["messages"]
    assert len(messages) > 0
    report_content = messages[-1].content
    assert "# Job Profile Matching Report" in report_content
    assert "React" in report_content or "JavaScript" in report_content
