"""
Tests for durable sessions, candidate notes, the JD library, and exclusions.

These cover the single-user workflow features: screening a role spans several
sittings, so the shortlist, rank history, rejections and notes all have to
outlive the process.
"""

import os
from typing import cast

import pytest
from langchain_core.runnables import RunnableConfig

from src.agents.graph import create_agent_graph
from src.agents.nodes import search_resumes_node
from src.agents.state import AgentState
from src.session import (
    add_note,
    clear_notes,
    get_notes,
    list_jds,
    list_sessions,
    load_notes,
    open_checkpointer,
    save_jd,
)

JD = """
Job Description: Senior Backend Engineer
Must have 5+ years of experience with Python and REST APIs.
Nice to have knowledge of Kubernetes and Go.
"""


def _state(job_description=JD) -> AgentState:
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


# --- durable sessions -------------------------------------------------------

@pytest.fixture
def saver(tmp_path):
    return open_checkpointer(str(tmp_path / "sessions.db"))


def test_state_survives_a_new_graph_instance(saver):
    """The point of persistence: a fresh process must see the same shortlist."""
    config = cast(RunnableConfig, {"configurable": {"thread_id": "persist-1"}})
    first = create_agent_graph(checkpointer=saver)
    original = first.invoke(_state(), config)
    assert original["candidates"]

    # A second graph object stands in for a restarted CLI.
    reopened = create_agent_graph(checkpointer=saver)
    restored = reopened.get_state(config).values

    assert restored["job_description"] == original["job_description"]
    assert [c["candidate_id"] for c in restored["candidates"]] == \
           [c["candidate_id"] for c in original["candidates"]]


def test_sessions_are_listed_newest_first(saver):
    graph = create_agent_graph(checkpointer=saver)
    graph.invoke(_state("Python backend role."),
                 cast(RunnableConfig, {"configurable": {"thread_id": "older"}}))
    graph.invoke(_state("Kubernetes platform role."),
                 cast(RunnableConfig, {"configurable": {"thread_id": "newer"}}))

    sessions = list_sessions(saver)
    ids = [s["thread_id"] for s in sessions]
    assert "older" in ids and "newer" in ids
    assert ids.index("newer") < ids.index("older")


def test_session_listing_carries_a_usable_summary(saver):
    graph = create_agent_graph(checkpointer=saver)
    graph.invoke(_state(), cast(RunnableConfig, {"configurable": {"thread_id": "summary"}}))

    entry = next(s for s in list_sessions(saver) if s["thread_id"] == "summary")
    assert entry["candidate_count"] > 0
    assert entry["top_candidate"]
    assert "Senior Backend Engineer" in entry["summary"]


def test_listing_an_empty_store_is_safe(tmp_path):
    assert list_sessions(open_checkpointer(str(tmp_path / "empty.db"))) == []


# --- candidate exclusion ----------------------------------------------------

def test_excluded_candidate_is_dropped_from_retrieval():
    base = {
        "requirements": {"must_have": ["Python"], "nice_to_have": []},
        "candidates": [],
        "ranking_history": {},
        "feedback": "",
    }
    before = search_resumes_node(cast(AgentState, dict(base)))
    ids = [c["candidate_id"] for c in before["candidates"]]
    assert ids

    rejected = ids[0]
    after = search_resumes_node(cast(AgentState, {**base, "excluded_candidates": [rejected]}))
    remaining = [c["candidate_id"] for c in after["candidates"]]

    assert rejected not in remaining, "rejected candidate came back"


def test_shortlist_stays_full_after_a_rejection():
    """Rejecting someone must backfill, not shrink the shortlist."""
    base = {
        "requirements": {"must_have": ["Python"], "nice_to_have": []},
        "candidates": [],
        "ranking_history": {},
        "feedback": "",
    }
    before = search_resumes_node(cast(AgentState, dict(base)))
    rejected = before["candidates"][0]["candidate_id"]

    after = search_resumes_node(cast(AgentState, {**base, "excluded_candidates": [rejected]}))
    assert len(after["candidates"]) == len(before["candidates"])


def test_multiple_rejections_all_stick():
    base = {
        "requirements": {"must_have": ["Python"], "nice_to_have": []},
        "candidates": [],
        "ranking_history": {},
        "feedback": "",
    }
    first = search_resumes_node(cast(AgentState, dict(base)))
    rejects = [c["candidate_id"] for c in first["candidates"][:3]]

    after = search_resumes_node(cast(AgentState, {**base, "excluded_candidates": rejects}))
    remaining = {c["candidate_id"] for c in after["candidates"]}
    assert not remaining & set(rejects)


def test_shortlist_size_is_configurable():
    base = {
        "requirements": {"must_have": ["Python"], "nice_to_have": []},
        "candidates": [],
        "ranking_history": {},
        "feedback": "",
    }
    result = search_resumes_node(cast(AgentState, {**base, "shortlist_size": 8}))
    assert len(result["candidates"]) == 8


# --- notes ------------------------------------------------------------------

def test_notes_persist_and_accumulate(tmp_path):
    path = str(tmp_path / "notes.json")
    assert add_note("bob_jones_resume", "Strong infra background.", path=path)
    assert add_note("bob_jones_resume", "Probe FastAPI depth.", path=path)

    notes = get_notes("bob_jones_resume", path=path)
    assert len(notes) == 2
    assert notes[0]["text"] == "Strong infra background."
    assert notes[0]["timestamp"]


def test_empty_notes_are_rejected(tmp_path):
    path = str(tmp_path / "notes.json")
    assert add_note("bob", "   ", path=path) is False
    assert add_note("", "text", path=path) is False
    assert load_notes(path) == {}


def test_notes_survive_a_reload(tmp_path):
    path = str(tmp_path / "notes.json")
    add_note("alice_smith_resume", "Great React work.", path=path)
    assert get_notes("alice_smith_resume", path=path)[0]["text"] == "Great React work."


def test_clearing_notes(tmp_path):
    path = str(tmp_path / "notes.json")
    add_note("x", "note", path=path)
    assert clear_notes("x", path=path) is True
    assert get_notes("x", path=path) == []


def test_corrupt_notes_file_does_not_crash(tmp_path):
    path = tmp_path / "notes.json"
    path.write_text("{ not valid json")
    assert load_notes(str(path)) == {}


# --- JD library -------------------------------------------------------------

def test_saving_and_listing_job_descriptions(tmp_path):
    directory = str(tmp_path / "jds")
    path = save_jd("Senior Backend Engineer", JD, directory=directory)
    assert path and os.path.isfile(path)

    entries = list_jds(directory)
    assert len(entries) == 1
    assert entries[0]["name"] == "senior-backend-engineer"
    assert "Senior Backend Engineer" in entries[0]["text"]


def test_empty_jd_is_not_saved(tmp_path):
    assert save_jd("empty", "   ", directory=str(tmp_path)) is None


def test_jd_names_are_filename_safe(tmp_path):
    directory = str(tmp_path / "jds")
    path = save_jd("Senior C++ / Rust Engineer (Remote!)", JD, directory=directory)
    assert path is not None
    assert "/" not in os.path.basename(path)
    assert os.path.isfile(path)


def test_listing_a_missing_library_is_safe(tmp_path):
    assert list_jds(str(tmp_path / "nope")) == []
