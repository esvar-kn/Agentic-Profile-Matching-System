"""
Captures the five documented conversation flows against the LIVE Groq API and
writes docs/testScenarios.md from the real output.

    python -m scripts.capture_scenarios

The brief asks for "documented logs for at least 5+ conversation flows". Writing
those by hand invites drift -- the previous version of testScenarios.md claimed
scores the system never produced. Generating the document from an actual session
keeps it honest.

Costs real API quota: roughly a dozen requests. Requires GROQ_API_KEY.
"""

import os
from datetime import datetime

from langchain_core.runnables import RunnableConfig

from src.agents.graph import create_agent_graph
from src.agents.state import AgentState
from src.tools.comparer import compare_candidates
from src.tools.qa import answer_shortlist_question, classify_intent
from src.tools.question_gen import generate_interview_questions
from src.tools.exporter import _demote_headings

OUTPUT_PATH = os.path.join("docs", "testScenarios.md")

JD = """Job Description: Senior Backend Engineer
Must have 5+ years of experience with Python and REST APIs.
Nice to have knowledge of Kubernetes and Go."""

REFINEMENT = "Must have experience with Go and Kubernetes. Python is nice to have."
QUESTION_TEMPLATE = "Why did {first} rank higher than {second}?"


def _state(job_description) -> AgentState:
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


def _report(state):
    messages = state.get("messages", [])
    return messages[-1].content if messages else "(no report)"


def _leaderboard(state):
    rows = ["| Rank | Δ | Candidate | Score | Verdict |", "|---|---|---|---|---|"]
    for cand in state["candidates"]:
        delta = cand.get("rank_delta")
        change = "-" if not delta else (f"▲ +{delta}" if delta > 0 else f"▼ {delta}")
        rows.append(
            f"| {cand['rank']} | {change} | {cand['name']} "
            f"| {cand['overall_score']}% | {cand.get('recommendation', '-')} |"
        )
    return "\n".join(rows)


def main():
    graph = create_agent_graph()
    config: RunnableConfig = {"configurable": {"thread_id": f"scenarios-{datetime.now():%Y%m%d%H%M%S}"}}
    sections = []

    # Flow 1 -- initial JD parsing and ranking
    print("Flow 1: initial JD ingestion...")
    first = graph.invoke(_state(JD), config)
    sections.append(("Initial JD Parsing & Candidate Ranking", JD, _report(first)))

    # Flow 2 -- criteria refinement and re-ranking with explanations
    print("Flow 2: refinement and re-rank...")
    graph.update_state(config, {
        "requirements": {"must_have": ["Go", "Kubernetes"], "nice_to_have": ["Python"]},
        "feedback": REFINEMENT,
    })
    second = None
    for event in graph.stream(None, config, stream_mode="values"):
        second = event
    assert second is not None, "refinement round produced no state"
    sections.append(("Requirements Refinement & Re-ranking Explanations",
                     REFINEMENT, _report(second)))

    candidates = second["candidates"]

    # Flow 3 -- head-to-head comparison
    print("Flow 3: side-by-side comparison...")
    top_ids = [c["candidate_id"] for c in candidates[:2]]
    names = " and ".join(c["name"] for c in candidates[:2])
    sections.append(("Side-by-Side Candidate Comparison",
                     f"Compare {names} side by side.",
                     compare_candidates(top_ids)))

    # Flow 4 -- screening questions
    print("Flow 4: screening questions...")
    lead = candidates[0]
    sections.append(("Targeted Screening Question Generation",
                     f"Get interview questions for {lead['name']}.",
                     generate_interview_questions(lead["candidate_id"], JD)))

    # Flow 5 -- conversational question answered from existing state
    question = QUESTION_TEMPLATE.format(first=candidates[0]["name"], second=candidates[1]["name"])
    print(f"Flow 5: {question}")
    assert classify_intent(question) == "question", "expected this to route as a question"
    answer = answer_shortlist_question(question, candidates, second["requirements"])
    sections.append(("Conversational Q&A Over the Shortlist", question, answer))

    # Assemble
    lines = [
        "# Test Scenarios & Conversational Flows",
        "",
        "<!-- GENERATED FILE - do not edit by hand. -->",
        "<!-- Regenerate with: python -m scripts.capture_scenarios (uses live API quota) -->",
        "",
        f"_Captured {datetime.now().isoformat(timespec='seconds')} against the live Groq API "
        f"({os.getenv('LLM_MODEL', 'llama-3.3-70b-versatile')})._",
        "",
        "Every transcript below is real output from an actual session -- no figures",
        "in this document are hand-written.",
        "",
        "---",
        "",
        "## Final Shortlist",
        "",
        _leaderboard(second),
        "",
        "---",
        "",
    ]
    for index, (title, query, output) in enumerate(sections, start=1):
        lines += [
            f"## Flow {index}: {title}",
            "",
            "### Input",
            "",
            "```text",
            query.strip(),
            "```",
            "",
            "### Output",
            "",
            _demote_headings(output, levels=2).rstrip(),
            "",
            "---",
            "",
        ]

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"\nWrote {OUTPUT_PATH} ({len(sections)} flows)")


if __name__ == "__main__":
    main()
