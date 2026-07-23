"""
Regenerates the state-machine diagram from the compiled LangGraph.

    python -m scripts.generate_diagram

Writes docs/stateMachine.md. The diagram is derived from the graph itself rather
than drawn by hand, so it cannot drift from the implementation -- which matters
because the brief requires a "visual representation of your LangGraph state
machine" as a submission artifact.
"""

import os

from src.agents.graph import create_agent_graph

OUTPUT_PATH = os.path.join("docs", "stateMachine.md")

HEADER = """# State Machine

<!-- GENERATED FILE - do not edit by hand. -->
<!-- Regenerate with: python -m scripts.generate_diagram -->

This diagram is emitted directly from the compiled `StateGraph` in
`src/agents/graph.py`, so it always reflects the code as it actually is.

```mermaid
"""

FOOTER = """```

## Reading the graph

- The linear spine runs `parse_jd` → `extract_requirements` → `search_resumes`
  → `rank_candidates` → `generate_report`.
- The dotted edge from `generate_report` back to `search_resumes` is the human
  feedback loop: `route_after_report` sends the run back through retrieval and
  scoring whenever the recruiter supplies a refinement, and to `__end__` when
  they do not.
"""


def render() -> str:
    """Returns the Markdown document for the current graph."""
    mermaid = create_agent_graph().get_graph().draw_mermaid()
    return HEADER + mermaid.strip() + "\n" + FOOTER


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    content = render()
    with open(OUTPUT_PATH, "w", encoding="utf-8") as handle:
        handle.write(content)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
