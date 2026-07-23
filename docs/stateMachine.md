# State Machine

<!-- GENERATED FILE - do not edit by hand. -->
<!-- Regenerate with: python -m scripts.generate_diagram -->

This diagram is emitted directly from the compiled `StateGraph` in
`src/agents/graph.py`, so it always reflects the code as it actually is.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	parse_jd(parse_jd)
	extract_requirements(extract_requirements)
	search_resumes(search_resumes)
	rank_candidates(rank_candidates)
	generate_report(generate_report)
	__end__([<p>__end__</p>]):::last
	__start__ --> parse_jd;
	extract_requirements --> search_resumes;
	generate_report -. &nbsp;end&nbsp; .-> __end__;
	generate_report -.-> search_resumes;
	parse_jd --> extract_requirements;
	rank_candidates --> generate_report;
	search_resumes --> rank_candidates;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Reading the graph

- The linear spine runs `parse_jd` → `extract_requirements` → `search_resumes`
  → `rank_candidates` → `generate_report`.
- The dotted edge from `generate_report` back to `search_resumes` is the human
  feedback loop: `route_after_report` sends the run back through retrieval and
  scoring whenever the recruiter supplies a refinement, and to `__end__` when
  they do not.
