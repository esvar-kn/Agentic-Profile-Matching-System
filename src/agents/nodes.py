from typing import Dict, Any, List
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage
from src.agents.state import AgentState
from src.agents.explainer import calculate_ranking_deltas, generate_ranking_explanations
from src.tools.jd_extractor import extract_requirements
from src.services.rag_search import get_rag_service, find_resume_file
from src.services.llm_factory import get_llm, invoke_chain_with_retry, limit_tokens
from src.display import format_rank_delta, format_score
from src.logging_config import get_logger
from langchain_core.prompts import ChatPromptTemplate

logger = get_logger(__name__)

# Upper bound on resume text sent to the evaluator, guarding the model context window.
RESUME_TOKEN_LIMIT = 4000

# Round 1 retrieves a broad pool by embedding similarity; round 2 narrows it to the
# shortlist that gets full LLM evaluation. Keeping the pool wider than the shortlist
# is what lets must-have coverage override a merely mediocre embedding match.
SCREENING_POOL_SIZE = 20
SHORTLIST_SIZE = 5

# Sentinel rank assigned to freshly retrieved candidates that have not been scored yet.
UNRANKED = 999

# Hiring verdicts, strongest first. Ordered so the report can sort and colour by
# decisiveness without re-deriving meaning from free text.
RECOMMENDATION_LEVELS = ("Strong Hire", "Hire", "Borderline", "No Hire")


class CandidateEvaluation(BaseModel):
    overall_score: float = Field(description="Percentage score from 0.0 to 100.0 indicating alignment with job requirements.")
    strengths: List[str] = Field(description="Key strengths matching must-have or nice-to-have job requirements.")
    gaps: List[str] = Field(description="Areas where the candidate is missing key skills or experience requested in the JD.")
    reasoning: str = Field(description="Brief overview of the matching logic.")
    recommendation: str = Field(
        default="Borderline",
        description=(
            "Final hiring verdict. Exactly one of: 'Strong Hire', 'Hire', 'Borderline', 'No Hire'. "
            "Base it on must-have coverage first, then depth of evidence in the resume."
        ),
    )
    recommendation_rationale: str = Field(
        default="",
        description="One sentence justifying the verdict, citing the specific requirements met or missed.",
    )
    improvement_suggestions: List[str] = Field(
        default_factory=list,
        description=(
            "Actionable steps this candidate could take to close their gaps, or that the recruiter "
            "could probe in interview. Most valuable for borderline and high-potential candidates. "
            "Empty list when the candidate has no material gaps."
        ),
    )


class ScoredCandidate(CandidateEvaluation):
    """A single candidate's evaluation within a batched request."""
    candidate_id: str = Field(description="The exact candidate_id this evaluation refers to, copied verbatim from the input.")


class CandidateEvaluations(BaseModel):
    """
    Evaluations for every shortlisted candidate, returned in one call.

    Shortlisted resumes are small (median ~130 tokens), so scoring the whole
    shortlist in a single request costs far less quota than one request each --
    which matters on a rate-limited tier, where request count is the binding
    constraint rather than context size.
    """
    evaluations: List[ScoredCandidate] = Field(description="One entry per candidate supplied, in any order.")

def normalise_recommendation(value: Any) -> str:
    """
    Coerces a model-supplied verdict onto one of RECOMMENDATION_LEVELS.

    The field is free text on the wire, so a model can return "strong hire",
    "HIRE", or a whole sentence. Anything unrecognised falls back to
    "Borderline" -- the honest answer when the verdict is unclear, and safer
    than defaulting to either extreme.
    """
    text = str(value or "").strip().lower()
    if not text:
        return "Borderline"
    # Longest first so "Strong Hire" wins over the "Hire" substring, and
    # "No Hire" is never read as "Hire".
    for level in sorted(RECOMMENDATION_LEVELS, key=len, reverse=True):
        if level.lower() in text:
            return level
    return "Borderline"


def _extract_text(content: Any) -> str:
    """Safely converts string, list of strings/content blocks, or other types into a clean string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)

def parse_jd_node(state: AgentState) -> Dict[str, Any]:
    """Cleans and extracts raw JD input."""
    # Find raw JD in messages if not directly set. Message content is
    # `str | list[str | dict]` depending on provider, hence the Any and the
    # _extract_text normalisation below.
    raw_jd: Any = state.get("job_description", "")
    if not raw_jd and state.get("messages"):
        raw_jd = state["messages"][-1].content

    clean_jd = _extract_text(raw_jd).strip()
    return {
        "job_description": clean_jd,
        "current_step": "parse_jd"
    }

def extract_requirements_node(state: AgentState) -> Dict[str, Any]:
    """Invokes jd_extractor to parse requirements."""
    jd = state.get("job_description", "")
    reqs = extract_requirements(jd)
    return {
        "requirements": reqs,
        "current_step": "extract_requirements"
    }

def count_must_have_hits(text: str, must_have: List[str]) -> int:
    """Counts how many must-have requirements appear verbatim in the resume text."""
    if not must_have:
        return 0
    haystack = text.lower()
    return sum(1 for req in must_have if req.strip() and req.strip().lower() in haystack)


def search_resumes_node(state: AgentState) -> Dict[str, Any]:
    """Queries Vector DB with extracted JD requirements to fetch matches."""
    reqs = state.get("requirements", {})
    must_have = reqs.get("must_have", [])
    nice_to_have = reqs.get("nice_to_have", [])
    feedback = state.get("feedback", "").strip()

    # Snapshot the outgoing ranks BEFORE this node overwrites state["candidates"].
    # rank_candidates_node used to take this snapshot itself, by which point the
    # candidate list had already been replaced with freshly retrieved records
    # carrying rank=UNRANKED -- so the snapshot was always empty and every
    # rank_delta came back None.
    ranking_history = dict(state.get("ranking_history", {}))
    ranking_history.update({
        c["candidate_id"]: c["rank"]
        for c in state.get("candidates", [])
        if c.get("rank") is not None and c.get("rank") != UNRANKED
    })

    # Construct a search query focused on must-have and nice-to-have skills
    query_parts = must_have + nice_to_have
    search_query = ", ".join(query_parts) if query_parts else "Software Engineer"

    # Fold the recruiter's refinement into retrieval so a conversational query
    # actually steers which resumes come back, rather than only being echoed in
    # the rank-shift explanations.
    if feedback:
        search_query = f"{search_query}. Recruiter emphasis: {feedback}"

    rag_service = get_rag_service()

    # Cast a wide net first, then narrow. Retrieving only the final shortlist size
    # meant a candidate holding every must-have could be missed outright whenever
    # embedding similarity alone did not surface them.
    shortlist_size = state.get("shortlist_size") or SHORTLIST_SIZE
    excluded = set(state.get("excluded_candidates") or [])

    # Retrieve enough to still fill the shortlist after rejected candidates are
    # dropped, so rejecting someone does not shrink the results.
    pool_size = max(SCREENING_POOL_SIZE, shortlist_size + len(excluded))
    pool = rag_service.search_candidates(search_query, k=pool_size)

    # A rejected candidate stays rejected for the rest of the session, however
    # the criteria change afterwards.
    if excluded:
        pool = [rc for rc in pool if rc["candidate_id"] not in excluded]

    # Round 1 -- rank the pool by verbatim must-have coverage, using embedding
    # similarity to break ties, and keep the top slice for LLM evaluation.
    scored_pool = []
    for rc in pool:
        resume_path = find_resume_file(rc["candidate_id"])
        resume_text = rag_service.parse_resume(resume_path) if resume_path else ""
        scored_pool.append((count_must_have_hits(resume_text, must_have), rc["score"], rc))

    scored_pool.sort(key=lambda row: (row[0], row[1]), reverse=True)
    raw_candidates = [rc for _, _, rc in scored_pool[:shortlist_size]]

    candidates = []
    for rc in raw_candidates:
        candidates.append({
            "candidate_id": rc["candidate_id"],
            "name": rc["filename"].replace("_resume", "").replace(".txt", "").replace(".pdf", "").replace(".docx", "").replace("_", " ").title(),
            "overall_score": 0.0,
            "strengths": [],
            "gaps": [],
            "match_reasoning": "",
            "recommendation": "",
            "recommendation_rationale": "",
            "improvement_suggestions": [],
            "rank": UNRANKED
        })

    return {
        "candidates": candidates,
        "previous_rankings": ranking_history,
        "ranking_history": ranking_history,
        "current_step": "search_resumes"
    }

_EVAL_SYSTEM_PROMPT = (
    "You are a meticulous technical talent evaluator. Assess each candidate's alignment "
    "with the job requirements. Provide a matching score (0-100), and list their strengths "
    "and gaps based strictly on their resume text and the requirements. "
    "When the recruiter has given a refinement instruction, weight the score toward what "
    "they asked for, while still grounding every claim in the resume. "
    "Then give a final hiring verdict -- exactly one of 'Strong Hire', 'Hire', 'Borderline', "
    "'No Hire' -- with a one-sentence rationale citing the specific requirements met or missed. "
    "For candidates who are borderline or high-potential, add concrete, actionable improvement "
    "suggestions; leave the suggestions empty when the candidate has no material gaps."
)

# Evaluations are pure with respect to (candidate, requirements, refinement), so a
# repeated round with unchanged inputs costs no API quota at all.
_evaluation_cache: Dict[tuple, CandidateEvaluation] = {}


def _cache_key(candidate_id: str, reqs: Dict[str, Any], feedback: str) -> tuple:
    return (
        candidate_id,
        tuple(reqs.get("must_have", [])),
        tuple(reqs.get("nice_to_have", [])),
        feedback,
    )


def clear_evaluation_cache():
    """Drops memoised candidate evaluations. Used by tests."""
    _evaluation_cache.clear()


def _evaluate_one(candidate_id: str, resume: str, reqs: Dict[str, Any], feedback: str):
    """Scores a single candidate. Fallback path when a batched call fails."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", _EVAL_SYSTEM_PROMPT),
        ("user", (
            "Job Requirements:\n- Must-haves: {must_haves}\n- Nice-to-haves: {nice_haves}\n\n"
            "Recruiter Refinement: {feedback}\n\n"
            "Candidate Resume Content:\n{resume}"
        ))
    ])
    chain = prompt | get_llm(temperature=0.0).with_structured_output(CandidateEvaluation)
    return invoke_chain_with_retry(chain, {
        "must_haves": ", ".join(reqs.get("must_have", [])),
        "nice_haves": ", ".join(reqs.get("nice_to_have", [])),
        "feedback": feedback if feedback else "None provided.",
        "resume": resume,
    })


def evaluate_candidates(candidates, resumes, reqs, feedback):
    """
    Scores every candidate, returning {candidate_id: evaluation}.

    Sends the whole shortlist in one request. If that call fails or comes back
    missing candidates, the stragglers fall back to individual requests so a
    partial batch response degrades rather than losing candidates outright.
    """
    scores = {}
    pending = []

    for cand in candidates:
        cid = cand["candidate_id"]
        cached = _evaluation_cache.get(_cache_key(cid, reqs, feedback))
        if cached is not None:
            scores[cid] = cached
        else:
            pending.append(cid)

    if not pending:
        return scores

    if len(pending) > 1:
        prompt = ChatPromptTemplate.from_messages([
            ("system", _EVAL_SYSTEM_PROMPT + " Return exactly one evaluation per candidate supplied, "
                       "echoing each candidate_id verbatim."),
            ("user", (
                "Job Requirements:\n- Must-haves: {must_haves}\n- Nice-to-haves: {nice_haves}\n\n"
                "Recruiter Refinement: {feedback}\n\n"
                "Evaluate each of the following candidates:\n\n{candidate_block}"
            ))
        ])
        block = "\n\n".join(
            f"--- candidate_id: {cid} ---\n{resumes.get(cid, 'Resume text unavailable.')}"
            for cid in pending
        )
        chain = prompt | get_llm(temperature=0.0).with_structured_output(CandidateEvaluations)
        try:
            batch = invoke_chain_with_retry(chain, {
                "must_haves": ", ".join(reqs.get("must_have", [])),
                "nice_haves": ", ".join(reqs.get("nice_to_have", [])),
                "feedback": feedback if feedback else "None provided.",
                "candidate_block": block,
            })
            wanted = set(pending)
            if batch is not None and getattr(batch, "evaluations", None):
                for item in batch.evaluations:
                    if item and hasattr(item, "candidate_id") and item.candidate_id in wanted:
                        scores[item.candidate_id] = item
            pending = [cid for cid in pending if cid not in scores]
            if pending:
                logger.warning("Batch evaluation omitted %d candidate(s); scoring individually.", len(pending))
        except Exception as e:
            logger.warning("Batch evaluation failed (%s); falling back to individual scoring.", e)

    for cid in pending:
        try:
            scores[cid] = _evaluate_one(cid, resumes.get(cid, "Resume text unavailable."), reqs, feedback)
        except Exception as e:
            logger.error("Error evaluating candidate %s: %s", cid, e)

    for cid, result in scores.items():
        _evaluation_cache[_cache_key(cid, reqs, feedback)] = result

    return scores


def rank_candidates_node(state: AgentState) -> Dict[str, Any]:
    """Performs deep LLM evaluation and candidate re-ranking."""
    candidates = state.get("candidates", [])
    reqs = state.get("requirements", {})
    feedback = state.get("feedback", "").strip()

    if not candidates:
        return {"candidates": [], "current_step": "rank_candidates"}

    # Ranks captured by search_resumes_node before it replaced the candidate list.
    previous_rankings = state.get("previous_rankings", {})

    rag_service = get_rag_service()

    # Gather resume text once per candidate, ahead of any LLM work.
    resumes = {}
    for cand in candidates:
        cid = cand["candidate_id"]
        found_file = find_resume_file(cid)
        text = rag_service.parse_resume(found_file) if found_file else ""
        # Enforce safe token boundaries to prevent context size breaks
        resumes[cid] = limit_tokens(text, max_tokens=RESUME_TOKEN_LIMIT) or "Resume text unavailable."

    scores = evaluate_candidates(candidates, resumes, reqs, feedback)

    evaluated_candidates = []
    for cand in candidates:
        result = scores.get(cand["candidate_id"])
        if result is None:
            evaluated_candidates.append(cand)  # Fallback to the unscored record
            continue
        evaluated_candidates.append({
            "candidate_id": cand["candidate_id"],
            "name": cand["name"],
            "overall_score": result.overall_score,
            "strengths": result.strengths,
            "gaps": result.gaps,
            "match_reasoning": result.reasoning,
            "recommendation": normalise_recommendation(getattr(result, "recommendation", "")),
            "recommendation_rationale": getattr(result, "recommendation_rationale", "") or "",
            "improvement_suggestions": list(getattr(result, "improvement_suggestions", []) or []),
            "rank": UNRANKED
        })

    # Sort candidates by overall score descending and assign rank
    evaluated_candidates.sort(key=lambda x: x["overall_score"], reverse=True)
    for index, cand in enumerate(evaluated_candidates):
        cand["rank"] = index + 1

    # Calculate ranking deltas. This returns plain dicts carrying the extra
    # previous_rank/rank_delta keys, which satisfy CandidateMatch structurally.
    ranked: List[Any] = calculate_ranking_deltas(previous_rankings, evaluated_candidates)

    # previous_rankings is deliberately not returned here: search_resumes_node owns
    # it, and rewriting it now would overwrite the snapshot with itself on every
    # pass and make the next round's history harder to reason about.
    return {
        "candidates": ranked,
        "current_step": "rank_candidates"
    }

def generate_report_node(state: AgentState) -> Dict[str, Any]:
    """Compiles a detailed matching report."""
    candidates = state.get("candidates", [])
    reqs = state.get("requirements", {})
    feedback = state.get("feedback", "")

    if not candidates:
        report = "### Candidate Matching Report\nNo candidates matching the criteria were found in the database."
        return {
            "messages": [AIMessage(content=report)],
            "current_step": "generate_report"
        }

    # Build Markdown report
    report = "# Job Profile Matching Report\n\n"
    report += "## Extracted Job Requirements\n"
    report += f"- **Must Have:** {', '.join(reqs.get('must_have', []))}\n"
    report += f"- **Nice To Have:** {', '.join(reqs.get('nice_to_have', []))}\n\n"

    # Echo the refinement that produced this round so the recruiter can see their
    # query was applied to retrieval and scoring, not just acknowledged.
    if feedback.strip():
        report += f"## Recruiter Refinement Applied\n> {feedback.strip()}\n\n"

    report += "## Top Candidates Ranking\n"
    report += "| Rank | Change | Name | Score | Core Strengths | Key Gaps |\n"
    report += "|---|---|---|---|---|---|\n"
    for cand in candidates:
        change = format_rank_delta(cand.get("rank_delta"))

        strengths = ", ".join(cand["strengths"][:3])
        gaps = ", ".join(cand["gaps"][:3]) if cand["gaps"] else "None"
        report += f"| {cand['rank']} | {change} | {cand['name']} | {format_score(cand['overall_score'])} | {strengths} | {gaps} |\n"

    # Add Rank Shifts Explanation Section if previous rankings exist
    movers = [c for c in candidates if c.get("rank_delta") is not None and c.get("rank_delta") != 0]
    if movers:
        report += "\n## Rank Shift Explanations\n"
        rag_service = get_rag_service()

        resumes = {}
        for cand in movers:
            found_file = find_resume_file(cand["candidate_id"])
            resumes[cand["candidate_id"]] = rag_service.parse_resume(found_file) if found_file else ""

        # One request for every mover, rather than one request each.
        explanations = generate_ranking_explanations(movers, reqs, feedback, resumes)
        for cand in movers:
            report += f"- **{cand['name']}:** {explanations.get(cand['candidate_id'], '')}\n"
        report += "\n"

    # Final hire / no-hire call per candidate, grouped by verdict so the decision
    # is readable at a glance rather than inferred from scores.
    report += "\n## Hiring Recommendations\n"
    report += "| Verdict | Candidate | Score | Rationale |\n"
    report += "|---|---|---|---|\n"
    for level in RECOMMENDATION_LEVELS:
        for cand in candidates:
            if cand.get("recommendation") != level:
                continue
            rationale = cand.get("recommendation_rationale") or cand.get("match_reasoning", "")
            report += (
                f"| **{level}** | {cand['name']} | {format_score(cand['overall_score'])} "
                f"| {rationale} |\n"
            )

    advancing = [c for c in candidates if c.get("recommendation") in ("Strong Hire", "Hire")]
    if advancing:
        names = ", ".join(c["name"] for c in advancing)
        report += f"\n**Advance to interview:** {names}\n"
    else:
        report += "\n**Advance to interview:** none of the current shortlist clears the bar.\n"

    report += "\n## Match Details & Reasoning\n"
    for cand in candidates:
        report += f"### {cand['rank']}. {cand['name']} ({format_score(cand['overall_score'])} Match)\n"
        verdict = cand.get("recommendation")
        if verdict:
            report += f"**Recommendation:** {verdict}\n\n"
        report += f"**Reasoning:** {cand['match_reasoning']}\n\n"
        # Each label needs a blank line before it. A bold line placed directly
        # after a bullet is absorbed into that final list item by any Markdown
        # renderer, producing "- Kubernetes Suggested Actions:".
        report += "**Strengths:**\n\n"
        for s in cand["strengths"]:
            report += f"- {s}\n"
        if cand["gaps"]:
            report += "\n**Gaps:**\n\n"
            for g in cand["gaps"]:
                report += f"- {g}\n"
        suggestions = cand.get("improvement_suggestions") or []
        if suggestions:
            report += "\n**Suggested Actions:**\n\n"
            for s in suggestions:
                report += f"- {s}\n"
        report += "\n"

    return {
        "messages": [AIMessage(content=report)],
        "current_step": "generate_report",
        "feedback": ""
    }
