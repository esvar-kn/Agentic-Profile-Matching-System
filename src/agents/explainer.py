from typing import Any, Dict, List, Mapping, Sequence
from pydantic import BaseModel, Field
from src.services.llm_factory import get_llm, limit_tokens, invoke_chain_with_retry
from src.logging_config import get_logger
from langchain_core.prompts import ChatPromptTemplate

logger = get_logger(__name__)

RESUME_TOKEN_LIMIT = 4000

def calculate_ranking_deltas(previous_rankings: Mapping[str, int], current_candidates: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """
    Calculates the rank changes (delta = previous_rank - current_rank) for each candidate.
    Positive delta means rank improved (moved up); negative means rank dropped.
    """
    updated_candidates = []
    for cand in current_candidates:
        candidate_id = cand["candidate_id"]
        current_rank = cand.get("rank", 999)

        prev_rank = previous_rankings.get(candidate_id)
        if prev_rank is not None and prev_rank != 999:
            delta = prev_rank - current_rank
        else:
            prev_rank = None
            delta = None  # New entry in the current shortlist

        # Create a copy and insert delta variables
        updated_cand = dict(cand)
        updated_cand["previous_rank"] = prev_rank
        updated_cand["rank_delta"] = delta
        updated_candidates.append(updated_cand)

    return updated_candidates

def generate_ranking_explanation(
    candidate: Mapping[str, Any],
    requirements: Mapping[str, Any],
    feedback: str,
    resume_text: str
) -> str:
    """
    Invokes the LLM to explain why a candidate's score or rank shifted,
    based on their resume and the feedback prompt that triggered the re-evaluation.
    """
    prev_rank = candidate.get("previous_rank")
    curr_rank = candidate.get("rank")
    delta = candidate.get("rank_delta")
    name = candidate.get("name", candidate["candidate_id"])

    # `delta is None` is checked explicitly: a candidate can carry a previous_rank
    # with no computed delta, and the comparisons below would raise TypeError.
    if prev_rank is None or delta is None or delta == 0:
        return f"{name} is ranked #{curr_rank} matching {candidate.get('overall_score')}% of the JD criteria."

    direction = "improved" if delta > 0 else "dropped"
    change_text = f"moved from Rank #{prev_rank} to #{curr_rank} (change of {abs(delta)} position(s))"

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a precise technical recruiter. Explain why a candidate's ranking changed "
            "based on their resume content, the current requirements, and the user's feedback/refinement query. "
            "Be specific about what skills they have or lack that caused their score to rise or fall relative to others. "
            "Limit your explanation to 1 or 2 clear sentences. Do not use generic explanations."
        )),
        ("user", (
            "Candidate: {name}\n"
            "Rank Change: {change_text} ({direction})\n"
            "User Refinement Feedback: {feedback}\n\n"
            "Candidate Resume Details:\n{resume}\n\n"
            "Current Requirements:\n- Must-haves: {must_have}\n- Nice-to-haves: {nice_have}"
        ))
    ])

    llm = get_llm(temperature=0.0)
    chain = prompt | llm

    try:
        response = chain.invoke({
            "name": name,
            "change_text": change_text,
            "direction": direction,
            "feedback": feedback if feedback else "No specific refinement text provided.",
            "resume": limit_tokens(resume_text, max_tokens=RESUME_TOKEN_LIMIT) if resume_text else "Resume text unavailable.",
            "must_have": ", ".join(requirements.get("must_have", [])),
            "nice_have": ", ".join(requirements.get("nice_to_have", []))
        })
        content = getattr(response, "content", response)
        if content is None:
            return f"Could not generate ranking explanation for {name}"
        return str(content).strip()
    except Exception as e:
        return f"Could not generate ranking explanation for {name}: {e}"


class RankShiftExplanation(BaseModel):
    """One candidate's rank-change explanation within a batched request."""
    candidate_id: str = Field(description="The candidate_id this explanation refers to, copied verbatim.")
    explanation: str = Field(description="One or two sentences on why this candidate's rank changed.")


class RankShiftExplanations(BaseModel):
    """Explanations for every candidate whose rank moved, returned in one call."""
    explanations: List[RankShiftExplanation] = Field(description="One entry per candidate supplied.")


def generate_ranking_explanations(
    movers: Sequence[Mapping[str, Any]],
    requirements: Mapping[str, Any],
    feedback: str,
    resumes: Mapping[str, str],
) -> Dict[str, str]:
    """
    Explains every rank shift in a single request, returning {candidate_id: text}.

    The per-candidate helper above is kept for the fallback path and for callers
    that only need one explanation; issuing one request per mover would otherwise
    scale API usage with shortlist size.
    """
    if not movers:
        return {}

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a precise technical recruiter. For each candidate, explain why their ranking "
            "changed based on their resume content, the current requirements, and the user's "
            "feedback/refinement query. Be specific about what skills they have or lack that caused "
            "their score to rise or fall relative to others. Limit each explanation to 1 or 2 clear "
            "sentences. Do not use generic explanations. Echo each candidate_id verbatim."
        )),
        ("user", (
            "User Refinement Feedback: {feedback}\n\n"
            "Current Requirements:\n- Must-haves: {must_have}\n- Nice-to-haves: {nice_have}\n\n"
            "Candidates whose rank changed:\n\n{candidate_block}"
        ))
    ])

    blocks = []
    for cand in movers:
        delta = cand.get("rank_delta") or 0
        direction = "improved" if delta > 0 else "dropped"
        blocks.append(
            f"--- candidate_id: {cand['candidate_id']} ---\n"
            f"Name: {cand.get('name', cand['candidate_id'])}\n"
            f"Rank Change: moved from #{cand.get('previous_rank')} to #{cand.get('rank')} "
            f"({abs(delta)} position(s), {direction})\n"
            f"Resume Details:\n"
            f"{limit_tokens(resumes.get(cand['candidate_id'], ''), max_tokens=RESUME_TOKEN_LIMIT) or 'Resume text unavailable.'}"
        )

    chain = prompt | get_llm(temperature=0.0).with_structured_output(RankShiftExplanations)

    try:
        result = invoke_chain_with_retry(chain, {
            "feedback": feedback if feedback else "No specific refinement text provided.",
            "must_have": ", ".join(requirements.get("must_have", [])),
            "nice_have": ", ".join(requirements.get("nice_to_have", [])),
            "candidate_block": "\n\n".join(blocks),
        })
        if result is not None and getattr(result, "explanations", None):
            explanations = {
                e.candidate_id: e.explanation.strip()
                for e in result.explanations
                if e and getattr(e, "explanation", None)
            }
        else:
            explanations = {}
    except Exception as e:
        logger.warning("Batch rank-shift explanation failed (%s); falling back to individual calls.", e)
        explanations = {}

    # Any candidate the batch skipped falls back to a single-candidate call.
    for cand in movers:
        cid = cand["candidate_id"]
        if cid not in explanations:
            explanations[cid] = generate_ranking_explanation(
                cand, requirements, feedback, resumes.get(cid, "")
            )

    return explanations
