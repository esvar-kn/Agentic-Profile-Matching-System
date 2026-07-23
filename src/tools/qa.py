"""
Read-only question answering over the current shortlist.

Part B of the brief requires the conversational interface to handle queries like
"Why did John rank higher than Jane?". Routing those through the full pipeline
would re-retrieve and re-score the whole shortlist -- expensive, and it can even
change the ranking the question was asked about. This answers from the state
already in hand, in a single request.
"""

from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate

from src.services.llm_factory import get_llm, invoke_chain_with_retry, limit_tokens

CONTEXT_TOKEN_LIMIT = 4000

# Cues that a message is asking about the existing shortlist rather than asking
# for it to be changed.
_QUESTION_MARKERS = (
    "why", "who", "what", "which", "how", "when", "where",
    "explain", "tell me", "describe", "summarise", "summarize",
    "did ", "does ", "is ", "are ", "was ", "were ", "can ",
)

# Cues that a message is an instruction to change the criteria and re-rank.
_REFINEMENT_MARKERS = (
    "prioritise", "prioritize", "focus on", "must have", "must-have",
    "require", "add ", "remove ", "drop ", "exclude", "ignore",
    "instead", "weight", "only show", "narrow", "broaden", "find me",
)


def classify_intent(query: str) -> str:
    """
    Returns "question" or "refinement" for a natural-language message.

    Deliberately heuristic rather than an LLM call: classification would
    otherwise cost a request per message on a rate-limited tier, and the cost of
    a rare misclassification is low because the CLI shows which mode it picked.
    """
    text = query.strip().lower()
    if not text:
        return "refinement"

    # An explicit question mark is the strongest signal available.
    if text.endswith("?"):
        return "question"

    # A leading refinement verb beats a leading question word
    # ("find me candidates with React" reads as an instruction, not a question).
    for marker in _REFINEMENT_MARKERS:
        if text.startswith(marker):
            return "refinement"

    if text.startswith(_QUESTION_MARKERS):
        return "question"

    if any(marker in text for marker in _REFINEMENT_MARKERS):
        return "refinement"

    # Default to refinement, preserving the behaviour of earlier versions.
    return "refinement"


def _shortlist_context(candidates: List[Dict[str, Any]], requirements: Dict[str, Any]) -> str:
    """Renders the current shortlist as grounding context for the answer."""
    lines = [
        "Current job requirements:",
        f"- Must-haves: {', '.join(requirements.get('must_have', [])) or 'none'}",
        f"- Nice-to-haves: {', '.join(requirements.get('nice_to_have', [])) or 'none'}",
        "",
        "Current shortlist:",
    ]

    for cand in candidates:
        delta = cand.get("rank_delta")
        if delta:
            movement = f"moved {abs(delta)} place(s) {'up' if delta > 0 else 'down'} from #{cand.get('previous_rank')}"
        else:
            movement = "no rank change"

        lines.append(
            f"\n#{cand.get('rank')} {cand.get('name')} (id: {cand.get('candidate_id')})\n"
            f"  Score: {cand.get('overall_score')}%  [{movement}]\n"
            f"  Strengths: {', '.join(cand.get('strengths', [])) or 'none recorded'}\n"
            f"  Gaps: {', '.join(cand.get('gaps', [])) or 'none recorded'}\n"
            f"  Reasoning: {cand.get('match_reasoning', '')}"
        )

    return "\n".join(lines)


def answer_shortlist_question(
    query: str,
    candidates: List[Dict[str, Any]],
    requirements: Dict[str, Any],
) -> str:
    """Answers a recruiter's question using only the current shortlist."""
    if not candidates:
        return "There is no shortlist yet. Ingest a job description first (option 1)."

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a recruitment analyst answering questions about a candidate shortlist "
            "that has already been scored. Answer using ONLY the supplied shortlist data. "
            "Be specific: cite candidate names, ranks, scores, strengths and gaps. "
            "When asked to compare two candidates, contrast their scores and the specific "
            "requirements each one meets or misses. "
            "If the data does not contain the answer, say so plainly instead of guessing. "
            "Keep the answer under 150 words and use Markdown."
        )),
        ("user", "Shortlist data:\n{context}\n\nRecruiter question: {query}")
    ])

    chain = prompt | get_llm(temperature=0.0)

    try:
        response = invoke_chain_with_retry(chain, {
            "context": limit_tokens(_shortlist_context(candidates, requirements),
                                    max_tokens=CONTEXT_TOKEN_LIMIT),
            "query": query,
        })
        content = getattr(response, "content", response)
        if content is None:
            return "Could not generate answer."
        return str(content).strip()
    except Exception as e:
        return f"Could not answer that question: {e}"
