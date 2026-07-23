from typing import List
from src.services.llm_factory import get_llm, limit_tokens
from src.services.rag_search import get_rag_service, find_resume_file
from langchain_core.prompts import ChatPromptTemplate

# This prompt concatenates several full resumes, so each one gets a tighter
# per-resume budget than a single-candidate call would need.
PER_RESUME_TOKEN_LIMIT = 2000

def compare_candidates(candidate_ids: List[str]) -> str:
    """
    Retrieves full resume texts for the specified candidate IDs and performs a detailed,
    side-by-side head-to-head comparative analysis in Markdown.
    """
    if not candidate_ids:
        return "No candidates provided for comparison."

    rag_service = get_rag_service()

    # Map candidate IDs to their full resume text
    candidate_profiles = []

    for cid in candidate_ids:
        found_file = find_resume_file(cid)

        if found_file:
            text = limit_tokens(rag_service.parse_resume(found_file), max_tokens=PER_RESUME_TOKEN_LIMIT)
            candidate_profiles.append({
                "candidate_id": cid,
                "resume_text": text
            })
        else:
            # If not found directly, append a placeholder
            candidate_profiles.append({
                "candidate_id": cid,
                "resume_text": "Resume text could not be loaded."
            })

    # Prepare inputs for the LLM
    candidate_context = ""
    for i, profile in enumerate(candidate_profiles):
        candidate_context += f"Candidate {i+1} ID: {profile['candidate_id']}\nResume Content:\n{profile['resume_text']}\n{'-'*50}\n"

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an expert executive recruitment strategist. Compare the following candidates "
            "head-to-head. Analyze their skill alignment, years of experience, primary roles, "
            "strengths, and key gaps. "
            "Output your response strictly as a clean, professionally formatted Markdown table "
            "followed by a concise summary of recommendations (which candidate stands out and why)."
        )),
        ("user", "Candidates to compare:\n\n{context}")
    ])

    llm = get_llm(temperature=0.0)
    chain = prompt | llm

    try:
        response = chain.invoke({"context": candidate_context})
        # AIMessage.content is str | list[...] depending on the provider; coerce
        # so callers that render or write this always receive text.
        return str(getattr(response, "content", response))
    except Exception as e:
        return f"Error occurred during candidate comparison: {e}"
