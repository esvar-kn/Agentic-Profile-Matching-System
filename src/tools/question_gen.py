from src.services.llm_factory import get_llm, limit_tokens
from src.services.rag_search import get_rag_service, find_resume_file
from langchain_core.prompts import ChatPromptTemplate

RESUME_TOKEN_LIMIT = 4000
JD_TOKEN_LIMIT = 2000

def generate_interview_questions(candidate_id: str, jd_text: str = "") -> str:
    """
    Generates 3 to 5 targeted candidate-specific screening questions based on their profile gaps
    relative to the job description (JD).
    """
    if not candidate_id:
        return "No candidate ID provided."

    rag_service = get_rag_service()
    found_file = find_resume_file(candidate_id)

    if not found_file:
        return f"Candidate resume for ID '{candidate_id}' could not be located."

    resume_text = limit_tokens(rag_service.parse_resume(found_file), max_tokens=RESUME_TOKEN_LIMIT)

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a seasoned technical hiring manager. Generate 3 to 5 customized screening questions "
            "for the candidate. Review their resume and compare it against the Job Description (JD) if provided. "
            "Focus specifically on: "
            "1. Probing gaps or missing requirements in the resume relative to the JD. "
            "2. Clarifying short-tenure experiences or transitions. "
            "3. Verifying depth of claims on primary skills. "
            "Provide the questions in a clean numbered list. For each question, explain briefly "
            "the rationale behind why you are asking it."
        )),
        ("user", "Candidate ID: {candidate_id}\n\nCandidate Resume:\n{resume}\n\nJob Description:\n{jd}")
    ])

    llm = get_llm(temperature=0.7)
    chain = prompt | llm

    try:
        response = chain.invoke({
            "candidate_id": candidate_id,
            "resume": resume_text,
            "jd": limit_tokens(jd_text, max_tokens=JD_TOKEN_LIMIT) if jd_text else "Not specified. Generate generic screening questions based on resume experience."
        })
        # AIMessage.content is str | list[...] depending on the provider; coerce
        # so callers that render or write this always receive text.
        return str(getattr(response, "content", response))
    except Exception as e:
        return f"Error occurred during interview question generation: {e}"
