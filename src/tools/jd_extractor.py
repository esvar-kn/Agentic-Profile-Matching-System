from pydantic import BaseModel, Field
from typing import List, Dict
from src.services.llm_factory import get_llm
from langchain_core.prompts import ChatPromptTemplate

from src.logging_config import get_logger

logger = get_logger(__name__)

class JobRequirement(BaseModel):
    must_have: List[str] = Field(
        description="Core skills, languages, frameworks, or experience metrics that are absolutely mandatory for the role."
    )
    nice_to_have: List[str] = Field(
        description="Secondary, optional, or preferred skills, tools, or domain experience that are nice to have but not required."
    )

def extract_requirements(jd: str) -> Dict[str, List[str]]:
    """
    Parses a raw job description and extracts structured must-have vs. nice-to-have requirements.
    """
    if not jd or not jd.strip():
        return {"must_have": [], "nice_to_have": []}

    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(JobRequirement)

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an expert technical recruitment analyst. Analyze the following job description "
            "and extract the mandatory (must-have) vs. optional (nice-to-have) requirements. "
            "Focus on specific technologies, languages, experience levels, or certs. "
            "Keep each requirement short (e.g. 'React.js' or '3+ years experience in Python')."
        )),
        ("user", "Job Description:\n{jd}")
    ])

    chain = prompt | structured_llm

    from src.services.llm_factory import invoke_chain_with_retry, limit_tokens

    # Secure token boundaries (max 2000 tokens for JD analysis)
    safe_jd = limit_tokens(jd, max_tokens=2000)

    try:
        result = invoke_chain_with_retry(chain, {"jd": safe_jd})
        if result is not None:
            return {
                "must_have": getattr(result, "must_have", []),
                "nice_to_have": getattr(result, "nice_to_have", [])
            }
        return {"must_have": [], "nice_to_have": []}
    except Exception as e:
        logger.error("Error during requirements extraction: %s", e)
        # Return fallback empty arrays
        return {"must_have": [], "nice_to_have": []}
