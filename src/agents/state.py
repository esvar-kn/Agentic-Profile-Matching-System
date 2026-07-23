from typing import TypedDict, List, Dict, Annotated, NotRequired, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class JobRequirement(TypedDict):
    must_have: List[str]
    nice_to_have: List[str]

class CandidateMatch(TypedDict):
    candidate_id: str
    name: str
    overall_score: float
    strengths: List[str]
    gaps: List[str]
    match_reasoning: str
    rank: int
    # Final hiring verdict: "Strong Hire" | "Hire" | "Borderline" | "No Hire".
    recommendation: str
    recommendation_rationale: str
    # Actionable steps to close gaps; most useful for borderline candidates.
    improvement_suggestions: List[str]
    # Rank movement, attached by calculate_ranking_deltas after scoring. NotRequired
    # because a freshly retrieved candidate has neither until a second round runs;
    # both stay None for a candidate appearing in the shortlist for the first time.
    # Declaring them keeps type checkers from inferring `object` at every read site.
    previous_rank: NotRequired[Optional[int]]
    rank_delta: NotRequired[Optional[int]]

class AgentState(TypedDict):
    # messages accumulates chat logs via add_messages reducer
    messages: Annotated[List[BaseMessage], add_messages]
    job_description: str
    requirements: JobRequirement
    candidates: List[CandidateMatch]
    # Ranks from the immediately preceding round, used to compute rank_delta.
    previous_rankings: Dict[str, int]
    # Last known rank of every candidate ever shortlisted in this session. Retrieval
    # churn means a candidate can drop out of the shortlist and return later; without
    # this they would reappear as a brand-new entry with no rank history.
    ranking_history: Dict[str, int]
    feedback: str
    current_step: str
    # candidate_ids the recruiter has rejected. Screening is iterative
    # elimination, so a rejected candidate must stay out of every later round
    # rather than reappearing whenever the criteria shift.
    excluded_candidates: NotRequired[List[str]]
    # How many candidates reach full LLM evaluation. Absent means SHORTLIST_SIZE.
    shortlist_size: NotRequired[int]
