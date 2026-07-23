import re

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage

from src.agents.nodes import clear_evaluation_cache
from src.services.rag_search import reset_rag_service


class MockRequirements:
    """Stands in for the JobRequirement structured-output schema."""

    def __init__(self, must_have, nice_to_have):
        self.must_have = must_have
        self.nice_to_have = nice_to_have


class MockEvaluation:
    """Stands in for the CandidateEvaluation structured-output schema."""

    def __init__(self, overall_score, strengths, gaps, reasoning,
                 recommendation="Borderline", recommendation_rationale="",
                 improvement_suggestions=None):
        self.overall_score = overall_score
        self.strengths = strengths
        self.gaps = gaps
        self.reasoning = reasoning
        self.recommendation = recommendation
        self.recommendation_rationale = recommendation_rationale
        self.improvement_suggestions = improvement_suggestions or []


def _verdict(hits, total):
    """Derives a hiring verdict from must-have coverage, mirroring the real prompt."""
    if total == 0:
        return "Borderline"
    ratio = hits / total
    if ratio == 1:
        return "Strong Hire"
    if ratio >= 0.6:
        return "Hire"
    if ratio > 0:
        return "Borderline"
    return "No Hire"


# Keyword -> requirement bucket, used to derive requirements from the JD under test
# so tests can steer extraction instead of always receiving one hardcoded list.
_KNOWN_SKILLS = [
    "Python", "React", "JavaScript", "TypeScript", "Go", "Kubernetes",
    "Docker", "AWS", "REST APIs", "Next.js", "Django", "Java",
]


def _extract_requirements_from_jd(jd_text: str) -> MockRequirements:
    """Splits skills mentioned in the JD into must-have vs nice-to-have."""
    lowered = jd_text.lower()
    mentioned = [s for s in _KNOWN_SKILLS if s.lower() in lowered]

    # Anything appearing after a 'nice to have' marker is treated as optional.
    nice_marker = lowered.find("nice to have")
    must, nice = [], []
    for skill in mentioned:
        position = lowered.find(skill.lower())
        if nice_marker != -1 and position > nice_marker:
            nice.append(skill)
        else:
            must.append(skill)

    # Guarantee a non-empty must-have list; several tests assert on it.
    if not must:
        must = mentioned[:2] or ["Python"]
        nice = [s for s in nice if s not in must]
    return MockRequirements(must, nice)


class MockScoredCandidate(MockEvaluation):
    """A batched evaluation entry, carrying the candidate_id back."""

    def __init__(self, candidate_id, **kwargs):
        super().__init__(**kwargs)
        self.candidate_id = candidate_id


class MockBatch:
    def __init__(self, evaluations):
        self.evaluations = evaluations


class MockExplanation:
    def __init__(self, candidate_id, explanation):
        self.candidate_id = candidate_id
        self.explanation = explanation


class MockExplanationBatch:
    def __init__(self, explanations):
        self.explanations = explanations


def _split_candidate_block(prompt_text: str):
    """Yields (candidate_id, body) for each '--- candidate_id: X ---' section."""
    sections = re.split(r"---\s*candidate_id:\s*(\S+?)\s*---", prompt_text)
    # re.split leaves [prefix, id1, body1, id2, body2, ...]
    for i in range(1, len(sections) - 1, 2):
        yield sections[i], sections[i + 1]


def _evaluate_batch(prompt_text: str) -> MockBatch:
    """Scores every candidate in a batched evaluation prompt."""
    must_match = re.search(r"Must-haves:\s*(.*)", prompt_text)
    must_haves = [s.strip() for s in must_match.group(1).split(",") if s.strip()] if must_match else []

    evaluations = []
    for candidate_id, body in _split_candidate_block(prompt_text):
        resume = body.lower()
        hits = [s for s in must_haves if s.lower() in resume]
        misses = [s for s in must_haves if s.lower() not in resume]
        score = 40.0 + (55.0 * len(hits) / len(must_haves)) if must_haves else 50.0
        evaluations.append(MockScoredCandidate(
            candidate_id=candidate_id,
            overall_score=round(score, 1),
            strengths=hits or ["General software engineering"],
            gaps=misses or ["None identified"],
            reasoning=f"Matched {len(hits)} of {len(must_haves)} must-have requirements.",
            recommendation=_verdict(len(hits), len(must_haves)),
            recommendation_rationale=f"Meets {len(hits)}/{len(must_haves)} must-haves.",
            improvement_suggestions=[f"Build demonstrable {m} experience." for m in misses],
        ))
    return MockBatch(evaluations)


def _explain_batch(prompt_text: str) -> MockExplanationBatch:
    """Returns one explanation per candidate in a batched explanation prompt."""
    return MockExplanationBatch([
        MockExplanation(cid, f"{cid} moved because the criteria changed.")
        for cid, _ in _split_candidate_block(prompt_text)
    ])


def _evaluate_candidate(prompt_text: str) -> MockEvaluation:
    """
    Scores a candidate by how many of the prompt's must-haves appear in the resume.

    A constant score would make any ranking assertion vacuous -- every candidate
    would tie and the order would never change, so a broken re-ranker would still
    look correct. Deriving the score from the resume makes rank shifts observable.
    """
    must_match = re.search(r"Must-haves:\s*(.*)", prompt_text)
    must_haves = [s.strip() for s in must_match.group(1).split(",") if s.strip()] if must_match else []

    resume_match = re.search(r"Candidate Resume Content:\s*(.*)", prompt_text, re.DOTALL)
    resume = resume_match.group(1).lower() if resume_match else ""

    hits = [s for s in must_haves if s.lower() in resume]
    misses = [s for s in must_haves if s.lower() not in resume]

    # Spread scores across 40-95 so ordering is strict and deterministic.
    score = 40.0 + (55.0 * len(hits) / len(must_haves)) if must_haves else 50.0

    return MockEvaluation(
        overall_score=round(score, 1),
        strengths=hits or ["General software engineering"],
        gaps=misses or ["None identified"],
        reasoning=f"Matched {len(hits)} of {len(must_haves)} must-have requirements.",
        recommendation=_verdict(len(hits), len(must_haves)),
        recommendation_rationale=f"Meets {len(hits)}/{len(must_haves)} must-haves.",
        improvement_suggestions=[f"Build demonstrable {m} experience." for m in misses],
    )


@pytest.fixture(autouse=True)
def llm_calls():
    """
    Records the schema name of every structured LLM call made during a test.

    Lets tests assert on request *count*, which is the binding constraint on a
    rate-limited tier -- and catches silent regressions where a batched path
    quietly degrades back into one call per candidate.
    """
    return []


@pytest.fixture(autouse=True)
def mock_groq_llm(llm_calls):
    """
    Autouse fixture that patches ChatGroq inside llm_factory.py to return a mock LLM,
    preventing external API rate limit failures in testing.
    """
    mock_llm = MagicMock()

    def mock_with_structured_output(schema, **kwargs):
        schema_name = getattr(schema, "__name__", "")

        def respond(prompt_value, *args, **kwargs):
            text = prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)
            llm_calls.append(schema_name)
            if schema_name == "CandidateEvaluations":
                return _evaluate_batch(text)
            if schema_name == "RankShiftExplanations":
                return _explain_batch(text)
            if schema_name == "CandidateEvaluation":
                return _evaluate_candidate(text)
            return _extract_requirements_from_jd(text)

        mock_runnable = MagicMock()
        mock_runnable.invoke.side_effect = respond
        mock_runnable.side_effect = respond
        return mock_runnable

    mock_llm.with_structured_output.side_effect = mock_with_structured_output

    # Mock standard invoke call
    def mock_invoke(input_data, *args, **kwargs):
        # Handle cases where input_data might be passed inside a prompt object or list
        prompt_str = str(input_data)

        # Candidate Comparer query
        if "compare" in prompt_str.lower() or "candidate" in prompt_str.lower():
            content = "### Candidate Comparison Table\n| Category | Candidate 1: Alice Smith | Candidate 2: Bob Jones |\n|---|---|---|\n| Experience | 5 years | 7 years |"
        # Question generator query
        elif "question" in prompt_str.lower() or "interview" in prompt_str.lower():
            content = "1. Can you describe your experience with React?\n2. How do you deploy containers using Docker?"
        else:
            content = "Mocked LLM generic output."

        return AIMessage(content=content)

    mock_llm.invoke.side_effect = mock_invoke
    # Set the same mock_invoke side_effect when the mock_llm is called directly
    mock_llm.side_effect = mock_invoke

    # Patch the ChatGroq class constructor inside llm_factory
    with patch("src.services.llm_factory.ChatGroq", return_value=mock_llm):
        yield


@pytest.fixture(autouse=True)
def _isolate_user_data(tmp_path, monkeypatch):
    """
    Redirects all persisted state into a temp directory for every test.

    Without this, any test that drives `cli.main()` writes real session
    checkpoints, notes and saved JDs into the user's own `data/` folder --
    polluting their history and making the suite non-hermetic.
    """
    monkeypatch.setattr("src.session.SESSION_DB_PATH", str(tmp_path / "sessions.db"))
    monkeypatch.setattr("src.session.NOTES_PATH", str(tmp_path / "notes.json"))
    monkeypatch.setattr("src.session.JD_LIBRARY_DIR", str(tmp_path / "jds"))
    yield


@pytest.fixture(autouse=True)
def _clean_evaluation_cache():
    """
    Clears memoised evaluations between tests.

    The cache is keyed on (candidate, requirements, feedback), so without this a
    later test could be served a previous test's result and never issue the LLM
    call it is asserting on.
    """
    clear_evaluation_cache()
    yield
    clear_evaluation_cache()


@pytest.fixture(scope="session", autouse=True)
def _clean_rag_singleton():
    """Drops the shared RAG service once the session ends."""
    yield
    reset_rag_service()
