from src.services.rag_search import RAGSearchService, get_rag_service
from src.tools.jd_extractor import extract_requirements
from src.tools.comparer import compare_candidates
from src.tools.question_gen import generate_interview_questions

def test_rag_search_initialization():
    service = RAGSearchService()
    assert service.embeddings is not None

def test_rag_search_functionality():
    service = get_rag_service()
    results = service.search_candidates("Python Developer", k=3)
    assert isinstance(results, list)
    if len(results) > 0:
        first_candidate = results[0]
        assert "candidate_id" in first_candidate
        assert "filename" in first_candidate
        assert "score" in first_candidate
        assert "matching_chunks" in first_candidate
        assert isinstance(first_candidate["matching_chunks"], list)
        # Scores are cosine similarities rescaled onto [0, 1]
        assert all(0.0 <= c["score"] <= 1.0 for c in results)
        # Results must come back best-first
        assert [c["score"] for c in results] == sorted((c["score"] for c in results), reverse=True)

def test_jd_extractor():
    sample_jd = """
    Job Description: Senior Frontend Engineer
    Must have 5+ years of experience with React.js, TypeScript, and state management.
    Nice to have knowledge of Docker, AWS, and Next.js framework.
    """
    result = extract_requirements(sample_jd)

    assert isinstance(result, dict)
    assert "must_have" in result
    assert "nice_to_have" in result
    assert isinstance(result["must_have"], list)
    assert isinstance(result["nice_to_have"], list)

    # Assert that LLM extracted core items correctly
    assert any("react" in skill.lower() for skill in result["must_have"])
    assert any("next" in skill.lower() or "docker" in skill.lower() for skill in result["nice_to_have"])

def test_compare_candidates():
    # Using sample candidates we copied in phase 1 (e.g. alice_smith_resume, bob_jones_resume)
    candidate_ids = ["alice_smith_resume", "bob_jones_resume"]
    result = compare_candidates(candidate_ids)

    assert isinstance(result, str)
    assert "|" in result  # Markdown table separator
    assert "Alice Smith" in result or "Bob Jones" in result

def test_generate_interview_questions():
    candidate_id = "alice_smith_resume"
    jd = "React developer with 3+ years experience. Knowledge of AWS is preferred."
    result = generate_interview_questions(candidate_id, jd)

    assert isinstance(result, str)
    assert len(result) > 50  # Assert we got a descriptive list of questions
