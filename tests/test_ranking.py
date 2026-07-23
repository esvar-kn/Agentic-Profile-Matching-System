from src.agents.explainer import calculate_ranking_deltas, generate_ranking_explanation

def test_calculate_ranking_deltas():
    previous_rankings = {
        "candidate_a": 1,
        "candidate_b": 2,
        "candidate_c": 3
    }

    # Candidate A dropped in rank, Candidate B rose in rank, Candidate C stayed same
    current_candidates = [
        {"candidate_id": "candidate_b", "rank": 1, "name": "Candidate B"},
        {"candidate_id": "candidate_a", "rank": 2, "name": "Candidate A"},
        {"candidate_id": "candidate_c", "rank": 3, "name": "Candidate C"},
        {"candidate_id": "candidate_d", "rank": 4, "name": "Candidate D"} # New entry
    ]

    updated = calculate_ranking_deltas(previous_rankings, current_candidates)

    # Candidate B delta: 2 - 1 = +1
    assert updated[0]["rank_delta"] == 1
    assert updated[0]["previous_rank"] == 2

    # Candidate A delta: 1 - 2 = -1
    assert updated[1]["rank_delta"] == -1
    assert updated[1]["previous_rank"] == 1

    # Candidate C delta: 3 - 3 = 0
    assert updated[2]["rank_delta"] == 0
    assert updated[2]["previous_rank"] == 3

    # Candidate D is a new entry (delta and previous_rank are None)
    assert updated[3]["rank_delta"] is None
    assert updated[3]["previous_rank"] is None

def test_generate_ranking_explanation():
    candidate = {
        "candidate_id": "alice_smith_resume",
        "name": "Alice Smith",
        "rank": 1,
        "previous_rank": 2,
        "rank_delta": 1,
        "overall_score": 90.0
    }
    requirements = {
        "must_have": ["React", "JavaScript", "Docker"],
        "nice_to_have": ["Next.js"]
    }
    feedback = "Ensure candidates possess Docker."
    resume_text = "Alice Smith. Senior Web Developer. Strong React, Javascript, and Docker experience."

    explanation = generate_ranking_explanation(candidate, requirements, feedback, resume_text)

    assert isinstance(explanation, str)
    assert len(explanation) > 10
    # The explanation should mention candidate name and explain they have Docker
    assert "Alice" in explanation or "Docker" in explanation
