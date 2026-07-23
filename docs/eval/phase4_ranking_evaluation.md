# Phase 4 Evaluation: Re-Ranking & Explainer Engine

This document outlines the evaluation criteria, metrics, and testing checklist for **Phase 4: Dynamic Re-Ranking & Explanation Logic**.

---

## 1. Re-Ranking Accuracy

Assess the consistency and validity of the candidates' ranking adjustment when JD requirements are dynamically altered.

### Evaluation Metrics
- **Normalized Discounted Cumulative Gain (NDCG):**
  - *Definition:* Measure of ranking quality compared against a human recruiter's benchmark ranking.
  - *Target:* $\ge 0.88$.
- **Rank Delta Consistency Rate:**
  - *Definition:* Verifies that adding constraints *reduces* scores of candidates lacking those constraints.
  - *Target:* $100\%$ logic compliance.

### Validation Checklist
- [x] Verify that candidates' rankings swap positions correctly when nice-to-haves are promoted to must-haves.
- [x] Test the effect of requirements modifications (e.g. promoting Python or Docker to must-have).

---

## 2. Explanation Faithfulness & Coherence

Ensure that explanations generated to justify candidate re-rankings are truthful and clear.

### Evaluation Metrics
- **Explanation Faithfulness Score (LLM-as-a-judge):**
  - *Definition:* Percentage of statements in the explanation that match facts inside the candidate resume and new JD constraints.
  - *Target:* $\ge 95\%$.
- **Latency of Re-evaluation:**
  - *Definition:* Average time taken to re-evaluate and generate rank change explanations using Groq models.
  - *Target:* $\le 3.0$ seconds.

### Validation Checklist
- [x] Verify that the explainer explicitly calls out the specific skill/years difference that caused the rank shift.
- [x] Check for hallucinations (e.g. explainer shouldn't claim a candidate lacks Python if Python is listed in the resume).
- [x] Ensure formatting remains readable (markdown highlights, bolding, list structure).
