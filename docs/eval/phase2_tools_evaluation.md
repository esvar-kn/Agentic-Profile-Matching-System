# Phase 2 Evaluation: Specialized Match Tools

This document outlines the evaluation criteria, metrics, and testing checklist for **Phase 2: Custom Tool Integrations**.

---

## 1. JD Requirements Extractor (`extract_requirements`)

This tool uses structured LLM outputs to parse a raw job description into classified skill categories.

### Evaluation Metrics
- **Extraction F1-Score:**
  - *Definition:* The harmonic mean of precision and recall for extracted must-have/nice-to-have requirements compared against gold standard annotations.
  - *Target:* $\ge 92\%$.
- **Categorization Fidelity:**
  - *Definition:* Rate at which essential requirements (e.g. core language) are not mistakenly labeled as optional (nice-to-have).
  - *Target:* $\ge 95\%$.

### Validation Checklist
- [x] Verify validation using Pydantic schema validation.
- [x] Test with JDs containing no nice-to-have criteria (ensure tool handles empty arrays gracefully).
- [x] Test with highly verbose, unstructured JDs (verify LLM filters out fluff text).
- [x] Verify LLM rate limit back-off retries intercept 429 errors.

---

## 2. Candidate Comparer Tool (`compare_candidates`)

This tool performs a head-to-head analysis of candidate profiles.

### Evaluation Metrics
- **Schema Compliance:**
  - *Target:* $100\%$ validation against target schema.
- **Completeness Rate:**
  - *Definition:* The comparison output contains all candidates supplied in parameters without omission.
  - *Target:* $100\%$.

### Validation Checklist
- [x] Verify side-by-side markdown comparison grid outputs cleanly.
- [x] Test comparing candidate profiles that have drastically different backgrounds (e.g. QA vs DevOps).
- [x] Test passing 3+ candidate IDs to verify LLM context handling.

---

## 3. Interview Question Generator (`generate_interview_questions`)

Generates candidate-specific interview screening questions based on detected gaps relative to the JD.

### Evaluation Metrics
- **Question Relevance (LLM-as-a-judge):**
  - *Definition:* An evaluator LLM grades generated questions on relevance (1–5 scale).
  - *Target:* Average score $\ge 4.5 / 5$.
- **Gap Targeting Rate:**
  - *Definition:* The fraction of generated questions that directly probe missing requirements (gaps) in the candidate's resume.
  - *Target:* $\ge 80\%$.

### Validation Checklist
- [x] Test on a candidate with 100% match (verify questions focus on deep technical details).
- [x] Test on borderline candidates (verify questions address target missing skills).
