# Phase 1 Evaluation: Resume Parsing & RAG Retrieval

This document outlines the evaluation criteria, metrics, and testing checklist for **Phase 1: Foundation & RAG Infrastructure**.

---

## 1. Resume Parsing & Text Extraction Evaluation

Evaluate the completeness and fidelity of text extracted from uploaded resume files (PDF, TXT, DOCX) before embedding them into the vector database.

### Evaluation Metrics
- **Extraction Completeness Rate:**
  - *Formula:* $\frac{\text{Number of accurately extracted resume sections}}{\text{Total actual resume sections (Work Exp, Education, Skills, Contact)}} \times 100$
  - *Target:* $\ge 98\%$ on standard digital PDFs; $\ge 90\%$ on scanned resumes using OCR.
- **Section Parsing Accuracy:**
  - *Definition:* The rate of placing text into correct sections (e.g., ensuring experience dates do not end up in contact details).
  - *Target:* $\ge 95\%$.

### Validation Checklist
- [x] Test with standard single-column text-based resumes.
- [x] Test with modern multi-column graphic resumes.
- [x] Verify handling of special characters, non-English scripts, and symbols.
- [x] Verify extraction resilience for PDF, DOCX, and TXT files.

---

## 2. RAG Retrieval Quality Evaluation

Assess the relevance and accuracy of retrieved candidates from the vector store based on input skills and roles.

### Evaluation Metrics
- **Recall @ 10:**
  - *Definition:* The percentage of actually relevant candidates retrieved in the top 10 positions.
  - *Target:* $\ge 90\%$.
- **Mean Reciprocal Rank (MRR):**
  - *Definition:* Evaluates how high the first highly relevant candidate is ranked in the search list.
  - *Target:* $\ge 0.85$.
- **Semantic Retrieval Alignment:**
  - *Definition:* Vector distance scoring similarity verification (ensures semantic matches like "React Developer" and "Frontend Engineer" are matched correctly).
  - [x] Verify query-caching optimization layer intercepts duplicate requests.

### Ingestion Validation Test Cases
Verify retrieval against standard test queries:

| Query ID | Test Query | Expected Key Candidates | Minimum Score Cut-off |
|---|---|---|---|
| **Q1** | *"React developer with 3+ years"* | Candidates with React (3+ yrs) in top 3 | 0.75 |
| **Q2** | *"Python Backend Developer"* | Candidates with Django/FastAPI/Flask | 0.70 |
| **Q3** | *"Docker & Kubernetes"* | Candidates with DevOps background | 0.72 |
