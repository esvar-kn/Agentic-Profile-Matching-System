# Phase 6 Evaluation: E2E Funnel & Screening

This document outlines the evaluation criteria, metrics, and testing checklist for **Phase 6: Multi-Round Screening & E2E Validation**.

---

## 1. Funnel Selection Accuracy

Assess the screening performance across the three screening round phases (100 candidates $\rightarrow$ top 10 $\rightarrow$ top 3).

### Evaluation Metrics
- **Initial Funnel Retention Rate:**
  - *Definition:* The percentage of qualified candidates (passing all must-haves) successfully retained from Round 1 vector retrieval to enter Round 2 deep-analysis.
  - *Target:* $\ge 95\%$.
- **Deep Screening Recall:**
  - *Definition:* Percentage of manually annotated "Top Matches" that are successfully selected as the final top 3 recommendations by the agent.
  - *Target:* $\ge 90\%$.

### Validation Checklist
- [x] Test the pipeline on the resume bank pool to verify initial RAG retrieval performance.
- [x] Verify that candidates containing critical gaps are filtered out during the deep screen.

---

## 2. Match Decision Alignment

Evaluate the consistency of recommendations compared to expert recruitment decisions.

### Evaluation Metrics
- **Recommendation Precision:**
  - *Definition:* Proportion of final top 3 candidates that meet at least 85% of actual job description requirements.
  - *Target:* $\ge 90\%$.
- **Recommendation Recall:**
  - *Definition:* Proportion of outstanding profiles manually graded as "Must Interview" that the system successfully recommends.
  - *Target:* $\ge 90\%$.

### Validation Checklist
- [x] Evaluate the system on 5+ conversation flows (test scenarios).
- [x] Cross-validate recommendation justifications (hire/no-hire logic) against human expert feedback logs.
