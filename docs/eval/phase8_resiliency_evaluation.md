# Phase 8 Evaluation: Production Resiliency & Rate-Limits

This document outlines the evaluation criteria, metrics, and testing checklist for **Phase 8: Resiliency and Performance Tuning**.

---

## 1. Rate-Limit Exception Handlers

Evaluate the resilience of LLM queries against external API token exhaustion (HTTP 429).

### Evaluation Metrics
- **Retry Count Success Rate:**
  - *Definition:* The percentage of rate-limited runs that succeed after back-off retries.
  - *Target:* $\ge 99\%$.
- **Back-off Jitter Latency:**
  - *Definition:* Verification that retry backoff delays include random jitter to avoid thundering herd issues.
  - *Target:* Success.

### Validation Checklist
- [x] Test intercepting 429 errors using `invoke_chain_with_retry`.
- [x] Verify that non-429 exceptions are raised immediately without entering the retry loop.

---

## 2. In-Memory Search Caching

Verify the vector database query cache performance.

### Evaluation Metrics
- **Hot Cache Speedup Factor:**
  - *Formula:* $\frac{\text{Cold Search Query Duration (seconds)}}{\text{Hot Search Query Duration (seconds)}}$
  - *Target:* $\ge 10\times$ search speedup.
- **Cache Hit Integrity:**
  - *Target:* $100\%$ return parity between cold and hot cache outputs.

### Validation Checklist
- [x] Verify cache entries store results mapped to query strings and Top-K values.
- [x] Test clearing or updating caches when new resumes are indexed.
