# Phase 7 Evaluation: Interactive Terminal Actions & Input Sync

This document outlines the evaluation criteria, metrics, and testing checklist for **Phase 7: Interactive CLI Actions**.

---

## 1. Input Processing & Dynamic Menus

Evaluate user interaction loops, state persistence, and command selections.

### Evaluation Metrics
- **Interactive CLI Input Latency:**
  - *Target:* $\le 100\text{ ms}$ for menu display.
- **Criteria Synchronization Rate:**
  - *Definition:* The rate at which modifications inside option 2 (Criteria Management) successfully update the checkpointer session memory.
  - *Target:* $100\%$ accuracy.

### Validation Checklist
- [x] Verify that adding a must-have or nice-to-have skill immediately reflects in the printed list.
- [x] Verify that deleting a skill updates lists correctly and does not cause out-of-bound crashes.
- [x] Test entering invalid option codes (confirm that CLI prints a warning rather than crashing).

---

## 2. Interactive Match Tools

Verify that head-to-head candidate analysis matrices and screening questions compile correctly on demand.

### Validation Checklist
- [x] Verify option 3 (Compare Top 3 Candidates) queries active shortlist candidate IDs.
- [x] Verify option 4 (Screening Questions) generates targeted questions matching the leading candidate's resume gaps.
- [x] Ensure conversational mode (option 5) maintains multi-round context history.
