# Phase 5 & 7 Evaluation: Terminal CLI Interface

This document outlines the evaluation criteria, metrics, and testing checklist for the **Terminal Command Line Interface (CLI)**.

---

## 1. Usability, Menus & Input Logic

Evaluate user interface latency, layout loading, and terminal query response times.

### Evaluation Metrics
- **Response Latency:**
  - *Definition:* The delay between selecting a menu choice and receiving output text or entering inputs.
  - *Target:* $\le 200\text{ ms}$ for static selections.
- **Input Resilience:**
  - *Target:* Double-enter submissions for raw text parsing must run without blocking or trailing line crashes.
- **Menu Loops Validity:**
  - *Target:* Navigating back and forth across option selections must maintain state variables (must-haves, candidates pool, thread ID).

### Validation Checklist
- [x] Verify that the terminal menu displays options 1-7 cleanly.
- [x] Test that option 1 (JD Ingest) accepts multi-line inputs and parses them.
- [x] Test that criteria management (option 2) allows adding and removing items.
- [x] Verify that selecting option 7 exits the application without throwing a Python stack trace.

---

## 2. Text Presentation & ANSI Colors

Verify HUD layout clarity and color highlighting of match metrics.

### Validation Checklist
- [x] Confirm that headers and divisions are clearly separated using ANSI border blocks.
- [x] Verify that rank drift delta badges (e.g., ▲ or ▼) render in green/red colors.
- [x] Ensure that markdown tables are parsed into human-readable grids inside the terminal shell.
- [x] Verify settings configurations are clearly formatted.
