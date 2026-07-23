# Shortlist

**Agentic Profile Matching System.** Parse a job description, retrieve and rank
candidates from a resume bank, then interrogate and refine the shortlist in plain
language — with every rank change explained.

Built on **LangGraph**, a **FAISS** vector store, and **Groq** LLM models.

---

## 🌟 Key Features

1. **Agentic Workflow State Machine:** A LangGraph state machine that checkpoints session state, accepts refined criteria mid-conversation, and re-runs retrieval and ranking against them.
2. **Multi-Round Screening Funnel:** Retrieval casts a wide net (20 candidates), ranks that pool by verbatim must-have coverage, sends a 5-candidate shortlist for full LLM evaluation, then issues a hire/no-hire verdict per candidate. The pool and shortlist sizes are `SCREENING_POOL_SIZE` and `SHORTLIST_SIZE` in `src/agents/nodes.py` — sized proportionally for the 31-resume sample corpus; raise them for a larger bank (the brief's 100 → 10 → 3 shape is the same funnel with wider stages).
3. **Hire / No-Hire Recommendations:** Every candidate receives a verdict — `Strong Hire`, `Hire`, `Borderline`, or `No Hire` — with a one-sentence rationale citing the specific requirements met or missed, plus an "advance to interview" summary line.
4. **Actionable Improvement Suggestions:** Borderline and high-potential candidates get concrete steps to close their gaps, useful both as interview probes and as candidate feedback. Verdicts and suggestions ride the *same* batched request, so they cost no additional API quota.
5. **Low-Strain Terminal UI:** Rendered Markdown reports, an aligned leaderboard with symbol- *and* colour-coded match strength, live per-stage progress, a desaturated palette in light/dark/mono variants, and output capped at a readable measure.
6. **Request-Economical LLM Use:** The whole shortlist is scored in a *single* batched request, and all rank-shift explanations in another. A full JD run plus one refinement costs **4 requests instead of 13** — built for rate-limited free tiers, where request count is the binding constraint. Falls back to per-candidate calls if a batch response comes back short.
7. **Evaluation Caching:** Scores are memoised on `(candidate, requirements, refinement)`, so repeating a round with unchanged criteria costs zero API quota.
8. **Token Limit Enforcement:** Every LLM call site truncates its inputs with `tiktoken` (2,000 tokens for JDs, 4,000 for resumes, 2,000 per resume in multi-candidate comparisons) to prevent context window overflow.
9. **API Rate-Limit Resiliency:** Honours Groq's own `retry-after` hint on HTTP 429 (capped at 60s), falling back to exponential backoff with jitter when no hint is supplied.
10. **Caching & Warm Start:** The RAG service is a process-wide singleton loaded in a background thread at startup, so the ~5s model load never blocks the recruiter. Similarity queries and extracted resume text are both cached.
11. **Calibrated Similarity Scores:** Embeddings are unit-normalised and the index uses an inner-product metric, so retrieval scores are true cosine similarities rescaled onto `[0, 1]`.
12. **Containerised:** Multi-stage `Dockerfile` running as an unprivileged user, with an entrypoint that builds the vector index on first run.
13. **Rank-Change Tracking:** Candidates carry `previous_rank` and `rank_delta` across refinement rounds, driving the leaderboard's ▲/▼ markers and the report's "Rank Shift Explanations" section. A `ranking_history` map preserves a candidate's last known rank even if they drop out of the shortlist for a round and return later.
14. **Conversational Refinement:** A recruiter's natural-language query is folded into both the retrieval query and the evaluation prompt, so it changes which resumes come back and how they score — and the report echoes the refinement that produced it.
15. **Ask vs. Refine Routing:** Menu 5 distinguishes a *question* about the shortlist (*"Why did Bob rank higher than Alice?"*) from an *instruction* to change it (*"prioritise Kubernetes depth"*). Questions are answered from existing state in one request, with no re-retrieval — so the ranking being asked about cannot shift underneath the answer. Prefix with `ask:` or `refine:` to override the routing.
16. **Report & Transcript Export:** Menu 10 writes the last match report (Markdown or styled HTML), or a full session transcript of every query and response, to `data/reports/`.
17. **Incremental Ingestion:** Re-running ingestion is cheap — the index rebuilds only when the resume corpus or embedding model actually changed. `--force` overrides.
18. **Generated State Diagram:** `docs/stateMachine.md` is emitted from the compiled graph (`python -m scripts.generate_diagram`), so the documented state machine cannot drift from the code. A test fails if it goes stale.
19. **Honest Documentation:** `docs/testScenarios.md` is captured from real sessions against the live API (`python -m scripts.capture_scenarios`), not hand-written.
20. **Durable Sessions:** Graph state is checkpointed to SQLite, so the shortlist, rank history, rejections and refinements survive quitting. On launch the CLI lists saved sessions to resume — screening a role rarely fits one sitting.
21. **Candidate Detail:** View a candidate's full resume text, attach your own timestamped notes (which outlive the session), or reject them outright.
22. **Rejection & Re-Rank:** A rejected candidate is excluded from every later round, however the criteria change afterwards — and the shortlist backfills so it never shrinks.
23. **Pool Search:** Query the resume bank directly ("Rust systems programming") with no job description and **no API quota** — pure vector similarity.
24. **Saved JD Library:** Store and reuse job descriptions for recurring roles instead of re-pasting them.
25. **CSV Export:** The shortlist exports to CSV for spreadsheets and ATS import, alongside Markdown and HTML.

### Security & privacy note

`.env` is gitignored and excluded from the Docker build context; the image never
contains credentials. If a key was ever committed or baked into an image layer,
rotate it — removing the file does not invalidate the key.

Persistence writes resume-derived text and LLM assessments of real people to
`data/sessions.db`, `data/candidate_notes.json` and `data/job_descriptions/`.
All are local-only and gitignored; treat them with the same care as the resume
bank itself. Delete `data/sessions.db` to wipe session history.

---

## 📂 Project Architecture

```text
shortlist/
├── config/                 # Pydantic schemas & environment loaders
│   └── settings.py         # Validated configurations & API key checks
├── data/
│   ├── resumes/            # Target raw PDF, TXT, and DOCX resumes folder
│   ├── vector_store/       # Local persisted FAISS index files (ignored by git)
│   ├── sessions.db         # Durable graph checkpoints (ignored by git)
│   ├── candidate_notes.json# Your notes per candidate (ignored by git)
│   └── job_descriptions/   # Saved JD library (ignored by git)
├── docs/                   # Architectural blueprints & checklists
│   ├── architecture.md
│   ├── stateMachine.md     # GENERATED from the compiled graph
│   ├── testScenarios.md    # GENERATED from real live-API sessions
│   ├── implementationPlan.md
│   └── eval/               # Phase-wise verification checklists
├── scripts/
│   ├── ingest_resumes.py   # RAG vectorization (incremental; --force to rebuild)
│   ├── generate_diagram.py # Emits docs/stateMachine.md from the graph
│   ├── capture_scenarios.py# Emits docs/testScenarios.md from a live session
│   └── entrypoint.sh       # Builds the index on first container run
├── src/                    # Core Application Source Code
│   ├── cli.py              # User Interface Layer (Command Line Interface CLI)
│   ├── theme.py            # Terminal palette, width cap & accessibility modes
│   ├── logging_config.py   # Structured logging (stderr; stdout is the UI)
│   ├── session.py          # Durable sessions, notes & saved JD library
│   ├── display.py          # Score/rank formatting shared by report and CLI
│   ├── agents/             # LangGraph State Machine Nodes & Graph setups
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   └── explainer.py
│   ├── services/           # Internal business logic integrations
│   │   ├── rag_search.py
│   │   └── llm_factory.py
│   └── tools/              # Specialized agentic match tools
│       ├── jd_extractor.py
│       ├── comparer.py
│       ├── qa.py           # Read-only Q&A over the current shortlist
│       ├── exporter.py     # Report & session-transcript export
│       └── question_gen.py
├── tests/                  # Automated integration & unit testing suite
└── requirements.txt        # System package dependencies
```

---

## 🚀 Getting Started

### 1. Clone & Set Environment Constants
Duplicate `.env.example` to `.env` and fill in your keys:
```bash
cp .env.example .env
```
Ensure your `.env` contains:
```env
GROQ_API_KEY=your_groq_api_key_here
LLM_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=all-MiniLM-L6-v2
VECTOR_DB_PATH=./data/vector_store
RESUMES_DIR=./data/resumes
```

### 2. Local Setup
Create a virtual environment and install dependency libraries:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Ingest Resume Bank
Copy target profiles to `data/resumes/` and execute vector database indexing:
```bash
python3 -m scripts.ingest_resumes
```

Re-running is safe and cheap: the index rebuilds only when the corpus or the
embedding model changed. To rebuild unconditionally:
```bash
python3 -m scripts.ingest_resumes --force
```

> Changing `EMBEDDING_MODEL` requires re-ingestion. The index records the model
> that built it and refuses to load under a different one, rather than silently
> returning wrong rankings.

### 4. Run Shortlist
Start the interactive CLI:
```bash
python3 -m src.cli
```

### 5. Terminal appearance (optional)

The interface is tuned for long sessions: desaturated colours, light table rules
rather than heavy boxes, and output capped at 100 columns so lines stay short
enough to track on a wide monitor.

| Variable | Values | Effect |
|---|---|---|
| `SHORTLIST_THEME` | `dark` (default), `light`, `mono` | Palette. Use `light` on a light-background terminal, where the dark palette washes out. |
| `NO_COLOR` | any value | Forces `mono`, per [no-color.org](https://no-color.org). |
| `SHORTLIST_SESSION_DB` | path | Session checkpoint store. Point at a throwaway path for scripted runs. |
| `SHORTLIST_NOTES_FILE` | path | Candidate notes file. |
| `SHORTLIST_JD_DIR` | path | Saved job-description library. |

```bash
SHORTLIST_THEME=light python3 -m src.cli
```

Match strength is encoded by symbol as well as colour (`●` strong, `◐` partial,
`○` weak), and rank changes by arrow (`▲`/`▼`), so nothing depends on colour
alone — readable for colour-blind users, in `mono`, and when piped to a file.

---

## 🐳 Running with Docker Containers

Build and launch the interactive matching environment in console tty attach mode:
```bash
docker compose build
```
```bash
docker compose run --rm shortlist
```

The container never bakes in `.env`; credentials are injected at runtime through
compose's `env_file`. On first run the entrypoint builds the FAISS index if
`data/vector_store/index.faiss` is absent.

---

## 🧪 Testing

Execute the automated pytest suite (which runs offline with mock LLM fixtures):
```bash
python3 -m pytest
```
Expected: **160 passed**. `tests/test_rank_tracking.py` covers rank-delta tracking
and conversational refinement across rounds; `tests/test_batching.py` pins the
LLM request counts so batching cannot silently regress into one call per
candidate; `tests/test_qa_and_export.py` covers ask-vs-refine routing and export.

To smoke-test the CLI against the real Groq API with a scripted input sequence:
```bash
./test_cli.sh
```

### Static analysis

There is no CI: this is a single-user local tool, so clean-install
reproducibility has no consumer and a red badge would be pure noise. The quality
gates are local, and all four are green:

```bash
python3 -m pytest && ruff check . && mypy src/ scripts/ config/ --ignore-missing-imports
```

`ruff` and `mypy` are development tools, deliberately absent from
`requirements.txt`:
```bash
pip install ruff mypy
```

Type checking earns its place here — `mypy` catches undefined names and
`TypedDict` keys that are read but never declared, a class of defect a passing
test suite will happily hide.
