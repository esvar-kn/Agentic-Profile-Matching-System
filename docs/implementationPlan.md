# Implementation Plan: Agentic Profile Matching System

This document provides a detailed, phase-wise blueprint for developing the **Agentic Profile Matching System** with a production-ready structure and modern development practices.

---

## 1. Production Project Structure

Below is the production-grade directory layout. It separates concerns across data models, core logic, vector search, tool definitions, front-end interfaces, and testing suites.

```text
agentic-profile-matching/
│
├── config/                     # Configuration schemas & environment loading
│   ├── __init__.py
│   └── settings.py             # Settings (API keys, directory paths, models)
│
├── src/                        # Core Application Source Code
│   ├── __init__.py
│   │
│   ├── agents/                 # LangGraph Agent Core
│   │   ├── __init__.py
│   │   ├── state.py            # TypedDict/Pydantic schemas for graph state
│   │   ├── graph.py            # LangGraph compilation & workflow setup
│   │   ├── nodes.py            # Implementation of graph nodes (Parse, Rank, etc.)
│   │   └── explainer.py        # Drift calculator & ranking explanation service
│   │
│   ├── tools/                  # Custom tools for LLM agent interaction
│   │   ├── __init__.py
│   │   ├── jd_extractor.py     # extract_requirements tool
│   │   ├── comparer.py         # compare_candidates tool
│   │   └── question_gen.py     # generate_interview_questions tool
│   │
│   ├── services/               # Internal business logic and integration wrappers
│   │   ├── __init__.py
│   │   ├── rag_search.py       # RAG Vector DB queries & embedding service
│   │   └── llm_factory.py      # LLM provider wrapper (Groq)
│   │
│   └── cli.py                  # User Interface Layer (Command Line Interface CLI)
│
├── tests/                      # Automated Test Suite
│   ├── __init__.py
│   ├── test_nodes.py           # Unit tests for graph nodes
│   ├── test_tools.py           # Unit tests for custom tools
│   └── test_flows.py           # Integration tests for conversation flows
│
├── docs/                       # Project documentation and specifications
│   ├── problemStatement.md
│   ├── architecture.md
│   ├── implementationPlan.md
│   └── testScenarios.md
│
├── .env.example                # Sample environment configurations
├── requirements.txt            # Python dependencies
└── README.md                   # Setup guide and instructions
```

---

## 2. Dependencies and Environment Configuration

### `requirements.txt`
```text
langgraph>=0.0.10
langchain>=0.1.0
langchain-core>=0.1.0
langchain-groq>=0.1.0
pydantic>=2.0.0
streamlit>=1.30.0
chromadb>=0.4.0
faiss-cpu>=1.7.4
sentence-transformers>=2.2.2  # For local embeddings
python-dotenv>=1.0.0
pytest>=7.4.0
tiktoken>=0.5.0
```

### `.env.example`
```env
# LLM Providers API Keys
GROQ_API_KEY=your_groq_api_key_here

# Chosen Active Models
LLM_MODEL=llama-3.3-70b-versatile # or mixtral-8x7b-32768
EMBEDDING_MODEL=all-MiniLM-L6-v2 # local HuggingFace embeddings or sentence-transformers

# Paths and Configs
VECTOR_DB_PATH=./data/vector_store
RESUMES_DIR=./data/resumes
PORT=8501
```

---

## 3. Phase-Wise Implementation Breakdown

```mermaid
gantt
    title Implementation Timeline
    dateFormat  YYYY-MM-DD
    section Phase 1
    Environment & RAG Setup   :a1, 2026-07-01, 3d
    section Phase 2
    Custom Tools Development  :a2, after a1, 3d
    section Phase 3
    LangGraph Core            :a3, after a2, 4d
    section Phase 4
    Iterative Delta Engine    :a4, after a3, 2d
    section Phase 5
    Streamlit Web UI          :a5, after a4, 3d
    section Phase 6
    Testing & Validation      :a6, after a5, 3d
```

### Phase 1: Foundation & RAG Infrastructure Setup
- **Objective:** Configure project directories, dependencies, settings loaders, and build the baseline resume search database.
- **Tasks:**
  1. Initialize directories and virtual environments. Write `config/settings.py` utilizing `pydantic-settings` or standard env parses.
  2. Implement RAG ingestion service: parse resumes (PDF/TXT) from the configured input folder, chunk text, embed them, and index them into `ChromaDB` / `FAISS`.
  3. Build simple verification tests for vector retrieval in `tests/test_tools.py`.

### Phase 2: Specialized Match Tools Development
- **Objective:** Code the auxiliary tools that the LLM agent will invoke.
- **Tasks:**
  1. **JD Requirements Extractor (`src/tools/jd_extractor.py`):** Use LLM Structured Outputs (Pydantic schemas) to extract structured requirements (must-have vs. nice-to-have).
  2. **Candidate Comparer (`src/tools/comparer.py`):** Design detailed prompts evaluating two or more candidate profiles in side-by-side markdown comparison grids.
  3. **Interview Question Generator (`src/tools/question_gen.py`):** Implement logic matching a candidate's resume gaps against the JD to construct target screening questions.

### Phase 3: LangGraph Engine & State Machine Setup
- **Objective:** Model and compile the LangGraph workflow, handling memory and message persistence.
- **Tasks:**
  1. Define states inside `src/agents/state.py` using `TypedDict` and customize state reducers to append conversation messages properly.
  2. Implement workflow nodes in `src/agents/nodes.py` matching the architecture specification:
     - `parse_jd_node`
     - `extract_requirements_node`
     - `search_resumes_node`
     - `rank_candidates_node`
     - `generate_report_node`
    - Compose and compile the state graph in `src/agents/graph.py` incorporating checkpoints (MemorySaver checkpointer) for state persistence and human feedback loops.

### Phase 4: Dynamic Re-Ranking & Explanation Logic
- **Objective:** Enable candidate score adjustment based on real-time parameter tweaking.
- **Tasks:**
  1. Create logic to compare old vs. new candidate listings based on requirements modification.
  2. Implement ranking delta computation: `delta = previous_rank - current_rank`.
  3. Build LLM prompt to explain rank drift (e.g. why Candidate X jumped above Candidate Y).

### Phase 5: Terminal CLI Interface Integration
- **Objective:** Package the backend state graph into an interactive, colored terminal Command Line Interface (CLI).
- **Tasks:**
  1. Write `src/cli.py` to prompt user input and display lists and logs.
  2. Implement an main menu selector loop supporting JD Ingest, Criteria Management, candidate comparison matrices, screening question files, and interactive chat.
  3. Design colored output formatting using ANSI color codes to highlight ranks, deltas, and stats.

### Phase 6: Validation, Test Flows & E2E Verification
- **Objective:** Verify correctness, handle edge cases, and run testing models.
- **Tasks:**
  1. Document and run **5+ conversation flows** covering:
     - Flow 1: JD parsing -> Initial ranking.
     - Flow 2: Requirements refinement (adding a skill) -> Candidate re-ranking with ranking explanations.
     - Flow 3: Side-by-side comparisons request.
     - Flow 4: Candidate screening questions request.
     - Flow 5: Multi-round screening funnel execution.
  2. Build offline LLM mocks in `tests/conftest.py` to ensure local tests run fast without hitting API rate limits.
  3. Verify all tests pass inside `tests/` using `pytest`.

### Phase 7: Interactive Terminal Actions & Input Sync
- **Objective:** Ensure all interactive CLI selections are fully operational and synchronized with the LangGraph state checkpointers.
- **Tasks:**
  1. Wire up the Criteria Management menu to add and remove must-haves and nice-to-haves directly from the persistent memory state.
  2. Connect the "Compare Candidates" and "Screening Questions" choices to load live parsed data from the RAG search pool.
  3. Enable interactive, multi-turn feedback loops inside the CLI chat submenu.

### Phase 8: Production Resiliency & Rate-Limit Handling
- **Objective:** Design backend handlers to handle production loads and API rate limits.
- **Tasks:**
  1. Implement retry rules and exponential back-offs when LLM Groq rate limit errors (`429`) occur during batch search evaluations.
  2. Optimize FAISS index queries by caching search queries to improve retrieval latency.
  3. Secure environment variables using Pydantic validation schemas.

### Phase 9: Scale Deployment & Cloud Provisioning
- **Objective:** Transition the application from localhost to Docker containers.
- **Tasks:**
  1. Write a multi-stage `Dockerfile` optimizing build sizes for Python and dependencies.
  2. Configure `docker-compose.yaml` with `stdin_open: true` and `tty: true` to support running the CLI container interactively in terminal mode.
  3. Verify volume persistency mapping for data directories.
