# Architecture Design Document: Agentic Profile Matching System

This document outlines the detailed architecture, system components, state design, and workflow for the **Agentic Profile Matching System** built on **LangGraph**.

---

## 1. System Architecture Overview

The system follows a modular, agentic architecture powered by LangGraph, where state is preserved across conversational turns, and decision-making is delegated to specialized LLM-driven nodes and tool integrations.

```mermaid
graph TB
    subgraph Frontend [User Interface Layer]
        CLI[Terminal CLI Interface: cli.py]
    end

    subgraph AgentOrchestrator [LangGraph Orchestration Layer]
        State[(Agent State)]
        Graph[State Graph Engine]
    end

    subgraph LLMAndTools [AI & Tool Integration Layer]
        LLM[LLM Engine: Groq (Llama 3)]
        VectorDB[(RAG Vector Store: Resume Embeddings)]
    end

    CLI <--> Graph
    Graph <--> State
    Graph --> LLM
    Graph --> VectorDB
```

---

## 2. Agent State Design

The core of the LangGraph agent is a persistent, centralized state. It is defined as a Python `TypedDict` (or Pydantic model) that carries metadata and data across all graph transitions.

### State Schema Details

```python
from typing import TypedDict, List, Dict, Any
from langchain_core.messages import BaseMessage

class JobRequirement(TypedDict):
    must_have: List[str]
    nice_to_have: List[str]

class CandidateMatch(TypedDict):
    candidate_id: str
    name: str
    overall_score: float
    strengths: List[str]
    gaps: List[str]
    match_reasoning: str
    rank: int

class AgentState(TypedDict):
    # Core state items
    messages: List[BaseMessage]               # Conversation history
    job_description: str                      # Raw job description text
    requirements: JobRequirement              # Parsed structure of requirements
    candidates: List[CandidateMatch]          # Current shortlist and metrics
    previous_rankings: Dict[str, int]         # Cache of candidate_id -> rank for explanation
    feedback: str                             # Stores active human feedback or refinement instructions
    current_step: str                         # Traces current execution node in the pipeline
```

---

## 3. LangGraph Workflow (State Machine Nodes)

The agent workflow consists of structured nodes that process input, execute tools, query LLMs, and modify the state.

```mermaid
stateDiagram-v2
    [*] --> ParseJD
    ParseJD --> ExtractRequirements
    ExtractRequirements --> SearchResumes
    SearchResumes --> RankCandidates
    RankCandidates --> GenerateReport
    GenerateReport --> HumanFeedbackLoop
    HumanFeedbackLoop --> SearchResumes : Refinement Request
    HumanFeedbackLoop --> [*] : Approved
```

### Detailed Node Responsibilities

1. **`ParseJD` (Parse Job Description):**
   - Receives raw text from the user or reads a JD file.
   - Cleans and prepares text for tokenization.

2. **`ExtractRequirements` (Extract Requirements):**
   - Calls the `extract_requirements(jd)` tool.
   - Saves classified requirements (`must_have` vs `nice_to_have`) into the state.

3. **`SearchResumes` (Search Resumes):**
   - Uses the `RAG Search Tool` to fetch candidates matching the criteria.
   - Conducts keyword matching and semantic embedding-based queries against the Vector database.

4. **`RankCandidates` (Rank Candidates):**
   - Performs a deep analysis of candidates.
   - Compares previous ranking history to identify ranking changes and attributes reasoning.
   - Stores candidate list with scores, strengths, gaps, and rankings.

5. **`GenerateReport` (Generate Match Report):**
   - Synthesizes findings into a structured report.
   - Optionally calls `compare_candidates` or `generate_interview_questions` tools.

6. **`HumanFeedbackLoop` (Interactive State):**
   - Suspends automatic execution to wait for user input or approval.
   - Triggers dynamic re-evaluation upon query updates.

---

## 4. Component and Tool Specifications

### A. RAG Search Tool (Resume Retrieval)
- **Vector DB:** FAISS, Chroma, or similar vector store storing pre-embedded candidate resumes.
- **Embeddings Model:** Text embeddings matching the LLM provider.
- **Search Logic:**
  - Hybrid search combining semantic similarity scores with keyword metadata filtering (e.g., specific languages or frameworks).

### B. Specialized Match Tools

#### 1. `extract_requirements(jd: str) -> Dict[str, Any]`
- **Goal:** Classify JD expectations.
- **Output Structure:**
  ```json
  {
    "must_have": ["React.js", "3+ years of experience"],
    "nice_to_have": ["Next.js", "Docker", "TypeScript"]
  }
  ```

#### 2. `compare_candidates(candidate_ids: List[str]) -> str`
- **Goal:** Side-by-side comparison.
- **Output:** Markdown table highlighting relative strengths, experience levels, and target gaps.

#### 3. `generate_interview_questions(candidate_id: str) -> List[str]`
- **Goal:** Create tailored, hyper-specific screening questions.
- **Input Context:** Selected Candidate Match Profile + Extracted JD Requirements.
- **Focus:** Probing gaps identified in the candidate's profile.

---

## 5. Iterative Refinement & Ranking Explainer

To handle interactive adjustments (e.g., *"Find candidates with Python instead of React"*), the system implements a rank explanation delta logic:

1. **State Snapshotting:** Before re-evaluating, the current rankings are archived in `previous_rankings`.
2. **Re-Ranking:** Candidates are re-evaluated using the updated JD requirements state.
3. **Delta Analysis:**
   - For each candidate, calculate `rank_difference = new_rank - old_rank`.
   - Use LLM to summarize why the score changed (e.g., *"Candidate X doesn't have Python listed in their resume, leading to a drop of 2 positions."*).

---

## 6. Multi-Round Screening Pipeline

The pipeline implements three screening rounds to optimize both speed and cost-effectiveness:

| Round | Focus | Size | Implementation Details |
|---|---|---|---|
| **Round 1: Initial Filtering** | Embedding Search & Index Matching | 100 → 10 | Fast semantic search over vector database + simple constraint checking. |
| **Round 2: Deep Match Analysis** | LLM Candidate Assessment | 10 → 3 | Detailed review of top candidates, matching resume highlights to must-haves/nice-to-haves. |
| **Round 3: Recommendation** | Synthesis & Interview prep | 3 → Final | Generate detailed match profiles, side-by-side comparative matrices, and interview prompts. |
