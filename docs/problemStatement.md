# Problem Statement: Agentic Profile Matching System

## Overview
Develop a highly intelligent, conversational, and autonomous **Agentic Profile Matching System** using **LangGraph**. The agent will act as an advanced recruitment assistant that parses job descriptions (JDs), searches resumes, ranks candidates, and facilitates multi-round screening and iterative refinement through a conversational feedback loop.

---

## Part A: Agent Architecture (40%)

### 1. Agent State Design
The agent must maintain a persistent state to track context throughout the lifecycle of the session. Key state requirements:
- **Conversation History:** Maintain context, user queries, feedback, and agent responses.
- **Job Requirements Understanding:** Store structured representations of extracted JD criteria (must-have vs. nice-to-have).
- **Candidate Shortlist & Reasoning:** Track the current subset of selected candidates along with the structured reasoning for their placement or ranking.

### 2. Agent Workflow (Graph Structure)
The flow of the agent is modeled as a state machine using LangGraph:

```mermaid
graph TD
    START([START]) --> ParseJD[Parse JD]
    ParseJD --> ExtractReqs[Extract Requirements]
    ExtractReqs --> SearchResumes[Search Resumes]
    SearchResumes --> RankCandidates[Rank Candidates]
    RankCandidates --> GenReport[Generate Report]
    GenReport --> FeedbackLoop{Human Feedback Loop}
    FeedbackLoop -- "Refined Criteria / Query" --> SearchResumes
    FeedbackLoop -- "Approved" --> END([END])
```

### 3. Tools Available to the Agent
The agent utilizes the following toolsets to perform its tasks:

- **File System Tools:** Full file management capabilities inherited from the LLM File System Assistant project.
- **RAG Search Tool:** Context-aware semantic resume retrieval powered by the RAG-Based Profile Matching project.
- **Specialized Match Tools:**
  - `extract_requirements(jd: str)`: Parses and classifies job descriptions into structured list of "must-have" vs. "nice-to-have" skills.
  - `compare_candidates(candidate_ids: list)`: Performs detailed head-to-head comparison between specified candidates.
  - `generate_interview_questions(candidate_id: str)`: Generates targeted, candidate-specific screening questions based on their profile and matching gaps.

---

## Part B: Interactive Features (30%)

### 1. Conversational Interface
Provide a natural language chat interface capable of handling dynamic queries, such as:
* *"Find me candidates with React and 3+ years experience"*
* *"Compare the top 3 matches side by side"*
* *"Why did John rank higher than Jane?"*

### 2. Iterative Refinement
Allow users to dynamically adjust requirements mid-conversation:
- Adapt the evaluation weightings or add new constraints on the fly.
- Trigger automatic re-ranking of the candidates when criteria change.
- Explain changes in rankings (e.g., *"John dropped to Rank 3 because we added Python as a must-have skill"*).

---

## Part C: Advanced Capabilities (30%)

### 1. Multi-Round Screening
Implement a funnel-based screening mechanism:
1. **Initial Screen:** Filter a large resume pool (e.g., top 10 from 100 resumes).
2. **Deep Analysis:** Conduct deep, multi-dimensional analysis on the top 10 candidates.
3. **Recommendation:** Generate final hire/no-hire recommendations with quantitative and qualitative backup.

### 2. Explainability
- Produce highly structured and detailed match reports.
- Highlight candidate-specific **strengths** and **gaps**.
- Provide actionable **improvement suggestions** for borderline or high-potential candidates.

---

## Submission Guidelines

Ensure your submission includes:
1. **LangGraph Implementation:** Source code for the core agent architecture (`matching_agent.py`).
2. **State Machine Diagram:** Visual representation of your LangGraph state machine.
3. **Chat Interface:** A CLI, Streamlit, or Gradio-based interface for interacting with the agent.
4. **Test Scenarios:** Documented logs for at least **5+ conversation flows** showing different use cases.
5. **Demo Video:** A **5-6 minute** video walking through the application, demonstrating agent reasoning, tools usage, and conversational refinement.
