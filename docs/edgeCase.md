# Edge Cases & Mitigation Strategies: Agentic Profile Matching System

This document consolidates potential edge cases, unexpected user behaviors, and failure modes that could occur in the **Agentic Profile Matching System**, along with the corresponding mitigation strategies.

---

## 1. Job Description (JD) Parsing & Extraction Edge Cases

| Edge Case | Impact | Mitigation Strategy |
|:---|:---|:---|
| **Empty or Extremely Short JD Input** | The extraction node fails or yields blank must-have/nice-to-have parameters. | Implement input validation checks at the `ParseJD` node. Reject inputs under 50 characters and prompt the user to provide a valid JD. |
| **Unrealistic Requirements** | E.g., *"Requires 10 years of experience with Llama 3"* (Llama 3 was released in 2024). | Add a sanity-check layer in the `ExtractRequirements` tool. Flag chronological discrepancies or impossible years of experience (relative to technology release dates) and report them as "Warnings" in the generated JD summary. |
| **Unsupported File Formats / OCR Failures** | JDs uploaded as images or corrupted PDFs fail to parse. | Use robust fallback libraries (e.g., `pypdf`, `pdfplumber`) and implement OCR capabilities (e.g., `pytesseract`) if text extraction yields empty lists. Return a user-friendly error requesting a clean text file. |
| **Too Many Extracted Requirements** | An LLM extracts 30+ "must-have" skills, leading to a candidate filter that matches nobody. | Restrict the `extract_requirements` tool's system instructions to limit "must-haves" to a maximum of 5–7 core skills, shifting secondary requirements to the "nice-to-have" category. |

---

## 2. RAG Resume Retrieval (Vector DB Search) Edge Cases

| Edge Case | Impact | Mitigation Strategy |
|:---|:---|:---|
| **Zero Candidate Matches** | No candidates in the database pass the initial vector similarity threshold. | If semantic similarity scores are below a minimum cut-off (e.g., `< 0.3`), relax retrieval constraints (e.g., search using nice-to-haves instead of strictly must-haves) and notify the user: *"No exact matches found. Showing partial matches."* |
| **Multi-Column & Non-Standard Resume Layouts** | Traditional parsers read columns horizontally, mixing separate sections and ruining context. | Implement layout-aware document chunking (e.g., using layout models or PyMuPDF's block-by-block text extraction) to ensure experiences, dates, and skills remain grouped. |
| **Synonym & Keyword Misses** | A search for "Java Developer" misses candidates listing "J2EE" or "JDK" but not the word "Java". | Use hybrid search: combine semantic vector embeddings (which handle semantic meaning) with BM25 keyword matching that expands search terms using a synonym dictionary (e.g., React $\leftrightarrow$ React.js $\leftrightarrow$ ReactJS). |
| **Oversized or Multi-Resume Uploads** | Large files block indexing processes, resulting in timeouts. | Enforce file size limits (e.g., maximum 10MB per resume) and perform file type validation prior to ingestion. Process indexing in a background task queue. |

---

## 3. LLM Ranking & Evaluation Edge Cases

| Edge Case | Impact | Mitigation Strategy |
|:---|:---|:---|
| **Hallucinated Match Reasoning** | The LLM states a candidate has a skill simply because it was in the JD, despite not being in the resume. | Use **Retrieval-Augmented Verification**: Instruct the evaluator prompt to cite direct quotes or references from the resume when justifying a match score. Reject rankings that lack direct evidence. |
| **Exact Score Ties** | Multiple candidates receive identical match percentages. | Implement a deterministic secondary sorting key (e.g., chronological years of experience, or number of matching "nice-to-have" criteria) to avoid unstable list ordering. |
| **Context Window Exceeded** | The user requests deep analysis of 20+ resumes simultaneously, exceeding the Groq model context length. | Limit the LLM deep analysis to the top 10 candidates selected during the Round 1 vector search funnel. Process candidates individually or in mini-batches rather than feeding all 10 resumes in a single prompt. |
| **Groq API Rate Limits (429 Errors)** | Token/Request limits hit mid-evaluation. | Implement robust backoff and retry decorators (e.g., `tenacity` library) in `llm_factory.py`. Cache evaluation results for previously analyzed resumes. |

---

## 4. Conversational Interface & Refinement Edge Cases

| Edge Case | Impact | Mitigation Strategy |
|:---|:---|:---|
| **Contradictory User Feedback** | E.g., *"Only find candidates with React"* followed by *"Filter out anyone who knows React"*. | Maintain an explicit audit log of requirements in the state. If feedback directly conflicts with current must-haves, prompt the user for clarification before running search nodes. |
| **Infinite Loop Refinements** | Endless re-ranking loops grow state history indefinitely, leading to memory bloat. | Cap the state messages history (e.g., keep only the last 15 messages) or compress earlier turns into a summarized state. Monitor for rapid, circular modifications to rankings. |
| **Jailbreak and Off-Topic Prompts** | User queries unrelated to recruitment (e.g., asking for code hacks, recipes, or system prompts). | Implement input guardrails (e.g., system prompts instructing the agent to politely decline off-topic queries) and analyze incoming queries with a lightweight intent classification router. |
| **Thread State Serialization Failures** | Multi-user environments overwrite checkpointers. | Design thread sessions with UUIDs. Save checkpoint data using isolated thread scopes in the LangGraph Sqlite saver database. |

---

## 5. Multi-Round Screening Edge Cases

| Edge Case | Impact | Mitigation Strategy |
|:---|:---|:---|
| **Funnel Collapse** | Round 1 (Fast Filter) returns 0 candidates, blocking subsequent deep analysis and recommendations. | Allow the workflow to dynamically expand the vector search retrieval limit (e.g., from top 10 to top 20) or lower the similarity threshold if initial results are empty. |
| **Borderline Candidate Elimination** | High-potential candidates missing one non-critical "must-have" are rejected early. | Implement a fuzzy match score instead of a binary Boolean filter. Keep a margin (e.g., top 10% of failing candidates) for manual review or let the agent flag them as "Borderline / High Potential". |
| **Homogeneous Shortlists** | The top 10 candidates are identical profiles, lacking diverse skillsets the user requested. | Implement a diversity re-ranking pass: penalize candidates who are overly similar to higher-ranked profiles in the list to surface alternative skill paths. |
