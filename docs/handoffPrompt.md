# Handoff Prompt — Production-Readiness Pass

> **⚠ HISTORICAL DOCUMENT.** This captured a single production-readiness handoff
> and is deliberately *not* kept current — the details below (77 tests, an 8-item
> menu, an unwired logging module) describe the project as it was at that moment.
> For the current state see `README.md`. Retained because the *Post-implementation
> review* at the end records defects worth not repeating.
>
> **STATUS at the time: Tier 1 COMPLETE.** This pass was executed and then reviewed. All Tier-1
> items are done and verified; the review found and fixed four defects introduced
> during it (see *Post-implementation review* at the end). Baseline is now
> **83 tests passing, 0 ruff errors, 0 pyright errors**. What remains is Tier 2,
> which is explicitly "raise with the user, do not unilaterally implement".

> Paste this whole file as the opening prompt for the agent picking up the work.
> It is written to be read cold, with no access to the prior conversation.

---

## Your task

Take the **Shortlist** project to production readiness. A prior agent completed a
full validation-and-fix pass (Critical / Intermediate / Minor buckets), a
performance pass, and a UI pass. The production-readiness pass was **started and
interrupted** — see *Work in flight* below before doing anything else.

---

## Project

**Shortlist** — an Agentic Profile Matching System. A recruiter pastes a job
description; the system extracts must-have/nice-to-have criteria, retrieves
candidates from a FAISS resume index, scores and ranks them with an LLM, explains
rank changes across refinement rounds, and answers questions about the shortlist.

- **Path:** `/Users/esvarnatarajan/Desktop/Airtribe/Projects/Agentic-Profile-Matching-System`
- **Stack:** Python 3.11.4, LangGraph, FAISS (`langchain-community`), Groq (`llama-3.3-70b-versatile`), `sentence-transformers` (`all-MiniLM-L6-v2`), `rich` for the terminal UI
- **Interface:** interactive CLI, `python3 -m src.cli` (8-item menu)
- **Origin:** an Airtribe assignment. `docs/problemStatement.md` is the graded
  spec — read it before changing behaviour. It is **not** a deployed service:
  single user, local, free-tier API key.

### Layout

```
config/settings.py        Pydantic settings; require_api_key() validates lazily
src/cli.py                Menu loop, progress reporting, session transcript
src/theme.py              Terminal palette, width cap, accessibility modes
src/display.py            Shared score/rank formatting + rich renderers
src/logging_config.py     NEW, NOT YET WIRED UP — see "Work in flight"
src/agents/graph.py       LangGraph state machine
src/agents/state.py       AgentState TypedDict
src/agents/nodes.py       Pipeline nodes + batched evaluation
src/agents/explainer.py   Rank-delta maths + batched rank-shift explanations
src/services/rag_search.py   FAISS index, resume parsing, caches, singleton
src/services/llm_factory.py  LLM construction, retry/backoff, token limiting
src/tools/                jd_extractor, comparer, question_gen, qa, exporter
scripts/ingest_resumes.py Builds the FAISS index
scripts/entrypoint.sh     Container entrypoint; ingests if no index present
tests/                    77 tests, all passing
```

---

## Current state

**Baseline: 77 tests passing.** Run this first and confirm before changing
anything:

```bash
python3 -m pytest -q
```

Measured performance (0.35s simulated LLM latency):

| | Value |
|---|---|
| Requests, initial JD run | 2 |
| Requests, refinement round | 2 |
| JD + one refinement | 4 requests total |
| Resume disk reads per run | 23 (29 more served from cache) |
| Suite runtime | ~15s |

---

## Work in flight — read this first

`src/logging_config.py` **was just created but nothing imports it.** The suite is
green because the file is inert. Your first job is to finish that work:

1. The file provides `get_logger(name)` and `configure_logging()`. It is
   env-driven: `SHORTLIST_LOG_LEVEL`, `SHORTLIST_LOG_FILE`, `SHORTLIST_LOG_FORMAT`
   (`plain`/`json`). Review it and change it freely if you disagree with the design.
2. **Convert the 24 remaining library-layer `print()` calls to logger calls.**
   Find them with:
   ```bash
   grep -rn --include="*.py" "^\s*print(" src/services src/agents src/tools scripts
   ```
3. **Critical distinction:** `console.print(...)` in `src/cli.py` and
   `src/display.py` is the *rendered user interface* and must stay exactly as it
   is. Only bare `print()` in the **library layer** (`src/services`, `src/agents`,
   `src/tools`, `scripts`) becomes logging.

**Why this matters (it is a real defect, not tidying):** library diagnostics
currently go to stdout, where they interleave with rendered report tables and
corrupt piped output. `"Loaded existing vector store from ./data/vector_store"`
appears in the middle of the UI, and `test_cli.sh` redirects stdout to
`tests/cli_test_output.txt`, so those lines pollute the captured transcript.
Logs must go to **stderr**; stdout belongs to the interface.

---

## Remaining scope

### Tier 1 — do these

1. **Finish the logging migration** (above).

1b. **Fix the `get_rag_service()` race condition — confirmed, reproducible.**
   `src/cli.py::warm_start()` loads the RAG service in a background thread while
   the main thread may call `get_rag_service()` concurrently. The singleton in
   `src/services/rag_search.py` is an unguarded check-then-set:

   ```python
   if _rag_service is None:
       _rag_service = RAGSearchService()   # both threads reach here
   return _rag_service
   ```

   Reproduced: `RAGSearchService` is constructed **twice** (`['warm-start',
   'MainThread']`), the embedding model loads twice (~5s each), and the racing
   caller receives a *different* instance than the one that ends up stored —
   so the query cache and resume-text cache are silently split across two
   objects. Visible symptom: `"Loaded existing vector store"` printed twice
   during a normal run.

   Fix with double-checked locking under a `threading.Lock`, and add a test that
   starts N threads and asserts exactly one construction and one shared identity.
   This bug was introduced by the warm-start optimisation and is not covered by
   any existing test.

2. **Pin dependencies.** `requirements.txt` is entirely `>=` constraints, so a
   breaking LangChain release silently breaks the build — the single biggest
   reproducibility risk here. Produce a locked set (`requirements.lock` via
   `pip freeze`, or pinned `==` with a documented upgrade path). Keep the
   human-readable `requirements.txt` grouped and commented as it is now.

3. **Add `pyproject.toml`.** Package metadata, `requires-python = ">=3.11"`, a
   `shortlist = "src.cli:main"` console entry point, and tool config (`pytest`,
   and `ruff` if you add linting). There is no packaging of any kind today.

4. **Index/embedding-model compatibility guard — a real silent-corruption bug.**
   `data/vector_store/` records nothing about how it was built. If someone changes
   `EMBEDDING_MODEL` in `.env` without re-running ingestion, one of two things
   happens: a dimension mismatch produces a cryptic FAISS error, or (worse) a
   same-dimension model loads fine and returns **silently wrong** rankings with no
   warning. Write a manifest (model name, embedding dimension, distance strategy,
   document count, timestamp) alongside the index at ingest time, validate it on
   load, and fail loudly with a clear "re-run ingestion" message on mismatch.
   Relevant code: `RAGSearchService.load_vector_store` / `ingest_resumes` in
   `src/services/rag_search.py`.

5. **Graceful shutdown.** `Ctrl-C` or EOF during any `input()` in `src/cli.py`
   currently dumps a `KeyboardInterrupt`/`EOFError` traceback. Catch both, exit
   cleanly with a message. Note `test_cli.sh` pipes input, so EOF handling is hit
   in normal automated use.

6. **A `doctor` / health-check command.** Validate: `.env` present and API key set,
   resumes directory populated, FAISS index present and manifest-compatible,
   embedding model loadable, and (optionally, behind a flag) a live Groq
   reachability probe. This is what someone runs when the CLI misbehaves.

7. **CI workflow.** `.github/workflows/` running the suite on 3.11 plus a lint
   step. Must run fully offline — the suite mocks the LLM, so no API key is
   needed; do not add one as a CI secret.

8. **`LICENSE`.** None exists. Ask the user which license rather than assuming.

### Tier 2 — raise with the user, do not unilaterally implement

- **The project is not a git repository at all.** `git rev-parse` fails. This is
  arguably the largest production-readiness gap. Offer `git init` plus a first
  commit — but **do not commit or push without explicit approval.**
- **`allow_dangerous_deserialization=True`** in `RAGSearchService.load_vector_store`.
  Required by LangChain's FAISS loader (it unpickles the docstore), but it means a
  malicious `index.pkl` is arbitrary code execution. Fine while the index is
  locally generated; document the trust boundary, and flag it if the index ever
  becomes a downloaded artifact.
- **PII.** `data/resumes/` holds names, emails and phone numbers. For anything
  resembling real recruiting use this is GDPR-relevant: retention, redaction in
  exports, and the fact that resume text is sent to a third-party LLM API. Raise
  it; do not silently add redaction, which would change matching behaviour.
- **Secret rotation.** `.env` holds a live Groq key (`gsk_Bz…`). It previously sat
  in a Docker build context. The user has been told to rotate it and has not
  confirmed. Remind, do not attempt to rotate it yourself.

---

## Constraints — do not violate these

1. **The user is on the Groq FREE TIER.** Request *count* is the binding
   constraint, not context size. **Do not parallelize LLM calls.** A previous pass
   deliberately replaced per-candidate calls with a single batched request
   (13 requests → 4 for a JD plus one refinement). `tests/test_batching.py` pins
   these counts and will fail if you regress it.

2. **Do not "fix" the batched evaluation back into a loop.** Resumes are tiny
   (median ~130 tokens, max 176), so the whole shortlist fits one prompt. The
   per-candidate path in `evaluate_candidates()` is an intentional *fallback* for
   short batch responses, not dead code.

3. **`console.print` in `cli.py`/`display.py` is UI.** Never convert it to logging.

4. **Do not weaken the theme degradation guard** in `src/theme.py`. On terminals
   reporting fewer than 256 colours, rich approximates the desaturated palette
   with the nearest basic ANSI code — and the nearest match for muted rose is
   *bright red*, the harshest colour a terminal emits. Such terminals fall back to
   mono deliberately. `tests/test_theme.py` pins this.

5. **Colour is never the only carrier of meaning.** Match strength uses `●◐○` and
   rank changes use `▲▼` alongside colour, for colour-blind users, `NO_COLOR`, and
   piped output.

6. **Do not rename the project directory.** The app is named "Shortlist" but the
   directory is still `Agentic-Profile-Matching-System`; renaming risks breaking
   the user's IDE state and paths. Ask first.

7. **Do not change graded behaviour without checking `docs/problemStatement.md`.**
   Notably, Part B requires the interface to answer *"Why did John rank higher
   than Jane?"* — `src/tools/qa.py` handles this by answering from existing state
   in one request, deliberately **without** re-running retrieval.

---

## Known landmines

- **`previous_rankings` must be snapshotted in `search_resumes_node`**, before it
  overwrites `state["candidates"]`. It was previously taken in
  `rank_candidates_node`, by which point the list had already been replaced with
  `rank=UNRANKED` records — so it was always empty and every `rank_delta` was
  `None`, silently disabling the ▲/▼ markers and the entire "Rank Shift
  Explanations" report section. `tests/test_rank_tracking.py` guards this.

- **`FAISS.save_local` persists only the index and docstore.** `distance_strategy`
  and `normalize_L2` are **not** saved and must be passed again at `load_local`,
  or the store silently reverts to Euclidean and produces out-of-range relevance
  scores. Both call sites already pass `DISTANCE_STRATEGY`; keep them in sync.

- **`tests/conftest.py` mocks the LLM by schema name.** If you add or rename a
  structured-output schema, update the mock. A prior pass added batching and the
  suite stayed green *while the batched path never executed* — the mock threw, and
  the fallback silently caught it. `tests/test_batching.py` now asserts on request
  counts specifically to catch that class of failure. **Assert on behaviour, not
  just shape.**

- **`docs/testScenarios.md` contains hand-written, inaccurate output.** Its scores
  (85%/80%/75%) do not match what the system produces (~76.7%/58.3%), and the
  candidate names differ. Menu 7 now exports real transcripts; regenerating this
  doc from an actual run is worthwhile and still outstanding.

---

## Verification

Every change must keep this green:

```bash
python3 -m pytest -q
```

- **77 passing** is the baseline; it should only go up.
- The suite runs fully offline (LLM mocked) but uses the **real** FAISS index and
  a real embedding model, so it needs `data/vector_store/` to exist. Rebuild with
  `python3 -m scripts.ingest_resumes` if missing.
- Add tests for everything you add. Prefer asserting on behaviour — request
  counts, emitted log streams, failure modes — over asserting that a key exists.

Manual checks worth running:

```bash
printf '6\n8\n' | python3 -m src.cli
```
```bash
SHORTLIST_THEME=light python3 -m src.cli
```
```bash
docker compose config --quiet
```

After the logging migration, confirm the separation actually holds — stdout should
carry only the rendered interface:

```bash
python3 -m src.cli < tests/cli_test_input.txt 2>/dev/null | grep -inE "vector store|cached search|Warning:"
```

That should print **nothing** once the migration is done. Today it prints the
vector-store load message **twice** (currently at output lines 22–23) — once for
the leak you are fixing, once more because of the race in item 1b.

Note: a shorter run such as `printf '6\n8\n' | python3 -m src.cli` will *not*
reproduce the leak. The CLI exits before the daemon warm-start thread finishes
loading, so nothing is printed. Use the full `tests/cli_test_input.txt` run above,
which actually ingests a JD.

Confirm the race is gone with:

```bash
python3 -c "
import sys, threading; sys.path.insert(0,'.')
from src.services import rag_search
n = []
orig = rag_search.RAGSearchService.__init__
rag_search.RAGSearchService.__init__ = lambda self,*a,**k: (n.append(1), orig(self,*a,**k))[1]
t = threading.Thread(target=rag_search.get_rag_service); t.start()
svc = rag_search.get_rag_service(); t.join()
print('constructions:', len(n), '| singleton consistent:', rag_search.get_rag_service() is svc)
"
```

Expected after the fix: `constructions: 1 | singleton consistent: True`.
Today it reports `constructions: 2 | singleton consistent: False`.

---

## Working style the user expects

- Verify claims by running things; report real output, not assumptions.
- State trade-offs plainly, including in code comments explaining *why*.
- Flag problems you find outside the requested scope rather than silently fixing
  or silently ignoring them.
- When a measurement contradicts a plan, say so and change the plan. (The
  free-tier finding inverted an earlier "parallelize everything" recommendation —
  batching turned out to be correct.)
- Ask before irreversible or outward-facing actions: commits, pushes, deletions,
  directory renames.


---

## Post-implementation review (completed)

The Tier-1 work was implemented, then independently reviewed. The suite was green
throughout — but green tests hid four real defects, because nothing exercised
`main()`:

| Defect | Impact |
|---|---|
| `import uuid` dropped from `src/cli.py` while `uuid.uuid4()` still called | **CLI crashed on startup with `NameError`** — the app was completely unusable |
| `render_leaderboard` missing from the `src.display` import block | `NameError` on every results render |
| Doctor's Groq probe referenced an undefined `res`; `llm` built but never invoked | Probe always failed, and never actually probed the API |
| CI had no ingest step, but `data/vector_store/` is gitignored | **CI would have failed on its first run** — several tests need the real index |

All four are fixed. Lessons that generalise:

* **A green suite is not proof the application runs.** There is still no test that
  imports and drives `main()`. Adding a smoke test that at minimum imports `src.cli`
  and renders the menu would have caught three of the four instantly.
* **`ruff`'s F-rules earn their keep.** F841 (assigned-but-never-used) is precisely
  the signature of the doctor bug. It is enabled; keep it enabled.
* **Type checking earns its keep.** All four bugs above were visible to pyright as
  `reportUndefinedVariable` before anything was run.

### Static analysis is now clean and enforced

`pyright` went 64 → 0 errors. Notable real fixes beyond the four above:

* `ChatGroq` was passed both field names *and* aliases (`groq_api_key` **and**
  `api_key`, `model_name` **and** `model`). Only the aliases are valid init
  parameters; passing both is redundant. `api_key` also wants `SecretStr`.
* `generate_ranking_explanation` compared a possibly-`None` `rank_delta` with `>`,
  a latent `TypeError`. Now guarded explicitly.
* `comparer` and `question_gen` returned `AIMessage.content` (`str | list`) as `str`.
  Both now coerce, matching what `qa.py` already did.
* `explainer` signatures take `Mapping`/`Sequence` so the `AgentState` TypedDicts
  are actually assignable.
* `test_flows.py` / `test_nodes.py` built `AgentState` dicts missing
  `ranking_history`. Now complete and annotated.

**Keep it clean.** CI runs `ruff check .` and the suite. Run both before finishing:

```bash
ruff check . && python3 -m pytest -q
```

`E501` (line-too-long) is deliberately disabled — this codebase is mostly LLM
prompt strings and pydantic `Field(description=...)` text, where hard-wrapping
costs more readability than it buys. The bug-catching F/W rules stay on.
