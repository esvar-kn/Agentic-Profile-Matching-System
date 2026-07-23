import json
import os
import shutil
import sys
import threading
import uuid
from typing import List

from langchain_core.runnables import RunnableConfig

from rich import box
from rich.table import Table

from src.agents.graph import create_agent_graph
from src.display import (
    console,
    render_header,
    render_leaderboard,
    render_markdown,
    render_pool_search,
    render_requirements,
    render_resume,
)
from src.session import (
    add_note,
    get_notes,
    list_jds,
    list_sessions,
    open_checkpointer,
    save_jd,
)
from src.agents.nodes import clear_evaluation_cache
from src.services.rag_search import (
    RAGSearchService,
    find_resume_file,
    SUPPORTED_RESUME_EXTENSIONS,
    get_rag_service,
    reset_rag_service,
)
from src.tools.comparer import compare_candidates
from src.tools.exporter import (
    export_report,
    export_report_html,
    export_shortlist_csv,
    export_transcript,
)
from src.tools.qa import answer_shortlist_question, classify_intent
from src.tools.question_gen import generate_interview_questions
from config import settings

# Human-readable labels for each graph node, shown as the pipeline advances.
NODE_LABELS = {
    "parse_jd": "Parsing job description",
    "extract_requirements": "Extracting must-have and nice-to-have criteria",
    "search_resumes": "Searching resume index and screening the pool",
    "rank_candidates": "Evaluating shortlist against criteria",
    "generate_report": "Compiling match report",
}


def warm_start():
    """
    Loads the embedding model and FAISS index in the background at startup.

    This costs ~5s and used to happen on the first search, with the recruiter
    already waiting on results. Doing it while they type the JD hides it entirely.
    """
    def _warm():
        try:
            get_rag_service()
        except Exception:
            # A failure here is not fatal: the first real search surfaces it properly.
            pass

    thread = threading.Thread(target=_warm, daemon=True)
    thread.start()
    return thread


def run_pipeline(graph, config, initial_state=None):
    """
    Runs the graph, reporting each node as it completes.

    Uses stream_mode="updates" for progress and re-reads the final values from
    the checkpointer, so the caller still gets a complete state.
    """
    final_state = None
    with console.status("[warn]Starting pipeline...", spinner="dots") as status:
        for chunk in graph.stream(initial_state, config, stream_mode="updates"):
            for node_name in chunk:
                label = NODE_LABELS.get(node_name, node_name)
                status.update(f"[warn]{label}...")
                console.print(f"  [ok]✓[/ok] [muted]{label}[/muted]")
        final_state = graph.get_state(config).values
    return final_state


def run_doctor(probe_groq: bool = False) -> bool:
    """
    Runs a health check on system components and environment configuration.
    Returns True if all critical checks pass, False otherwise.
    """
    render_header("SYSTEM DOCTOR", "Health-check & diagnostics probe")
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold cyan")
    table.add_column("Component", style="bold white", width=25)
    table.add_column("Status", width=14)
    table.add_column("Details", style="dim")

    all_passed = True

    # 1. Environment & API key
    api_key = settings.GROQ_API_KEY
    if api_key and len(api_key.strip()) > 5:
        table.add_row(".env & Groq API Key", "[ok]✓ PASS[/ok]", f"Key configured ({len(api_key)} chars)")
    else:
        all_passed = False
        table.add_row(".env & Groq API Key", "[err]✗ FAIL[/err]", "GROQ_API_KEY missing or empty in .env")

    # 2. Resumes directory
    resumes_dir = settings.RESUMES_DIR
    if os.path.isdir(resumes_dir):
        files = [f for f in os.listdir(resumes_dir) if not f.startswith(".")]
        table.add_row("Resumes Directory", "[ok]✓ PASS[/ok]", f"Directory '{resumes_dir}' contains {len(files)} files")
    else:
        all_passed = False
        table.add_row("Resumes Directory", "[err]✗ FAIL[/err]", f"Directory '{resumes_dir}' missing")

    # 3. Vector DB & Manifest
    vector_db = settings.VECTOR_DB_PATH
    faiss_file = os.path.join(vector_db, "index.faiss")
    manifest_file = os.path.join(vector_db, "manifest.json")
    if os.path.exists(faiss_file):
        if os.path.exists(manifest_file):
            try:
                with open(manifest_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                saved_model = meta.get("embedding_model")
                if saved_model == settings.EMBEDDING_MODEL:
                    table.add_row("FAISS Vector Index", "[ok]✓ PASS[/ok]", f"Index present & compatible ({meta.get('document_count', '?')} docs)")
                else:
                    all_passed = False
                    table.add_row("FAISS Vector Index", "[err]✗ MISMATCH[/err]", f"Built with '{saved_model}', expected '{settings.EMBEDDING_MODEL}'")
            except Exception as e:
                all_passed = False
                table.add_row("FAISS Vector Index", "[err]✗ FAIL[/err]", f"Invalid manifest.json: {e}")
        else:
            table.add_row("FAISS Vector Index", "[warn]! WARNING[/warn]", "Index present but missing manifest.json")
    else:
        all_passed = False
        table.add_row("FAISS Vector Index", "[err]✗ FAIL[/err]", f"No index found at '{faiss_file}'. Run ingest_resumes.py")

    # 4. Embedding Model
    try:
        from src.services.rag_search import get_rag_service
        get_rag_service()
        table.add_row("Embedding Model", "[ok]✓ PASS[/ok]", f"Loaded model '{settings.EMBEDDING_MODEL}'")
    except Exception as e:
        all_passed = False
        table.add_row("Embedding Model", "[err]✗ FAIL[/err]", f"Failed loading embedding model: {e}")

    # 5. Optional Groq probe
    if probe_groq:
        try:
            from src.services.llm_factory import get_llm
            llm = get_llm(temperature=0.0)
            # Actually round-trip to the API; constructing the client alone
            # proves nothing about reachability, credentials or quota.
            res = llm.invoke("Reply with the single word: ok")
            res_text = str(getattr(res, "content", res))[:20].strip()
            table.add_row("Groq Reachability", "[ok]✓ PASS[/ok]", f"Live API probe successful ({res_text})")
        except Exception as e:
            all_passed = False
            table.add_row("Groq Reachability", "[err]✗ FAIL[/err]", f"API call failed: {e}")

    console.print(table)
    console.print()
    return all_passed


def run_ingestion(source_dir: str = "", force: bool = False) -> bool:
    """
    Rebuilds the resume index from within the running session.

    Two caches must be dropped afterwards or the new resumes stay invisible:

    * the RAG service singleton holds the previously loaded FAISS index in
      memory, so without a reset the session keeps searching the old one;
    * candidate evaluations are memoised on (candidate, requirements, feedback),
      which would serve a stale score for a resume whose text just changed.

    Returns True when the index is ready to use.
    """
    target = settings.RESUMES_DIR
    os.makedirs(target, exist_ok=True)

    if source_dir:
        source = os.path.expanduser(source_dir.strip())
        if not os.path.isdir(source):
            console.print(f"[err]Source folder not found: {source}[/err]\n")
            return False
        copied = 0
        for filename in sorted(os.listdir(source)):
            src_path = os.path.join(source, filename)
            if not os.path.isfile(src_path) or filename.startswith("."):
                continue
            if os.path.splitext(filename)[1].lower() not in SUPPORTED_RESUME_EXTENSIONS:
                console.print(f"[muted]  skipping unsupported file: {filename}[/muted]")
                continue
            shutil.copy2(src_path, os.path.join(target, filename))
            copied += 1
        if not copied:
            console.print(f"[warn]No supported resumes found in {source}.[/warn]")
            console.print(f"[muted]Supported: {', '.join(SUPPORTED_RESUME_EXTENSIONS)}[/muted]\n")
            return False
        console.print(f"[ok]Copied {copied} resume(s) into {target}[/ok]")

    try:
        with console.status("[warn]Indexing resumes (this can take ~15s)...", spinner="dots"):
            # validate_index=False: a model mismatch is exactly why you re-ingest,
            # and this run is about to replace the index anyway.
            service = RAGSearchService(validate_index=False)
            service.ingest_resumes(target, force=force)
    except Exception as e:
        console.print(f"[err]Ingestion failed: {e}[/err]\n")
        return False

    # Make the new index live for the rest of this session.
    reset_rag_service()
    clear_evaluation_cache()
    return True


def choose_session(saver) -> str:
    """
    Offers to resume a saved session, returning the thread_id to use.

    Sessions persist across restarts, so screening a role can span several
    sittings without losing the shortlist, rank history or refinements.
    """
    sessions = list_sessions(saver)
    if not sessions:
        return str(uuid.uuid4())

    console.print("[heading]Saved sessions[/heading]")
    table = Table(box=box.SIMPLE_HEAD, header_style="heading",
                  border_style="rule.line", padding=(0, 1), pad_edge=False)
    table.add_column("#", justify="right", width=3)
    table.add_column("Job description", style="brand")
    table.add_column("Shortlist", justify="right", width=9)
    table.add_column("Top match", style="muted")
    table.add_column("Updated", style="muted", width=16)

    for i, s in enumerate(sessions, start=1):
        table.add_row(str(i), s["summary"], str(s["candidate_count"]),
                      s["top_candidate"] or "-", s["updated_at"][:16])
    console.print(table)
    console.print("[muted]Enter a number to resume, or press Enter for a new session.[/muted]")

    choice = input("Resume session #: ").strip()
    if not choice:
        return str(uuid.uuid4())
    try:
        picked = sessions[int(choice) - 1]
    except (ValueError, IndexError):
        console.print("[warn]Not a listed session — starting a new one.[/warn]\n")
        return str(uuid.uuid4())

    console.print(f"[ok]Resumed session: {picked['summary']}[/ok]\n")
    return picked["thread_id"]


def pick_candidate(candidates: List[dict], prompt: str = "Select candidate #: "):
    """Prompts for a 1-based shortlist position, returning the candidate or None."""
    if not candidates:
        console.print("[err]No candidates in the shortlist yet. Run option 1 first.[/err]\n")
        return None
    for i, cand in enumerate(candidates, start=1):
        console.print(f"  {i}. {cand['name']} "
                      f"[muted]({cand.get('recommendation') or 'unscored'})[/muted]")
    raw = input(prompt).strip()
    try:
        position = int(raw)
    except ValueError:
        console.print(f"[err]'{raw}' is not a number.[/err]\n")
        return None
    if not 1 <= position <= len(candidates):
        console.print(f"[err]Pick a number between 1 and {len(candidates)}.[/err]\n")
        return None
    return candidates[position - 1]


def show_candidate_resume(candidate: dict):
    """Renders a candidate's full resume text plus any saved notes."""
    path = find_resume_file(candidate["candidate_id"])
    if not path:
        console.print(f"[err]Resume file for {candidate['name']} not found.[/err]\n")
        return
    text = get_rag_service().parse_resume(path)
    render_resume(candidate["name"], candidate["candidate_id"], text,
                  notes=get_notes(candidate["candidate_id"]))


def print_menu():
    console.print("[heading]Shortlist — main menu[/heading]")
    console.print("1. Ingest Job Description (Parser & Initial Match)")
    console.print("2. Criteria Management & Re-Rank (Parameters Refinements)")
    console.print("3. Compare Top 3 Candidates (Side-by-Side Matrix)")
    console.print("4. Generate Screening Questions for Lead Match")
    console.print("5. Ask or Refine (Conversational agent)")
    console.print("6. Candidate Detail (resume / notes / reject)")
    console.print("7. Search Resume Pool (no JD, no API cost)")
    console.print("8. Show Database Pool Directory")
    console.print("9. Ingest / Refresh Resume Bank")
    console.print("10. Export Report / Shortlist / Transcript")
    console.print("11. System Doctor / Health Check")
    console.print("12. Exit CLI")
    console.print("[muted]" + "-" * 40 + "[/muted]")

def read_job_description() -> str:
    """
    Collects a JD, either from a file path or pasted inline.

    Accepting a path avoids the paste mode's failure case: a blank line inside a
    pasted JD silently truncates everything after it.
    """
    console.print("Enter a [bold]file path[/bold], or paste the JD directly "
                  "(finish with a line containing only [bold]END[/bold]):")
    first = input().strip()

    if first and os.path.isfile(os.path.expanduser(first)):
        path = os.path.expanduser(first)
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                text = handle.read().strip()
            console.print(f"[ok]Loaded {len(text)} characters from {path}[/ok]")
            return text
        except OSError as e:
            console.print(f"[err]Could not read {path}: {e}[/err]")
            return ""

    lines = [first] if first else []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _last_report(final_state) -> str:
    """Extracts the Markdown report from the most recent agent message."""
    messages = final_state.get("messages", [])
    return messages[-1].content if messages else "No report generated."


def show_results(final_state, header: str):
    """Renders the leaderboard and full report for a completed run."""
    candidates = final_state.get("candidates", [])
    render_leaderboard(candidates)

    console.print()
    render_header(header)
    render_markdown(_last_report(final_state))
    return candidates


def main():
    render_header("Shortlist", "Agentic profile matching for recruiters")
    # Load the embedding model while the recruiter reads the menu.
    warm_start()

    # A SQLite checkpointer keeps sessions across restarts, so screening a role
    # can span several sittings without losing the shortlist or rank history.
    saver = open_checkpointer()
    graph = create_agent_graph(checkpointer=saver)
    thread_id = choose_session(saver)
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    # Application state
    job_description = ""
    extracted_must = []
    extracted_nice = []
    candidates = []
    last_report = ""
    excluded: List[str] = []
    # Every query/response pair this session, for transcript export.
    transcript = []

    # Rehydrate the in-memory view from a resumed session.
    try:
        restored = graph.get_state(config).values
    except Exception:
        restored = {}
    if restored:
        job_description = restored.get("job_description", "")
        reqs = restored.get("requirements") or {}
        extracted_must = list(reqs.get("must_have", []))
        extracted_nice = list(reqs.get("nice_to_have", []))
        candidates = restored.get("candidates", []) or []
        excluded = list(restored.get("excluded_candidates") or [])
        messages = restored.get("messages") or []
        last_report = messages[-1].content if messages else ""
        if candidates:
            console.print(f"[muted]Restored {len(candidates)} candidate(s)"
                          f"{f', {len(excluded)} rejected' if excluded else ''}.[/muted]")
            render_leaderboard(candidates)
            console.print()

    try:
        while True:
            print_menu()
            choice = input("Select directive code (1-12): ").strip()

            if choice == "1":
                render_header("JD INTAKE")

                # Offer the saved library first: recurring roles should not be
                # re-typed or re-pasted every time.
                saved = list_jds()
                jd = ""
                if saved:
                    console.print("[heading]Saved job descriptions[/heading]")
                    for i, entry in enumerate(saved, start=1):
                        console.print(f"  {i}. [brand]{entry['name']}[/brand] "
                                      f"[muted]{entry['preview']}[/muted]")
                    console.print("[muted]Enter a number to reuse one, "
                                  "or press Enter to supply a new JD.[/muted]")
                    pick = input("Reuse saved JD #: ").strip()
                    if pick:
                        try:
                            jd = saved[int(pick) - 1]["text"]
                            console.print(f"[ok]Loaded '{saved[int(pick) - 1]['name']}'[/ok]\n")
                        except (ValueError, IndexError):
                            console.print("[warn]Not a listed entry — enter a new JD.[/warn]")

                if not jd:
                    jd = read_job_description()
                if not jd:
                    console.print("[err]Error: Job description cannot be empty.[/err]\n")
                    continue

                job_description = jd

                if not saved or jd not in [e["text"] for e in saved]:
                    keep = input("Save this JD for reuse? Name (blank to skip): ").strip()
                    if keep:
                        path = save_jd(keep, jd)
                        if path:
                            console.print(f"[ok]✓ Saved to {path}[/ok]")

                try:
                    initial_state = {
                        "messages": [],
                        "job_description": job_description,
                        "requirements": {"must_have": [], "nice_to_have": []},
                        "candidates": [],
                        "previous_rankings": {},
                        "ranking_history": {},
                        "feedback": "",
                        "current_step": "",
                        # Rejections carry across a new JD in the same session.
                        "excluded_candidates": excluded,
                    }
                    final_state = run_pipeline(graph, config, initial_state)

                    extracted_must = final_state["requirements"]["must_have"]
                    extracted_nice = final_state["requirements"]["nice_to_have"]

                    console.print("\n[ok]✓ Requirements extracted[/ok]")
                    render_requirements(extracted_must, extracted_nice)
                    console.print()

                    candidates = show_results(final_state, "MATCHING REPORT")
                    last_report = _last_report(final_state)
                    transcript.append({"kind": "Initial JD Ingestion",
                                       "query": job_description, "response": last_report})

                except Exception as e:
                    console.print(f"[err]Error during ingestion parsing: {e}[/err]\n")

            elif choice == "2":
                if not job_description:
                    console.print("[err]Please ingest a Job Description (Option 1) first.[/err]\n")
                    continue

                render_header("CRITERIA MANAGEMENT & ADJUSTMENT")
                render_requirements(extracted_must, extracted_nice)
                console.print("\nOptions:")
                console.print("a. Add Must-Have skill")
                console.print("b. Add Nice-to-Have skill")
                console.print("c. Delete Must-Have skill")
                console.print("d. Delete Nice-to-Have skill")
                console.print("e. Run Update & Re-Rank")
                console.print("f. Cancel")

                sub_choice = input("Select sub-choice (a-f): ").strip().lower()

                if sub_choice == "a":
                    val = input("Enter new Must-Have: ").strip()
                    if val:
                        extracted_must.append(val)
                elif sub_choice == "c":
                    if not last_report:
                        console.print("[err]No report generated yet.[/err]\n")
                        continue
                    target = input("Output path (blank for default): ").strip() or None
                    path = export_report_html(last_report, destination=target)
                    console.print(f"[ok]✓ HTML report written to {path}[/ok]\n")
                elif sub_choice == "b":
                    val = input("Enter new Nice-to-Have: ").strip()
                    if val:
                        extracted_nice.append(val)
                elif sub_choice == "c":
                    delete_from_list(extracted_must, "Must-Have")
                elif sub_choice == "d":
                    delete_from_list(extracted_nice, "Nice-to-Have")
                elif sub_choice == "e":
                    try:
                        update_data = {
                            "requirements": {
                                "must_have": [s.strip() for s in extracted_must if s.strip()],
                                "nice_to_have": [s.strip() for s in extracted_nice if s.strip()]
                            },
                            "feedback": "Recruiter modified criteria parameters via CLI."
                        }
                        graph.update_state(config, update_data)
                        final_state = run_pipeline(graph, config)

                        console.print("\n[ok]✓ Re-ranking completed[/ok]")
                        candidates = show_results(final_state, "RE-RANKING REPORT")
                        last_report = _last_report(final_state)
                        transcript.append({
                            "kind": "Criteria Refinement",
                            "query": f"Must-have: {', '.join(extracted_must)} | "
                                     f"Nice-to-have: {', '.join(extracted_nice)}",
                            "response": last_report,
                        })

                    except Exception as e:
                        console.print(f"[err]Error running re-rank loop: {e}[/err]\n")

            elif choice == "3":
                if not candidates:
                    console.print("[err]No candidates evaluated yet. Run option 1 first.[/err]\n")
                    continue

                render_header("COMPARE TOP CANDIDATES")
                top_ids = [c["candidate_id"] for c in candidates[:3]]
                console.print(f"Comparing: {', '.join(c['name'] for c in candidates[:3])}")
                try:
                    with console.status("[warn]Generating comparison matrix...", spinner="dots"):
                        comparison = compare_candidates(top_ids)
                    console.print()
                    render_markdown(comparison)
                    console.print()
                    transcript.append({
                        "kind": "Side-by-Side Comparison",
                        "query": f"Compare: {', '.join(c['name'] for c in candidates[:3])}",
                        "response": comparison,
                    })
                except Exception as e:
                    console.print(f"[err]Failed to generate matrix: {e}[/err]\n")

            elif choice == "4":
                if not candidates:
                    console.print("[err]No candidates evaluated yet. Run option 1 first.[/err]\n")
                    continue

                lead_cand = candidates[0]
                render_header(f"SCREENING QUESTIONS: {lead_cand['name']}")
                try:
                    with console.status("[warn]Compiling screening questions...", spinner="dots"):
                        questions = generate_interview_questions(lead_cand["candidate_id"], job_description)
                    console.print()
                    render_markdown(questions)
                    console.print()
                    transcript.append({
                        "kind": "Screening Questions",
                        "query": f"Generate screening questions for {lead_cand['name']}",
                        "response": questions,
                    })
                except Exception as e:
                    console.print(f"[err]Failed to generate questions: {e}[/err]\n")

            elif choice == "5":
                if not job_description:
                    console.print("[err]Please ingest a Job Description first.[/err]\n")
                    continue

                render_header("ASK OR REFINE")
                console.print("Ask about the shortlist — [muted]'Why did Bob rank higher than Alice?'[/muted]")
                console.print("Or refine it — [muted]'prioritise Kubernetes depth'[/muted]")
                console.print("[muted]Prefix with 'ask:' or 'refine:' to force a mode. "
                              "Type 'exit' or 'back' to return.[/muted]")
                while True:
                    query = input("\nshortlist \u203a ").strip()
                    if not query:
                        continue
                    if query.lower() in ("exit", "back"):
                        break

                    # Explicit prefixes override the heuristic when it guesses wrong.
                    lowered = query.lower()
                    if lowered.startswith("ask:"):
                        intent, query = "question", query[4:].strip()
                    elif lowered.startswith("refine:"):
                        intent, query = "refinement", query[7:].strip()
                    else:
                        intent = classify_intent(query)

                    if not query:
                        continue

                    try:
                        if intent == "question":
                            # Answered from existing state: no re-retrieval, one request,
                            # and the ranking being asked about cannot shift underneath.
                            console.print("[muted]→ answering from the current shortlist[/muted]")
                            with console.status("[warn]Thinking...", spinner="dots"):
                                answer = answer_shortlist_question(
                                    query, candidates, {"must_have": extracted_must,
                                                        "nice_to_have": extracted_nice})
                            console.print()
                            render_markdown(answer)
                            transcript.append({"kind": "Question", "query": query, "response": answer})
                        else:
                            console.print("[muted]→ refining criteria and re-ranking[/muted]")
                            graph.update_state(config, {"feedback": query})
                            final_state = run_pipeline(graph, config)
                            candidates = show_results(final_state, "REFINED RESULTS")
                            last_report = _last_report(final_state)
                            transcript.append({"kind": "Refinement", "query": query,
                                               "response": last_report})
                    except Exception as e:
                        console.print(f"[err]Error: {e}[/err]")

            elif choice == "6":
                render_header("CANDIDATE DETAIL")
                if not candidates:
                    console.print("[err]No shortlist yet. Run option 1 first.[/err]\n")
                    continue

                console.print("a. View full resume")
                console.print("b. Add a note")
                console.print("c. Reject candidate and re-rank")
                console.print("d. Cancel")
                sub_choice = input("Select sub-choice (a-d): ").strip().lower()

                if sub_choice == "a":
                    cand = pick_candidate(candidates)
                    if cand:
                        show_candidate_resume(cand)

                elif sub_choice == "b":
                    cand = pick_candidate(candidates)
                    if cand:
                        note = input("Note: ").strip()
                        if add_note(cand["candidate_id"], note):
                            console.print(f"[ok]✓ Note saved for {cand['name']} "
                                          f"(persists across sessions).[/ok]\n")
                        else:
                            console.print("[err]Empty note — nothing saved.[/err]\n")

                elif sub_choice == "c":
                    cand = pick_candidate(candidates, "Reject candidate #: ")
                    if cand:
                        confirm = input(f"Reject {cand['name']} and re-rank? [y/N]: ").strip().lower()
                        if confirm != "y":
                            console.print("[muted]Cancelled.[/muted]\n")
                            continue
                        excluded.append(cand["candidate_id"])
                        try:
                            graph.update_state(config, {
                                "excluded_candidates": excluded,
                                "feedback": f"Recruiter rejected {cand['name']}.",
                            })
                            final_state = run_pipeline(graph, config)
                            console.print(f"\n[ok]✓ {cand['name']} rejected "
                                          f"({len(excluded)} excluded in total)[/ok]")
                            candidates = show_results(final_state, "RE-RANKED WITHOUT REJECTED")
                            last_report = _last_report(final_state)
                            transcript.append({
                                "kind": "Candidate Rejected",
                                "query": f"Reject {cand['name']} and re-rank.",
                                "response": last_report,
                            })
                        except Exception as e:
                            console.print(f"[err]Re-rank failed: {e}[/err]\n")

            elif choice == "7":
                render_header("SEARCH RESUME POOL")
                console.print("[muted]Direct semantic search over the resume bank — "
                              "no job description needed, no API quota used.[/muted]")
                query = input("Search for (e.g. 'Rust systems programming'): ").strip()
                if not query:
                    continue
                try:
                    with console.status("[warn]Searching...", spinner="dots"):
                        hits = get_rag_service().search_candidates(query, k=10)
                    console.print()
                    render_pool_search(hits, query)
                    console.print()
                except Exception as e:
                    console.print(f"[err]Search failed: {e}[/err]\n")

            elif choice == "8":
                render_header("CANDIDATE POOL DIRECTORY")
                try:
                    resumes_dir = settings.RESUMES_DIR
                    if not os.path.isdir(resumes_dir):
                        console.print(f"[warn]No resumes database found at {resumes_dir}.[/warn]")
                        continue

                    table = Table(box=box.SIMPLE_HEAD, header_style="heading",
                                  border_style="rule.line", padding=(0, 1), pad_edge=False)
                    table.add_column("#", justify="right", width=4)
                    table.add_column("Candidate", style="brand")
                    table.add_column("Format", style="muted")

                    idx = 1
                    for f in sorted(os.listdir(resumes_dir)):
                        base, ext = os.path.splitext(f)
                        if ext.lower() in SUPPORTED_RESUME_EXTENSIONS:
                            table.add_row(str(idx),
                                          base.replace("_resume", "").replace("_", " ").title(),
                                          ext.lstrip(".").upper())
                            idx += 1
                    if idx == 1:
                        console.print("[warn]No resumes indexed yet. "
                                      "Use option 7 to ingest the resume bank.[/warn]")
                    else:
                        console.print(table)
                    console.print()
                except Exception as e:
                    console.print(f"[err]Error loading database files: {e}[/err]\n")

            elif choice == "9":
                render_header("RESUME BANK INGESTION")
                resumes_dir = settings.RESUMES_DIR
                current = 0
                if os.path.isdir(resumes_dir):
                    current = sum(
                        1 for f in os.listdir(resumes_dir)
                        if os.path.splitext(f)[1].lower() in SUPPORTED_RESUME_EXTENSIONS
                    )
                console.print(f"Resume folder: [brand]{resumes_dir}[/brand] "
                              f"({current} indexable file(s))")
                console.print(f"[muted]Supported formats: "
                              f"{', '.join(SUPPORTED_RESUME_EXTENSIONS)}[/muted]\n")

                console.print("a. Index resumes already in the folder")
                console.print("b. Copy resumes in from another folder, then index")
                console.print("c. Force a full rebuild")
                console.print("d. Cancel")
                sub_choice = input("Select sub-choice (a-d): ").strip().lower()

                if sub_choice not in ("a", "b", "c"):
                    continue

                source = ""
                if sub_choice == "b":
                    source = input("Path to folder containing new resumes: ").strip()
                    if not source:
                        console.print("[err]No path given.[/err]\n")
                        continue

                if run_ingestion(source_dir=source, force=(sub_choice == "c")):
                    indexed = sum(
                        1 for f in os.listdir(settings.RESUMES_DIR)
                        if os.path.splitext(f)[1].lower() in SUPPORTED_RESUME_EXTENSIONS
                    )
                    console.print(f"[ok]✓ Resume bank ready — {indexed} resume(s) indexed "
                                  f"and live for this session.[/ok]")
                    if candidates:
                        console.print("[muted]Existing shortlist is from the previous index; "
                                      "re-run option 1 or 2 to match against the new bank.[/muted]")
                    console.print()

            elif choice == "10":
                render_header("EXPORT")
                if not last_report and not transcript:
                    console.print("[err]Nothing to export yet. Run option 1 first.[/err]\n")
                    continue

                console.print("a. Export last match report (Markdown)")
                console.print("b. Export full session transcript")
                console.print("c. Export last match report (HTML)")
                console.print("d. Export shortlist (CSV, for spreadsheets/ATS)")
                console.print("e. Cancel")
                sub_choice = input("Select sub-choice (a-e): ").strip().lower()

                try:
                    if sub_choice == "a":
                        if not last_report:
                            console.print("[err]No report generated yet.[/err]\n")
                            continue
                        target = input("Output path (blank for default): ").strip() or None
                        path = export_report(
                            last_report,
                            requirements={"must_have": extracted_must, "nice_to_have": extracted_nice},
                            candidates=candidates,
                            destination=target,
                        )
                        console.print(f"[ok]✓ Report written to {path}[/ok]\n")
                    elif sub_choice == "c":
                        if not last_report:
                            console.print("[err]No report generated yet.[/err]\n")
                            continue
                        target = input("Output path (blank for default): ").strip() or None
                        path = export_report_html(last_report, destination=target)
                        console.print(f"[ok]✓ HTML report written to {path}[/ok]\n")
                    elif sub_choice == "d":
                        if not candidates:
                            console.print("[err]No shortlist to export yet.[/err]\n")
                            continue
                        target = input("Output path (blank for default): ").strip() or None
                        path = export_shortlist_csv(candidates, destination=target)
                        console.print(f"[ok]✓ Shortlist CSV ({len(candidates)} rows) "
                                      f"written to {path}[/ok]\n")
                    elif sub_choice == "b":
                        if not transcript:
                            console.print("[err]No interactions recorded yet.[/err]\n")
                            continue
                        target = input("Output path (blank for default): ").strip() or None
                        path = export_transcript(transcript, destination=target)
                        console.print(f"[ok]✓ Transcript ({len(transcript)} entries) "
                                      f"written to {path}[/ok]\n")
                except OSError as e:
                    console.print(f"[err]Export failed: {e}[/err]\n")

            elif choice == "11" or choice.lower() == "doctor":
                run_doctor(probe_groq=False)
            elif choice == "12" or choice.lower() in ("exit", "quit"):
                render_header("Shortlist — session ended")
                console.print("System components offline. Goodbye!\n")
                break
            else:
                console.print("[err]Invalid menu choice. Please select 1 to 12.[/err]\n")
    except (KeyboardInterrupt, EOFError):
        console.print("\n[dim]Shortlist session ended cleanly. Goodbye![/dim]\n")

def delete_from_list(items: List[str], label: str):
    """Prompts for a 1-based index and removes that entry, rejecting out-of-range input."""
    if not items:
        console.print(f"No {label} entries to delete.")
        return

    for idx, item in enumerate(items):
        console.print(f"{idx + 1}. {item}")

    idx_str = input("Select number to delete: ").strip()
    try:
        position = int(idx_str)
    except ValueError:
        console.print(f"[err]Invalid index choice: '{idx_str}' is not a number.[/err]")
        return

    # Reject 0 and negatives explicitly; Python would otherwise index from the end
    # and silently delete the wrong entry.
    if not 1 <= position <= len(items):
        console.print(f"[err]Invalid index choice: pick a number between 1 and {len(items)}.[/err]")
        return

    removed = items.pop(position - 1)
    console.print(f"[ok]Removed {label}: {removed}[/ok]")

if __name__ == "__main__":
    if "--doctor" in sys.argv or "--doctor-probe" in sys.argv:
        probe = "--doctor-probe" in sys.argv
        success = run_doctor(probe_groq=probe)
        sys.exit(0 if success else 1)
    main()
