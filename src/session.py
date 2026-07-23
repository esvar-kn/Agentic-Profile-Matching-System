"""
Durable sessions, candidate notes, and the saved job-description library.

Everything a single recruiter accumulates while screening a role -- the JD, the
shortlist, refinement history, rank deltas, their own notes -- used to live only
in memory and vanish when the CLI exited. Screening a role rarely fits in one
sitting, so all of it is persisted under `data/` instead.

Privacy note: these files contain resume-derived text and LLM assessments of real
people. They are local-only and gitignored; treat them as you would the resume
bank itself.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from langgraph.checkpoint.sqlite import SqliteSaver

from src.logging_config import get_logger

logger = get_logger(__name__)

DATA_DIR = "./data"

# Overridable so a scripted run can use a throwaway store. Without this,
# test_cli.sh is non-deterministic: the CLI only shows the "resume session?"
# prompt when saved sessions exist, so a piped input sequence silently shifts
# by one depending on the user's history.
SESSION_DB_PATH = os.getenv("SHORTLIST_SESSION_DB") or os.path.join(DATA_DIR, "sessions.db")
NOTES_PATH = os.getenv("SHORTLIST_NOTES_FILE") or os.path.join(DATA_DIR, "candidate_notes.json")
JD_LIBRARY_DIR = os.getenv("SHORTLIST_JD_DIR") or os.path.join(DATA_DIR, "job_descriptions")


# --- durable graph checkpoints ---------------------------------------------

def open_checkpointer(db_path: Optional[str] = None) -> SqliteSaver:
    """
    Opens the SQLite checkpointer used to persist graph state.

    Built from a connection rather than `from_conn_string`, which is a context
    manager and would close the store as soon as the block exits -- no good for a
    long-lived interactive session. `check_same_thread=False` because the CLI
    warms the index on a background thread.
    """
    db_path = db_path or SESSION_DB_PATH
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def list_sessions(saver: SqliteSaver, limit: int = 20) -> List[Dict[str, Any]]:
    """
    Returns the most recently updated sessions, newest first.

    One entry per thread: the checkpointer stores many checkpoints per session,
    so only the latest of each is kept for display.
    """
    sessions: Dict[str, Dict[str, Any]] = {}
    try:
        for checkpoint in saver.list(None):
            thread_id = checkpoint.config.get("configurable", {}).get("thread_id")
            if not thread_id or thread_id in sessions:
                continue  # list() yields newest first, so the first hit wins

            values = checkpoint.checkpoint.get("channel_values", {})
            jd = (values.get("job_description") or "").strip()
            candidates = values.get("candidates") or []
            sessions[thread_id] = {
                "thread_id": thread_id,
                "job_description": jd,
                "summary": (jd.splitlines()[0][:60] if jd else "(no job description)"),
                "candidate_count": len(candidates),
                "top_candidate": candidates[0].get("name") if candidates else None,
                "updated_at": checkpoint.checkpoint.get("ts", ""),
            }
    except Exception as e:
        # A corrupt or partially written store must not stop the CLI starting.
        logger.warning("Could not list saved sessions: %s", e)
        return []

    ordered = sorted(sessions.values(), key=lambda s: s["updated_at"], reverse=True)
    return ordered[:limit]


def delete_session(saver: SqliteSaver, thread_id: str) -> bool:
    """Removes every checkpoint belonging to a session."""
    try:
        saver.delete_thread(thread_id)
        return True
    except Exception as e:
        logger.warning("Could not delete session %s: %s", thread_id, e)
        return False


# --- candidate notes --------------------------------------------------------

def load_notes(path: Optional[str] = None) -> Dict[str, List[Dict[str, str]]]:
    """Returns {candidate_id: [{"timestamp": ..., "text": ...}, ...]}."""
    path = path or NOTES_PATH
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("Could not read notes at %s: %s", path, e)
        return {}


def add_note(candidate_id: str, text: str, path: Optional[str] = None) -> bool:
    """Appends a timestamped note for a candidate. Notes outlive the session."""
    text = text.strip()
    if not candidate_id or not text:
        return False

    path = path or NOTES_PATH
    notes = load_notes(path)
    notes.setdefault(candidate_id, []).append({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "text": text,
    })
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(notes, handle, indent=2)
        return True
    except OSError as e:
        logger.warning("Could not write notes to %s: %s", path, e)
        return False


def get_notes(candidate_id: str, path: Optional[str] = None) -> List[Dict[str, str]]:
    return load_notes(path or NOTES_PATH).get(candidate_id, [])


def clear_notes(candidate_id: str, path: Optional[str] = None) -> bool:
    """Removes all notes for one candidate."""
    path = path or NOTES_PATH
    notes = load_notes(path)
    if candidate_id not in notes:
        return False
    del notes[candidate_id]
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(notes, handle, indent=2)
        return True
    except OSError:
        return False


# --- saved job descriptions -------------------------------------------------

def _jd_slug(name: str) -> str:
    keep = [c.lower() if c.isalnum() else "-" for c in name.strip()]
    slug = "".join(keep).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug[:60] or "job-description"


def save_jd(name: str, text: str, directory: Optional[str] = None) -> Optional[str]:
    """Stores a job description for reuse. Returns the path written."""
    if not text.strip():
        return None
    directory = directory or JD_LIBRARY_DIR
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{_jd_slug(name)}.txt")
    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text.strip() + "\n")
        return os.path.abspath(path)
    except OSError as e:
        logger.warning("Could not save job description: %s", e)
        return None


def list_jds(directory: Optional[str] = None) -> List[Dict[str, str]]:
    """Returns saved job descriptions, newest first."""
    directory = directory or JD_LIBRARY_DIR
    if not os.path.isdir(directory):
        return []
    entries = []
    for filename in os.listdir(directory):
        if not filename.endswith(".txt"):
            continue
        path = os.path.join(directory, filename)
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                text = handle.read().strip()
        except OSError:
            continue
        entries.append({
            "name": filename[:-4],
            "path": path,
            "preview": text.splitlines()[0][:60] if text else "(empty)",
            "text": text,
            "modified": str(os.path.getmtime(path)),
        })
    return sorted(entries, key=lambda e: e["modified"], reverse=True)
