"""
Tests for in-session resume ingestion (CLI option 7).

The point of this feature is not merely rebuilding the index -- the scripts
already did that. It is that newly ingested resumes must be visible to the
*same* running session. Two caches stand in the way:

* the RAG service singleton holds the previously loaded FAISS index in memory;
* candidate evaluations are memoised on (candidate, requirements, feedback).

Without dropping both, an in-session ingest appears to succeed while every
subsequent search keeps hitting the old index.
"""

import os

import pytest

import src.cli as cli
from src.agents.nodes import _evaluation_cache, evaluate_candidates
from src.services import rag_search
from src.services.rag_search import get_rag_service


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """An isolated resume folder and vector store."""
    resumes = tmp_path / "resumes"
    resumes.mkdir()
    (resumes / "ann_lee_resume.txt").write_text("ANN LEE\nPython, REST APIs, Docker.")
    (resumes / "raj_patel_resume.txt").write_text("RAJ PATEL\nGo, Kubernetes, Terraform.")

    store = tmp_path / "vector_store"
    monkeypatch.setattr("config.settings.RESUMES_DIR", str(resumes))
    monkeypatch.setattr("config.settings.VECTOR_DB_PATH", str(store))
    rag_search.reset_rag_service()
    yield resumes, store
    rag_search.reset_rag_service()


def _ids(query="Python Go Kubernetes Docker", k=20):
    return {c["candidate_id"] for c in get_rag_service().search_candidates(query, k=k)}


def test_ingestion_builds_an_index(corpus):
    resumes, store = corpus
    assert cli.run_ingestion() is True
    assert os.path.exists(store / "index.faiss")


def test_new_resume_is_visible_in_the_same_session(corpus):
    """The whole point: no restart required."""
    resumes, _ = corpus
    cli.run_ingestion()
    before = _ids()
    assert "sam_ito_resume" not in before

    (resumes / "sam_ito_resume.txt").write_text("SAM ITO\nPython, Docker, Kubernetes expert.")
    assert cli.run_ingestion() is True

    after = _ids()
    assert "sam_ito_resume" in after, "newly ingested resume not visible without a restart"
    assert len(after) == len(before) + 1


def test_ingestion_resets_the_service_singleton(corpus):
    """A stale singleton would keep serving the previous index."""
    cli.run_ingestion()
    first = get_rag_service()
    cli.run_ingestion(force=True)
    assert get_rag_service() is not first


def test_ingestion_clears_stale_evaluations(corpus):
    """
    An edited resume must not keep its old score.

    Evaluations are keyed on (candidate, requirements, feedback) -- none of which
    change when the resume text does, so the cache must be dropped explicitly.
    """
    cli.run_ingestion()
    evaluate_candidates(
        [{"candidate_id": "ann_lee_resume"}],
        {"ann_lee_resume": "ANN LEE\nPython."},
        {"must_have": ["Python"], "nice_to_have": []},
        "",
    )
    assert _evaluation_cache, "expected a cached evaluation"

    cli.run_ingestion(force=True)
    assert not _evaluation_cache, "ingestion must invalidate cached scores"


def test_copying_from_a_source_folder(corpus, tmp_path):
    resumes, _ = corpus
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "mia_novak_resume.txt").write_text("MIA NOVAK\nGo, Kubernetes, Docker.")

    assert cli.run_ingestion(source_dir=str(incoming)) is True
    assert (resumes / "mia_novak_resume.txt").exists()
    assert "mia_novak_resume" in _ids()


def test_unsupported_files_are_skipped_not_copied(corpus, tmp_path):
    """A stray .md or .doc must not land in the resume bank."""
    resumes, _ = corpus
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "notes.md").write_text("not a resume")
    (incoming / "old_format.doc").write_text("also not supported")
    (incoming / "kit_bell_resume.txt").write_text("KIT BELL\nPython, Docker.")

    assert cli.run_ingestion(source_dir=str(incoming)) is True
    assert (resumes / "kit_bell_resume.txt").exists()
    assert not (resumes / "notes.md").exists()
    assert not (resumes / "old_format.doc").exists()


def test_source_folder_with_no_resumes_is_reported(corpus, tmp_path):
    incoming = tmp_path / "empty"
    incoming.mkdir()
    (incoming / "readme.md").write_text("nothing here")
    assert cli.run_ingestion(source_dir=str(incoming)) is False


def test_missing_source_folder_fails_cleanly(corpus):
    assert cli.run_ingestion(source_dir="/nonexistent/path/xyz") is False


def test_ingestion_is_reachable_from_the_menu(monkeypatch, capsys):
    """Option 7 must render and return to the menu without crashing."""
    supply = iter(["9", "d", "12"])
    monkeypatch.setattr("builtins.input", lambda *_: next(supply, "12"))
    cli.main()
    out = capsys.readouterr().out
    assert "RESUME BANK INGESTION" in out
    assert "Traceback" not in out
