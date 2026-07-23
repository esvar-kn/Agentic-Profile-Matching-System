"""
Tests for incremental ingestion, the generated state diagram, and HTML export.
"""

import json
import os

import pytest

from src.services.rag_search import RAGSearchService, MANIFEST_FILENAME
from src.tools.exporter import export_report_html
from scripts.generate_diagram import render as render_diagram
from src.agents.graph import create_agent_graph

REPORT = """# Job Profile Matching Report

## Hiring Recommendations
| Verdict | Candidate | Score |
|---|---|---|
| **Hire** | Bob Jones | 92.0% |
"""


# --- incremental ingestion -------------------------------------------------

@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """A small isolated resume corpus with its own vector store."""
    resumes = tmp_path / "resumes"
    resumes.mkdir()
    (resumes / "ann_lee_resume.txt").write_text("ANN LEE\nPython, REST APIs, Docker.")
    (resumes / "raj_patel_resume.txt").write_text("RAJ PATEL\nGo, Kubernetes, Terraform.")

    store = tmp_path / "vector_store"
    monkeypatch.setattr("config.settings.RESUMES_DIR", str(resumes))
    monkeypatch.setattr("config.settings.VECTOR_DB_PATH", str(store))
    return resumes, store


def _ingest(store, resumes, force=False):
    """
    Ingests into the temp store, returning one entry per index rebuild.

    Counts calls to FAISS.from_documents rather than to the embedder: that call
    is the expensive work the skip is meant to avoid, and the embeddings object
    is a pydantic model whose methods cannot be patched per-instance.
    """
    import src.services.rag_search as rag

    service = RAGSearchService()
    service.vector_store_path = str(store)

    calls = []
    original = rag.FAISS.from_documents

    def counted(docs, *args, **kwargs):
        calls.append(len(docs))
        return original(docs, *args, **kwargs)

    setattr(rag.FAISS, "from_documents", staticmethod(counted))
    try:
        service.ingest_resumes(str(resumes), force=force)
    finally:
        setattr(rag.FAISS, "from_documents", original)
    return calls


def test_first_ingest_embeds_the_corpus(corpus):
    resumes, store = corpus
    calls = _ingest(store, resumes)
    assert calls, "first run must embed"
    assert os.path.exists(store / MANIFEST_FILENAME)


def test_unchanged_corpus_skips_re_embedding(corpus):
    resumes, store = corpus
    _ingest(store, resumes)
    calls = _ingest(store, resumes)
    assert calls == [], "unchanged corpus must not re-embed"


def test_force_rebuilds_even_when_unchanged(corpus):
    resumes, store = corpus
    _ingest(store, resumes)
    calls = _ingest(store, resumes, force=True)
    assert calls, "--force must rebuild regardless"


def test_changed_resume_triggers_rebuild(corpus):
    resumes, store = corpus
    _ingest(store, resumes)
    (resumes / "ann_lee_resume.txt").write_text("ANN LEE\nPython, REST APIs, Docker, Kubernetes.")
    calls = _ingest(store, resumes)
    assert calls, "an edited resume must trigger a rebuild"


def test_new_resume_triggers_rebuild(corpus):
    resumes, store = corpus
    _ingest(store, resumes)
    (resumes / "sam_ito_resume.txt").write_text("SAM ITO\nJava, Spring.")
    calls = _ingest(store, resumes)
    assert calls, "a new resume must trigger a rebuild"


def test_deleted_resume_triggers_rebuild(corpus):
    resumes, store = corpus
    _ingest(store, resumes)
    (resumes / "raj_patel_resume.txt").unlink()
    calls = _ingest(store, resumes)
    assert calls, "a removed resume must trigger a rebuild"


def test_changed_embedding_model_triggers_rebuild(corpus):
    """A different model must never reuse an index built with the old one."""
    resumes, store = corpus
    _ingest(store, resumes)

    manifest_path = store / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    manifest["embedding_model"] = "some-other-model"
    manifest_path.write_text(json.dumps(manifest))

    service = RAGSearchService(validate_index=False)
    service.vector_store_path = str(store)
    service.ingest_resumes(str(resumes))
    assert json.loads(manifest_path.read_text())["embedding_model"] != "some-other-model"


def test_mismatched_index_is_recoverable_by_reingesting(corpus):
    """
    The mismatch guard's own remedy must actually work.

    The error says "re-run resume ingestion" -- but ingestion previously built a
    validating service and hit the same guard, so the only escape was deleting
    the store by hand. Ingestion now constructs with validation disabled.
    """
    resumes, store = corpus
    _ingest(store, resumes)

    manifest_path = store / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    manifest["embedding_model"] = "stale-model"
    manifest_path.write_text(json.dumps(manifest))

    # A normal (validating) load must still refuse.
    with pytest.raises(ValueError, match="embedding model mismatch"):
        RAGSearchService()

    # The documented recovery must succeed.
    recovery = RAGSearchService(validate_index=False)
    recovery.vector_store_path = str(store)
    recovery.ingest_resumes(str(resumes))

    assert json.loads(manifest_path.read_text())["embedding_model"] == "all-MiniLM-L6-v2"
    RAGSearchService()  # now loads cleanly


def test_manifest_records_the_source_fingerprint(corpus):
    resumes, store = corpus
    _ingest(store, resumes)
    manifest = json.loads((store / MANIFEST_FILENAME).read_text())
    assert len(manifest["source_fingerprint"]) == 2
    assert "ann_lee_resume.txt" in manifest["source_fingerprint"]


# --- generated state diagram ------------------------------------------------

def test_diagram_matches_the_compiled_graph():
    """The documented diagram is generated, so it cannot drift from the code."""
    diagram = render_diagram()
    graph = create_agent_graph().get_graph()

    for node in graph.nodes:
        if node.startswith("__"):
            continue
        assert node in diagram, f"node '{node}' missing from generated diagram"


def test_diagram_includes_the_feedback_loop():
    """The conditional edge back to retrieval is the defining feature of the graph."""
    diagram = render_diagram()
    assert "generate_report" in diagram and "search_resumes" in diagram
    assert "```mermaid" in diagram
    assert "do not edit by hand" in diagram


def test_checked_in_diagram_is_current():
    """Fails when src/agents/graph.py changed but the diagram was not regenerated."""
    path = os.path.join("docs", "stateMachine.md")
    if not os.path.exists(path):
        pytest.skip("diagram not generated yet")
    with open(path, encoding="utf-8") as handle:
        assert handle.read() == render_diagram(), (
            "docs/stateMachine.md is stale -- run: python -m scripts.generate_diagram"
        )


# --- HTML export -------------------------------------------------------------

def test_html_export_is_self_contained(tmp_path):
    path = export_report_html(REPORT, destination=str(tmp_path / "r.html"))
    content = open(path, encoding="utf-8").read()

    assert "Bob Jones" in content
    assert "<style" in content or "style=" in content, "styles must be inlined"
    assert "http://" not in content and "https://" not in content, "must not fetch remote assets"


def test_html_export_default_path(tmp_path):
    path = export_report_html(REPORT, export_dir=str(tmp_path))
    assert path.endswith(".html")
    assert os.path.getsize(path) > 0


def test_html_export_creates_missing_directories(tmp_path):
    target = tmp_path / "nested" / "deep" / "r.html"
    path = export_report_html(REPORT, destination=str(target))
    assert os.path.isfile(path)
