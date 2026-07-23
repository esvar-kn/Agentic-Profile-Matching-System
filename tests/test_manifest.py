import json
import os
import pytest
from src.services.rag_search import RAGSearchService, MANIFEST_FILENAME
from config import settings


def test_manifest_creation_and_mismatch_validation(tmp_path, monkeypatch):
    vector_db_dir = os.path.join(tmp_path, "vector_store")
    resumes_dir = os.path.join(tmp_path, "resumes")
    os.makedirs(resumes_dir, exist_ok=True)

    with open(os.path.join(resumes_dir, "test_candidate.txt"), "w", encoding="utf-8") as f:
        f.write("Python Software Engineer with 5 years experience in FastAPI and PostgreSQL.")

    monkeypatch.setattr(settings, "VECTOR_DB_PATH", vector_db_dir)
    monkeypatch.setattr(settings, "RESUMES_DIR", resumes_dir)

    # Ingest resumes
    service = RAGSearchService()
    service.ingest_resumes(resumes_dir)

    manifest_path = os.path.join(vector_db_dir, MANIFEST_FILENAME)
    assert os.path.exists(manifest_path)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["embedding_model"] == settings.EMBEDDING_MODEL
    assert manifest["document_count"] == 1

    # Tamper with manifest to simulate model change
    manifest["embedding_model"] = "sentence-transformers/other-model-v2"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    # Loading vector store should fail with ValueError
    mismatched_service = RAGSearchService.__new__(RAGSearchService)
    mismatched_service.embeddings = service.embeddings
    mismatched_service.vector_store_path = vector_db_dir
    mismatched_service.vector_store = None
    mismatched_service.search_cache = {}

    with pytest.raises(ValueError, match="Vector store embedding model mismatch"):
        mismatched_service.load_vector_store()
