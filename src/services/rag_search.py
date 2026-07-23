import json
import os
import threading
import pypdf
import docx2txt
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from config import settings
from src.logging_config import get_logger

logger = get_logger(__name__)

SUPPORTED_RESUME_EXTENSIONS = (".txt", ".pdf", ".docx")
MANIFEST_FILENAME = "manifest.json"

# Embeddings are unit-normalised at encode time, so an inner-product index yields
# a true cosine similarity in [-1, 1]. This must be passed to BOTH from_documents
# and load_local: save_local persists only the index and docstore, so a strategy
# set at build time is silently lost on reload and falls back to Euclidean.
DISTANCE_STRATEGY = DistanceStrategy.MAX_INNER_PRODUCT

# Maps a resumes directory to (dir_mtime, {candidate_id: file_path}) so repeated
# lookups do not re-scan the directory once per candidate.
_resume_index_cache: Dict[str, Tuple[float, Dict[str, str]]] = {}

# Extracted resume text, keyed by (path, mtime) so edits invalidate naturally.
_resume_text_cache: Dict[Tuple[str, float], str] = {}


def _build_resume_index(resumes_dir: str) -> Dict[str, str]:
    """Maps every candidate_id (resume file basename) in resumes_dir to its full path."""
    index = {}
    for filename in sorted(os.listdir(resumes_dir)):
        if filename.startswith("."):
            continue
        base_name, ext = os.path.splitext(filename)
        if ext.lower() in SUPPORTED_RESUME_EXTENSIONS:
            index[base_name] = os.path.join(resumes_dir, filename)
    return index


def _to_similarity(raw_score: float) -> float:
    """
    Rescales a raw cosine similarity in [-1, 1] onto [0, 1].

    LangChain's own relevance helpers are unusable here: the Euclidean one assumes
    unit-norm vectors and returns negatives otherwise, and the inner-product one
    inverts high similarities. Converting explicitly keeps scores well-defined.
    """
    return max(0.0, min(1.0, (raw_score + 1.0) / 2.0))


def find_resume_file(candidate_id: str, resumes_dir: Optional[str] = None) -> Optional[str]:
    """
    Resolves a candidate_id to its resume file path, or None when no resume exists.

    Results are cached per directory and invalidated whenever the directory's
    mtime changes, so newly ingested resumes are picked up without a restart.
    """
    resumes_dir = resumes_dir or settings.RESUMES_DIR
    if not os.path.isdir(resumes_dir):
        return None

    dir_mtime = os.path.getmtime(resumes_dir)
    cached = _resume_index_cache.get(resumes_dir)
    if cached is None or cached[0] != dir_mtime:
        cached = (dir_mtime, _build_resume_index(resumes_dir))
        _resume_index_cache[resumes_dir] = cached

    return cached[1].get(candidate_id)


class RAGSearchService:
    def __init__(self, validate_index: bool = True):
        """
        `validate_index=False` suppresses the embedding-model compatibility check.

        Ingestion needs this: the check raises on a mismatched index, and its own
        error message tells the user to re-run ingestion -- which would hit the
        same check and crash, leaving no way out short of deleting the store by
        hand. Ingestion is about to overwrite the index anyway, so validating the
        one it is replacing is pointless.
        """
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            # Unit-normalised vectors turn the inner-product index into cosine similarity.
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vector_store_path = settings.VECTOR_DB_PATH
        self.vector_store: Optional[FAISS] = None
        # Query cache to prevent redundant index scans.
        self.search_cache: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        self.load_vector_store(validate=validate_index)

    def load_vector_store(self, validate: bool = True):
        """Loads the FAISS index if it exists on disk, validating embedding model compatibility."""
        index_file = os.path.join(self.vector_store_path, "index.faiss")
        if os.path.exists(index_file):
            manifest_path = os.path.join(self.vector_store_path, MANIFEST_FILENAME)
            if os.path.exists(manifest_path):
                try:
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        manifest = json.load(f)
                    saved_model = manifest.get("embedding_model")
                    if saved_model and saved_model != settings.EMBEDDING_MODEL and validate:
                        raise ValueError(
                            f"Vector store embedding model mismatch: index was built with '{saved_model}', "
                            f"but current configuration uses '{settings.EMBEDDING_MODEL}'. "
                            f"Please re-run resume ingestion via 'python3 -m scripts.ingest_resumes'."
                        )
                except json.JSONDecodeError as e:
                    logger.warning("Corrupted vector store manifest at %s: %s", manifest_path, e)
            else:
                logger.warning("No manifest.json found in vector store directory %s", self.vector_store_path)

            self.vector_store = FAISS.load_local(
                self.vector_store_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
                distance_strategy=DISTANCE_STRATEGY,
            )
            logger.info("Loaded existing vector store from %s", self.vector_store_path)
        else:
            logger.info("No existing vector store found. It needs to be initialized.")

    def parse_resume(self, file_path: str) -> str:
        """
        Parses a resume file (.txt, .pdf, .docx) and returns raw text content.

        Results are memoised per (path, mtime). A single pipeline run reads the
        same resumes several times -- in the must-have prefilter, again when
        ranking, and again when explaining rank shifts -- and PDF extraction in
        particular is far too expensive to repeat.
        """
        try:
            cache_key = (file_path, os.path.getmtime(file_path))
        except OSError:
            cache_key = None

        if cache_key is not None and cache_key in _resume_text_cache:
            return _resume_text_cache[cache_key]

        text = self._parse_resume_uncached(file_path)

        if cache_key is not None:
            _resume_text_cache[cache_key] = text
        return text

    def _parse_resume_uncached(self, file_path: str) -> str:
        """Reads and extracts text from a resume file with no caching."""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".txt":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        elif ext == ".pdf":
            try:
                reader = pypdf.PdfReader(file_path)
                text = ""
                for page in reader.pages:
                    content = page.extract_text()
                    if content:
                        text += content + "\n"
                return text
            except Exception as e:
                logger.error("Error reading PDF %s: %s", file_path, e)
                return ""
        elif ext == ".docx":
            try:
                return docx2txt.process(file_path)
            except Exception as e:
                logger.error("Error reading DOCX %s: %s", file_path, e)
                return ""
        else:
            logger.warning("Unsupported file format for %s", file_path)
            return ""

    def _source_fingerprint(self, resumes_dir: str) -> Dict[str, float]:
        """Maps each indexable resume to its mtime, identifying the corpus state."""
        fingerprint = {}
        for filename in sorted(os.listdir(resumes_dir)):
            if filename.startswith("."):
                continue
            path = os.path.join(resumes_dir, filename)
            if os.path.isdir(path):
                continue
            if os.path.splitext(filename)[1].lower() in SUPPORTED_RESUME_EXTENSIONS:
                fingerprint[filename] = round(os.path.getmtime(path), 3)
        return fingerprint

    def _existing_manifest(self) -> Optional[Dict[str, Any]]:
        """Reads the current index manifest, or None when absent/unreadable."""
        manifest_path = os.path.join(self.vector_store_path, MANIFEST_FILENAME)
        if not os.path.exists(manifest_path):
            return None
        try:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None

    def ingest_resumes(self, resumes_dir: str, force: bool = False):
        """
        Parses all resumes in resumes_dir, chunks them, embeds them,
        and saves the vector database index alongside a manifest.

        Skips the work entirely when the corpus and embedding model are unchanged
        since the last run. Any actual change triggers a full rebuild rather than
        a partial update: FAISS supports incremental adds, but reconciling
        deletions and re-chunked documents by candidate_id introduces failure
        modes that are not worth it at this corpus size, whereas a needless
        re-embed of every resume is pure waste.
        """
        if not os.path.exists(resumes_dir):
            raise ValueError(f"Resumes directory {resumes_dir} does not exist.")

        fingerprint = self._source_fingerprint(resumes_dir)
        if not force:
            manifest = self._existing_manifest()
            index_present = os.path.exists(os.path.join(self.vector_store_path, "index.faiss"))
            if (
                manifest is not None
                and index_present
                and manifest.get("embedding_model") == settings.EMBEDDING_MODEL
                and manifest.get("source_fingerprint") == fingerprint
            ):
                logger.info(
                    "Resume corpus unchanged (%d files); reusing existing index.",
                    len(fingerprint),
                )
                print(f"Index already up to date for {len(fingerprint)} resumes. "
                      f"Use --force to rebuild.")
                return

        documents = []
        for filename in os.listdir(resumes_dir):
            file_path = os.path.join(resumes_dir, filename)
            if os.path.isdir(file_path) or filename.startswith('.'):
                continue

            raw_text = self.parse_resume(file_path)
            if not raw_text.strip():
                continue

            # Use file base name without extension as candidate_id
            candidate_id = os.path.splitext(filename)[0]

            # Create a Document representing the whole resume or chunk
            doc = Document(
                page_content=raw_text,
                metadata={
                    "candidate_id": candidate_id,
                    "filename": filename,
                    "file_path": file_path
                }
            )
            documents.append(doc)

        if not documents:
            logger.warning("No documents found to index.")
            return

        # Chunk the documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)

        # Create or update the vector store
        self.vector_store = FAISS.from_documents(
            chunks, self.embeddings, distance_strategy=DISTANCE_STRATEGY
        )

        # Save FAISS index locally
        os.makedirs(self.vector_store_path, exist_ok=True)
        self.vector_store.save_local(self.vector_store_path)

        # Write index manifest for embedding model compatibility verification
        dist_str = DISTANCE_STRATEGY.value if hasattr(DISTANCE_STRATEGY, 'value') else str(DISTANCE_STRATEGY)
        manifest_data = {
            "source_fingerprint": fingerprint,
            "embedding_model": settings.EMBEDDING_MODEL,
            "distance_strategy": dist_str,
            "document_count": len(documents),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path = os.path.join(self.vector_store_path, MANIFEST_FILENAME)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        self.search_cache.clear()
        logger.info("Successfully indexed %d resumes into vector store at %s", len(documents), self.vector_store_path)

    def search_candidates(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Queries the vector store and returns the top k candidates.
        Performs post-processing to group matches by candidate_id and removes duplicates.

        Scores are cosine similarities rescaled to [0, 1], where 1 is an exact match.
        """
        # Formulate query cache keys
        cache_key = (query.strip().lower(), k)
        if cache_key in self.search_cache:
            logger.debug("Returning cached search results for query: '%s'", query)
            return self.search_cache[cache_key]

        if not self.vector_store:
            logger.warning("Vector store not loaded or initialized.")
            return []

        # Search for extra chunks to guarantee we get enough unique candidates after
        # deduplication -- a single resume can occupy several of the top chunk slots.
        raw_results = self.vector_store.similarity_search_with_score(query, k=k * 4)

        seen_candidates = {}
        for doc, raw_score in raw_results:
            candidate_id = doc.metadata.get("candidate_id")
            if not candidate_id:
                continue

            score = _to_similarity(raw_score)

            if candidate_id not in seen_candidates:
                seen_candidates[candidate_id] = {
                    "candidate_id": candidate_id,
                    "filename": doc.metadata.get("filename"),
                    "file_path": doc.metadata.get("file_path"),
                    "score": score,
                    "matching_chunks": [doc.page_content]
                }
            else:
                # Append additional matching context chunk and record the best score
                seen_candidates[candidate_id]["matching_chunks"].append(doc.page_content)
                if score > seen_candidates[candidate_id]["score"]:
                    seen_candidates[candidate_id]["score"] = score

        # Sort grouped results by descending score and limit to k
        ranked_candidates = list(seen_candidates.values())
        ranked_candidates.sort(key=lambda x: x["score"], reverse=True)
        results = ranked_candidates[:k]

        # Save to query cache
        self.search_cache[cache_key] = results
        return results


_rag_service: Optional[RAGSearchService] = None
_rag_lock = threading.Lock()


def get_rag_service() -> RAGSearchService:
    """
    Returns the process-wide RAGSearchService, constructing it on first use.

    Building one costs ~5s (SentenceTransformer load plus FAISS deserialisation),
    and the instance owns the query cache -- so creating a fresh service per node
    call, as the pipeline used to, both burned that cost repeatedly and threw the
    cache away before it could ever be read. Thread safety is ensured via double-checked locking.
    """
    global _rag_service
    if _rag_service is None:
        with _rag_lock:
            if _rag_service is None:
                _rag_service = RAGSearchService()
    return _rag_service


def reset_rag_service():
    """Drops the cached service. Used by tests and after re-ingestion."""
    global _rag_service
    with _rag_lock:
        _rag_service = None
