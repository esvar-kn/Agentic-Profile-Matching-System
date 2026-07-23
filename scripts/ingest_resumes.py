"""
Builds the FAISS resume index.

    python -m scripts.ingest_resumes [source_dir] [--force]

Re-running is cheap: the index is rebuilt only when the resume corpus or the
embedding model has actually changed. Pass --force to rebuild regardless.
"""

import os
import shutil
import sys

from src.services.rag_search import RAGSearchService
from src.logging_config import get_logger
from config import settings

logger = get_logger(__name__)

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    force = "--force" in sys.argv or "-f" in sys.argv

    target_resumes_dir = settings.RESUMES_DIR
    logger.info("Target resumes directory: %s", target_resumes_dir)
    os.makedirs(target_resumes_dir, exist_ok=True)

    # Optional source directory to copy files from (CLI argument or env override)
    source_resumes_dir = args[0] if args else os.getenv("SOURCE_RESUMES_DIR")

    if source_resumes_dir:
        if os.path.exists(source_resumes_dir):
            logger.info("Copying resumes from %s...", source_resumes_dir)
            copied_count = 0
            for filename in os.listdir(source_resumes_dir):
                src_path = os.path.join(source_resumes_dir, filename)
                dest_path = os.path.join(target_resumes_dir, filename)

                if os.path.isfile(src_path) and not filename.startswith('.'):
                    shutil.copy2(src_path, dest_path)
                    copied_count += 1
            logger.info("Copied %d resumes successfully.", copied_count)
        else:
            logger.warning("Source resumes directory not found at: %s", source_resumes_dir)
            logger.info("Falling back to active target directory files.")

    # Initialize and execute ingestion
    logger.info("Initializing RAG Ingestion...")
    # Skip index validation: a model mismatch is exactly why you re-ingest.
    service = RAGSearchService(validate_index=False)
    service.ingest_resumes(target_resumes_dir, force=force)
    logger.info("Ingestion process complete.")

if __name__ == "__main__":
    main()
