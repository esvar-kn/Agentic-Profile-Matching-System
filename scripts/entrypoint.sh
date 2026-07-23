#!/bin/sh
# Ensures the FAISS index exists before handing control to the CLI.
#
# data/vector_store is gitignored and excluded from the build context, so a fresh
# clone has no index. Without this the CLI would start normally and silently
# return zero candidates for every job description.
set -e

INDEX_PATH="${VECTOR_DB_PATH:-./data/vector_store}/index.faiss"

if [ ! -f "$INDEX_PATH" ]; then
    echo "No vector index found at $INDEX_PATH -- ingesting resumes first..."
    python -m scripts.ingest_resumes
else
    echo "Vector index found at $INDEX_PATH."
fi

exec "$@"
