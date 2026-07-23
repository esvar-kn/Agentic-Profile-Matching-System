#!/bin/bash
# Smoke-tests the CLI against the real Groq API using a pre-defined input sequence.
# This is NOT part of the pytest suite (which runs offline against mock LLMs) --
# it needs a funded GROQ_API_KEY and an ingested vector store.
set -euo pipefail

cd "$(dirname "$0")"

echo "===================================================="
echo "Starting automated Shortlist CLI test execution..."
echo "===================================================="

# Use a throwaway session store so the run is deterministic: with saved sessions
# present the CLI opens with a "resume session?" prompt, which would consume the
# first scripted input and shift every choice after it.
SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT
export SHORTLIST_SESSION_DB="$SCRATCH/sessions.db"
export SHORTLIST_NOTES_FILE="$SCRATCH/notes.json"
export SHORTLIST_JD_DIR="$SCRATCH/jds"

# Run the CLI as a package module, piping the scripted input sequence in
python3 -m src.cli < tests/cli_test_input.txt > tests/cli_test_output.txt

echo "Test run complete!"
echo "Check output logs at: tests/cli_test_output.txt"
echo "===================================================="
