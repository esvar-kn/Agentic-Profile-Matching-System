# ==========================================
# STAGE 1: Dependency builder & compiler
# ==========================================
FROM python:3.11-slim AS builder

WORKDIR /build

# Install compilation dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install dependencies into a separate wheels cache
RUN pip install --no-cache-dir --user -r requirements.txt

# ==========================================
# STAGE 2: Lightweight runtime environment
# ==========================================
FROM python:3.11-slim AS runner

WORKDIR /app

# Copy system libraries (including OpenMP for FAISS CPU index execution)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user. UID 1000 is the usual first host user, which keeps
# the bind-mounted ./data writable for the ingestion step.
RUN useradd --create-home --uid 1000 appuser

# Copy installed libraries from builder stage into the runtime user's home
COPY --from=builder --chown=appuser:appuser /root/.local /home/appuser/.local
ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Copy application assets and files
COPY --chown=appuser:appuser config/ ./config/
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser scripts/ ./scripts/
COPY --chown=appuser:appuser data/ ./data/

# .env is deliberately NOT copied: baking it in would persist the API key in an
# image layer. Credentials are injected at runtime via compose's env_file.

RUN chmod +x ./scripts/entrypoint.sh

USER appuser

# Ingest resumes on first run when no index is present, then run the CLI
ENTRYPOINT ["./scripts/entrypoint.sh"]
CMD ["python", "-m", "src.cli"]
