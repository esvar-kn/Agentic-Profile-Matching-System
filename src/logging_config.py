"""
Application logging.

The library layer (services, agents, tools) must never write to stdout: stdout
belongs to the rendered CLI, and diagnostics printed there corrupt the report
tables and any piped transcript. Everything diagnostic goes through a logger,
which writes to stderr and, optionally, a rotating file.

Configuration is environment-driven so operators can raise verbosity without a
code change:

* ``SHORTLIST_LOG_LEVEL``  -- DEBUG, INFO, WARNING (default), ERROR, CRITICAL
* ``SHORTLIST_LOG_FILE``   -- path to also write logs to; rotates at 5 MB
* ``SHORTLIST_LOG_FORMAT`` -- ``plain`` (default) or ``json`` for log shipping
"""

import json
import logging
import logging.handlers
import os
import sys
from typing import Optional

DEFAULT_LEVEL = "WARNING"
LOG_FILE_MAX_BYTES = 5 * 1024 * 1024
LOG_FILE_BACKUPS = 3

_configured = False


class JsonFormatter(logging.Formatter):
    """Emits one JSON object per record, for ingestion by a log collector."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def _build_formatter() -> logging.Formatter:
    if os.getenv("SHORTLIST_LOG_FORMAT", "plain").strip().lower() == "json":
        return JsonFormatter()
    return logging.Formatter(
        "%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def configure_logging(level: Optional[str] = None, force: bool = False) -> logging.Logger:
    """
    Installs handlers on the package logger. Safe to call more than once.

    Returns the root 'src' logger so callers can attach their own handlers.
    """
    global _configured
    root = logging.getLogger("src")

    if _configured and not force:
        return root
    if force:
        for handler in list(root.handlers):
            root.removeHandler(handler)

    configured = level or os.getenv("SHORTLIST_LOG_LEVEL") or DEFAULT_LEVEL
    resolved = configured.strip().upper()
    if resolved not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        resolved = DEFAULT_LEVEL

    root.setLevel(resolved)
    # Diagnostics must not reach stdout, which carries the rendered interface.
    stream = logging.StreamHandler(stream=sys.stderr)
    stream.setFormatter(_build_formatter())
    root.addHandler(stream)

    log_file = os.getenv("SHORTLIST_LOG_FILE", "").strip()
    if log_file:
        try:
            directory = os.path.dirname(log_file)
            if directory:
                os.makedirs(directory, exist_ok=True)
            file_handler = logging.handlers.RotatingFileHandler(
                log_file, maxBytes=LOG_FILE_MAX_BYTES, backupCount=LOG_FILE_BACKUPS,
                encoding="utf-8",
            )
            file_handler.setFormatter(_build_formatter())
            root.addHandler(file_handler)
        except OSError as e:
            # A bad log path must never stop the application starting.
            root.warning("Could not open log file %s: %s", log_file, e)

    # Third-party libraries are chatty at INFO; keep them at WARNING unless we
    # are explicitly debugging.
    if resolved != "DEBUG":
        for noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers", "faiss"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    root.propagate = False
    _configured = True
    return root


def get_logger(name: str) -> logging.Logger:
    """Returns a module logger, configuring the package logger on first use."""
    configure_logging()
    return logging.getLogger(name)
