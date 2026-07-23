import io
import json
import sys

from src.logging_config import configure_logging, get_logger


def test_logging_writes_to_stderr(monkeypatch):
    monkeypatch.setenv("SHORTLIST_LOG_LEVEL", "INFO")
    monkeypatch.setenv("SHORTLIST_LOG_FILE", "")

    stderr_capture = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr_capture)

    configure_logging(force=True)

    logger = get_logger("src.test_module")
    logger.info("Test diagnostic message")

    output = stderr_capture.getvalue()
    assert "Test diagnostic message" in output
    assert "INFO" in output


def test_json_logging_format(monkeypatch):
    monkeypatch.setenv("SHORTLIST_LOG_FORMAT", "json")
    monkeypatch.setenv("SHORTLIST_LOG_LEVEL", "DEBUG")

    stderr_capture = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr_capture)

    configure_logging(force=True)

    logger = get_logger("src.json_test")
    logger.warning("Warning JSON format test")

    line = stderr_capture.getvalue().strip()
    parsed = json.loads(line)
    assert parsed["level"] == "WARNING"
    assert parsed["message"] == "Warning JSON format test"
    assert parsed["logger"] == "src.json_test"
