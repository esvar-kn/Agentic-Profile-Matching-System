import re
import time
import random
import tiktoken
from typing import Any, Optional
from langchain_groq import ChatGroq
from pydantic import SecretStr
from config import settings
from src.logging_config import get_logger

logger = get_logger(__name__)

# Groq reports how long to wait on a 429, either as a retry-after header or inline
# in the error body ("Please try again in 6.38s"). Honouring that is far better
# than guessing with pure exponential backoff, especially on the free tier where
# rate limits are hit routinely rather than exceptionally.
_RETRY_AFTER_PATTERNS = (
    re.compile(r"retry[- _]?after['\"\s:=]+([0-9.]+)", re.IGNORECASE),
    re.compile(r"try again in\s+([0-9.]+)\s*(m?s)", re.IGNORECASE),
)

# Never sleep longer than this on a single retry, however large the hint.
MAX_RETRY_DELAY = 60.0


def parse_retry_after(error_text: str) -> Optional[float]:
    """Extracts a server-suggested retry delay in seconds, or None if absent."""
    for pattern in _RETRY_AFTER_PATTERNS:
        match = pattern.search(error_text)
        if not match:
            continue
        try:
            value = float(match.group(1))
        except ValueError:
            continue
        # "try again in 350ms" -> 0.35s
        if match.lastindex and match.lastindex >= 2 and match.group(2) == "ms":
            value /= 1000.0
        return min(value, MAX_RETRY_DELAY)
    return None


def is_rate_limit_error(error_text: str) -> bool:
    """True when an exception looks like a rate-limit rejection."""
    lowered = error_text.lower()
    return "429" in lowered or "rate limit" in lowered or "rate_limit" in lowered

def get_llm(temperature: float = 0.0) -> ChatGroq:
    """
    Returns an instance of ChatGroq configured with default settings.

    The API key is validated here -- at the point of first use -- so that importing
    the package without credentials stays possible.
    """
    # ChatGroq declares the fields as `groq_api_key` and `model_name`, exposed
    # under the aliases `api_key` and `model`. Passing the aliases satisfies both
    # pydantic and static analysis; passing field name *and* alias together is
    # redundant and trips type checkers.
    return ChatGroq(
        api_key=SecretStr(settings.require_api_key()),
        model=settings.LLM_MODEL,
        temperature=temperature,
    )

def invoke_chain_with_retry(chain, inputs: dict, max_retries: int = 5, base_delay: float = 2.0) -> Any:
    """
    Invokes a LangChain run, retrying on Groq rate limits.

    Prefers the server's own retry-after hint and falls back to exponential
    backoff with jitter when none is supplied.
    """
    for attempt in range(max_retries):
        try:
            return chain.invoke(inputs)
        except Exception as e:
            err_msg = str(e)
            if is_rate_limit_error(err_msg):
                if attempt == max_retries - 1:
                    raise e

                suggested = parse_retry_after(err_msg)
                if suggested is not None:
                    # Add a small cushion so we do not retry fractionally early.
                    delay = suggested + random.uniform(0.1, 0.5)
                    source = "server hint"
                else:
                    delay = min((base_delay ** attempt) + random.uniform(0.5, 1.5), MAX_RETRY_DELAY)
                    source = "backoff"

                logger.warning("Rate limit hit (%s). Retrying in %.2f seconds...", source, delay)
                time.sleep(delay)
            else:
                raise e

def limit_tokens(text: str, max_tokens: int = 4000, encoding_name: str = "cl100k_base") -> str:
    """
    Truncates the input text to match the maximum allowed token count, protecting against context window leaks.
    """
    if not text:
        return ""
    try:
        encoding = tiktoken.get_encoding(encoding_name)
        tokens = encoding.encode(text)
        if len(tokens) > max_tokens:
            logger.warning(
                "Input text exceeds token limits (%d > %d). Truncating to safe context length...",
                len(tokens), max_tokens
            )
            return encoding.decode(tokens[:max_tokens])
        return text
    except Exception as e:
        # Robust fallback estimation (~4 characters per token)
        logger.warning("tiktoken tokenization failed, falling back to char truncation: %s", e)
        return text[:max_tokens * 4]
