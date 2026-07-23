import os
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv

load_dotenv()

class AppSettings(BaseModel):
    groq_api_key: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    llm_model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"))
    embedding_model: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    vector_db_path: str = Field(default_factory=lambda: os.getenv("VECTOR_DB_PATH", "./data/vector_store"))
    resumes_dir: str = Field(default_factory=lambda: os.getenv("RESUMES_DIR", "./data/resumes"))

try:
    # Initialize and validate application settings
    settings = AppSettings()
except ValidationError as e:
    raise RuntimeError(f"Configuration validation failed: {e}")


def require_api_key() -> str:
    """
    Returns the configured Groq API key, raising if it is absent.

    The check lives here rather than at import time so that importing the package
    without credentials still works -- test collection, `--help`, and the resume
    ingestion script all need config but never call the LLM.
    """
    if not settings.groq_api_key:
        raise ValueError(
            "Missing GROQ_API_KEY environment variable. Please configure it in your .env file."
        )
    return settings.groq_api_key


# Maintain backward compatibility mappings
GROQ_API_KEY = settings.groq_api_key
LLM_MODEL = settings.llm_model
EMBEDDING_MODEL = settings.embedding_model
VECTOR_DB_PATH = settings.vector_db_path
RESUMES_DIR = settings.resumes_dir
