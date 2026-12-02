"""Configuration settings for the Vectra Logistics KB assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KB_DIR = BASE_DIR / "vectra_kb_articles" / "kb"


def _load_project_env() -> None:
    """Load `.env` from project root without clobbering non-empty shell env vars."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for key, value in dotenv_values(env_path).items():
        if value and not os.environ.get(key):
            os.environ[key] = value


_load_project_env()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_sqlite_path() -> str:
    raw = os.getenv("SQLITE_DB_PATH", "").strip()
    if not raw:
        return str(BASE_DIR / "vectra_kb.db")
    p = Path(raw)
    return str(p if p.is_absolute() else BASE_DIR / p)


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    embedding_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    chat_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    )
    vector_backend: str = field(
        default_factory=lambda: os.getenv("VECTOR_BACKEND", "sqlite").strip().lower()
    )
    sqlite_db_path: str = field(default_factory=_resolve_sqlite_path)
    pgvector_dsn: str = field(
        default_factory=lambda: os.getenv(
            "PGVECTOR_DSN", "postgresql://postgres:postgres@localhost:5432/vectra_kb"
        )
    )
    pinecone_api_key: str = field(
        default_factory=lambda: os.getenv("PINECONE_API_KEY", "").strip()
    )
    pinecone_index_name: str = field(
        default_factory=lambda: os.getenv("PINECONE_INDEX_NAME", "vectra-kb")
    )
    pinecone_namespace: str = field(
        default_factory=lambda: os.getenv("PINECONE_NAMESPACE", "kb")
    )
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "4")))
    similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("SIMILARITY_THRESHOLD", "0.32"))
    )
    skip_unverified_on_ingest: bool = field(
        default_factory=lambda: _env_bool("SKIP_UNVERIFIED_ON_INGEST", True)
    )
    skip_deprecated_on_ingest: bool = field(
        default_factory=lambda: _env_bool("SKIP_DEPRECATED_ON_INGEST", False)
    )
    embedding_dimensions: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSIONS", "1536"))
    )


def get_settings() -> Settings:
    _load_project_env()
    return Settings()
