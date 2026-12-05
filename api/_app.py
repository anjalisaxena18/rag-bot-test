"""Shared FastAPI schemas and handlers for Vercel and local ASGI entrypoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel, Field

from vectra_rag.config import BASE_DIR, get_settings
from vectra_rag.pipeline import answer

PUBLIC_HTML_PATH = BASE_DIR / "public" / "index.html"


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class AnswerResponse(BaseModel):
    answer: str
    citations: list[str]
    abstained: bool


def read_ui_html() -> str:
    return PUBLIC_HTML_PATH.read_text(encoding="utf-8")


def get_health_payload() -> dict[str, object]:
    settings = get_settings()
    return {
        "status": "ok",
        "backend": settings.vector_backend,
        "openai_configured": bool(settings.openai_api_key),
        "sqlite_db_ready": Path(settings.sqlite_db_path).exists(),
    }


def handle_answer(payload: QuestionRequest) -> dict[str, object]:
    try:
        return answer(payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
