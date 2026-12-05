"""Combined FastAPI entrypoint for local `uvicorn api.index:app` and `/api/index`."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from api._app import (
    AnswerResponse,
    QuestionRequest,
    get_health_payload,
    handle_answer,
    read_ui_html,
)

app = FastAPI(
    title="Vectra Logistics IT KB Assistant",
    description="Grounded IT Service Desk assistant answering strictly from current KB articles.",
    version="1.0.0",
    redirect_slashes=False,
)


@app.get("/", response_class=HTMLResponse)
@app.get("/api/index", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(content=read_ui_html())


@app.get("/api/health")
def health() -> dict[str, object]:
    return get_health_payload()


@app.post("/api/answer", response_model=AnswerResponse)
def api_answer(payload: QuestionRequest) -> dict[str, object]:
    return handle_answer(payload)
