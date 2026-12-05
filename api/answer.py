"""Vercel serverless endpoint for POST /api/answer."""

from fastapi import FastAPI

from api._app import AnswerResponse, QuestionRequest, handle_answer

app = FastAPI(redirect_slashes=False)


@app.post("/", response_model=AnswerResponse)
@app.post("/api/answer", response_model=AnswerResponse)
def api_answer(payload: QuestionRequest) -> dict[str, object]:
    return handle_answer(payload)
