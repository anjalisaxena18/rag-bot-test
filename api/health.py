"""Vercel serverless endpoint for GET /api/health."""

from fastapi import FastAPI

from api._app import get_health_payload

app = FastAPI(redirect_slashes=False)


@app.get("/")
@app.get("/api/health")
def health() -> dict[str, object]:
    return get_health_payload()
