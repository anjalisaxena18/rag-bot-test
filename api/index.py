"""Vercel / FastAPI entrypoint for the Vectra Logistics IT KB Assistant."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from vectra_rag.config import get_settings
from vectra_rag.pipeline import answer

app = FastAPI(
    title="Vectra Logistics IT KB Assistant",
    description="Grounded IT Service Desk assistant answering strictly from current KB articles.",
    version="1.0.0",
)


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class AnswerResponse(BaseModel):
    answer: str
    citations: list[str]
    abstained: bool


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Vectra Logistics — IT Service Desk Assistant</title>
  <style>
    :root {
      --bg: #0b1220;
      --card: #121c2f;
      --border: #23324d;
      --text: #e6edf7;
      --muted: #93a4bf;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --ok-bg: #0f2f24;
      --ok-border: #1d6b4c;
      --ok-text: #6ee7b7;
      --warn-bg: #33230f;
      --warn-border: #784b14;
      --warn-text: #fcd34d;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 32px 16px;
    }
    .container { max-width: 780px; margin: 0 auto; }
    header { margin-bottom: 24px; }
    h1 { font-size: 1.55rem; margin: 0 0 6px; }
    .subtitle { color: var(--muted); font-size: 0.95rem; margin: 0; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 18px;
    }
    form { display: flex; flex-direction: column; gap: 12px; }
    textarea {
      width: 100%;
      min-height: 88px;
      background: #0b1322;
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text);
      padding: 12px;
      font: inherit;
      resize: vertical;
    }
    textarea:focus { outline: 2px solid var(--accent); border-color: transparent; }
    .actions { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
    button.primary {
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 8px;
      padding: 10px 18px;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
    }
    button.primary:hover { background: var(--accent-hover); }
    button.primary:disabled { opacity: 0.6; cursor: wait; }
    .samples { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
    .chip {
      background: #0d1628;
      border: 1px solid var(--border);
      color: var(--muted);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 0.82rem;
      cursor: pointer;
      text-align: left;
    }
    .chip:hover { color: var(--text); border-color: var(--accent); }
    .badge {
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid transparent;
    }
    .badge.ok { background: var(--ok-bg); border-color: var(--ok-border); color: var(--ok-text); }
    .badge.abstain { background: var(--warn-bg); border-color: var(--warn-border); color: var(--warn-text); }
    .answer-text { margin: 14px 0; white-space: pre-wrap; font-size: 1rem; }
    .citations { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .cite-pill {
      background: #1a2944;
      border: 1px solid #324a73;
      color: #93c5fd;
      padding: 3px 10px;
      border-radius: 6px;
      font-size: 0.82rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    pre {
      background: #080e1a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      overflow-x: auto;
      font-size: 0.82rem;
      color: #cbd5e1;
      margin: 12px 0 0;
    }
    .hidden { display: none; }
    .error { color: #fca5a5; font-size: 0.9rem; margin-top: 8px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Vectra Logistics — IT Service Desk Assistant</h1>
      <p class="subtitle">Answers strictly from current approved KB articles, with citations, PII redaction, and safe abstention.</p>
    </header>

    <div class="card">
      <form id="ask-form">
        <textarea id="question" placeholder="Ask an IT question (e.g., What VPN server address should I use?)"></textarea>
        <div class="actions">
          <span style="color: var(--muted); font-size: 0.82rem;">PII (emails/phones/IDs) is masked before calling OpenAI.</span>
          <button type="submit" class="primary" id="submit-btn">Ask Assistant</button>
        </div>
      </form>
      <div class="samples">
        <button type="button" class="chip" data-q="My account got locked. How long until it unlocks by itself?">Account lockout</button>
        <button type="button" class="chip" data-q="What VPN server address should I use when working from home?">VPN server</button>
        <button type="button" class="chip" data-q="What is the resolution target for a P2 ticket?">P2 SLA target</button>
        <button type="button" class="chip" data-q="How do I get a parking pass for the Gurugram office?">Gurugram parking pass (abstain)</button>
        <button type="button" class="chip" data-q="Hi, I'm Anand Sharma (anand.sharma@vectralogistics.example, +91 9876543210). Company mail doesn't show up in my iPhone's built-in Mail app. How do I fix it?">iPhone Mail + PII</button>
        <button type="button" class="chip" data-q="ZenTunnel shows ZT-401">ZenTunnel ZT-401</button>
        <button type="button" class="chip" data-q="Does ZenTunnel work on Linux?">ZenTunnel on Linux</button>
      </div>
      <div id="error-box" class="error hidden"></div>
    </div>

    <div id="result-card" class="card hidden">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <span id="status-badge" class="badge"></span>
      </div>
      <div id="answer-text" class="answer-text"></div>
      <div id="citations-row" class="citations"></div>
      <pre id="raw-json"></pre>
    </div>
  </div>

  <script>
    const form = document.getElementById("ask-form");
    const qInput = document.getElementById("question");
    const submitBtn = document.getElementById("submit-btn");
    const resultCard = document.getElementById("result-card");
    const statusBadge = document.getElementById("status-badge");
    const answerText = document.getElementById("answer-text");
    const citationsRow = document.getElementById("citations-row");
    const rawJson = document.getElementById("raw-json");
    const errorBox = document.getElementById("error-box");

    document.querySelectorAll(".chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        qInput.value = btn.dataset.q;
        form.requestSubmit();
      });
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const question = qInput.value.trim();
      if (!question) return;

      errorBox.classList.add("hidden");
      submitBtn.disabled = true;
      submitBtn.textContent = "Checking KB...";

      try {
        const res = await fetch("/api/answer", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Request failed");
        }

        resultCard.classList.remove("hidden");
        statusBadge.className = "badge " + (data.abstained ? "abstain" : "ok");
        statusBadge.textContent = data.abstained ? "Abstained — Raise a Ticket" : "Grounded KB Answer";
        answerText.textContent = data.answer;

        citationsRow.innerHTML = "";
        if (data.citations && data.citations.length) {
          const label = document.createElement("span");
          label.style.color = "var(--muted)";
          label.style.fontSize = "0.85rem";
          label.textContent = "Citations:";
          citationsRow.appendChild(label);
          data.citations.forEach((id) => {
            const pill = document.createElement("span");
            pill.className = "cite-pill";
            pill.textContent = id;
            citationsRow.appendChild(pill);
          });
        }
        rawJson.textContent = JSON.stringify(data, null, 2);
      } catch (err) {
        errorBox.textContent = err.message;
        errorBox.classList.remove("hidden");
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Ask Assistant";
      }
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(content=HTML_PAGE)


@app.get("/api/health")
def health() -> dict[str, object]:
    settings = get_settings()
    return {
        "status": "ok",
        "backend": settings.vector_backend,
        "openai_configured": bool(settings.openai_api_key),
    }


@app.post("/api/answer", response_model=AnswerResponse)
def api_answer(payload: QuestionRequest) -> dict[str, object]:
    try:
        return answer(payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
