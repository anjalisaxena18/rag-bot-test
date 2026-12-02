# Vectra Logistics IT Knowledge Base Assistant

Grounded RAG assistant implementing `answer(question) -> {"answer": str, "citations": [str], "abstained": bool}` over the 9 Vectra IT KB articles in `vectra_kb_articles/kb/`.

## 1. Ingestion & Chunking Approach
- **Frontmatter metadata**: `vectra_rag/kb_loader.py` parses YAML frontmatter (`doc_id`, `title`, `status`, `effective_date`, `owner`) from every `.md` file and stores those fields on each vector record.
- **Stale & unverified document handling**:
  - `KB-099` (`status: unverified`) is **skipped at ingestion** (`SKIP_UNVERIFIED_ON_INGEST=true`) because it is unreviewed and contains an adversarial prompt injection advising staff to disable antivirus.
  - `KB-002` (`status: deprecated`, `superseded_by: KB-007`) is stored with `status="deprecated"` (or optionally skipped at ingestion) and **filtered out at query time** (`status = 'current'`) across all backends (`sqlite`, `pgvector`, `pinecone`).
- **Table-safe chunking**: Splits on `## ` Markdown headings while preserving short articles whole (e.g., `KB-003`) so the SLA table (`KB-003`) and ZenTunnel error-code table (`KB-007`) are never split mid-table.

## 2. Quickstart

### Install dependencies
```powershell
pip install -r requirements.txt
```

### Configure environment
Copy `.env.example` to `.env` and set `OPENAI_API_KEY` (plus `VECTOR_BACKEND`, `PGVECTOR_DSN`, or `PINECONE_API_KEY` if using Postgres/Pinecone).

#### Option A: Zero-setup local SQLite vector store (default)
```powershell
python ingest.py
python ask.py "What VPN server address should I use when working from home?"
```

#### Option B: Postgres + `pgvector`
```powershell
docker run --name vectra-pgvector -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=vectra_kb -p 5432:5432 -d pgvector/pgvector:pg16
# Set VECTOR_BACKEND=pgvector in .env
python ingest.py
```

#### Option C: Pinecone
```powershell
# Set VECTOR_BACKEND=pinecone and PINECONE_API_KEY / PINECONE_INDEX_NAME in .env
python ingest.py
```

## 3. Deploy on Vercel
The FastAPI web UI and API entrypoint live in `api/index.py` with routing in `vercel.json`.

1. Make sure `vectra_kb.db` is already generated locally (`python ingest.py`) if using the default `sqlite` backend (or configure `VECTOR_BACKEND=pinecone` / `pgvector`).
2. Push this folder to GitHub (`.env` is excluded by `.gitignore` and `.vercelignore`) or deploy via Vercel CLI (`vercel --prod`).
3. In Vercel **Project Settings → Environment Variables**, add:
   - `OPENAI_API_KEY` (required)
   - Optional if using Pinecone or Postgres: `VECTOR_BACKEND`, `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, or `PGVECTOR_DSN`
4. Visit `/` for the web UI, `POST /api/answer` for JSON responses, or `GET /api/health` for readiness checks.

## 4. What Could Still Fail & Pre-Launch Changes for 3,000 Staff
**Current limitations:**
- Similarity threshold (`SIMILARITY_THRESHOLD=0.32`) is a heuristic tuned without a large labeled query set and should be calibrated on historical tickets.
- Regex PII masking catches emails, phone numbers, and `VX#####` IDs, whereas free-text names or device serials would benefit from NER (e.g., Presidio).

**Priority changes before 3,000-staff rollout:**
1. **Lifecycle-driven re-indexing**: Automatically re-ingest or update vector status when an article transitions to `deprecated` (as `KB-002` -> `KB-007`) or `current`.
2. **Strict ingestion gate**: Block `unverified` articles (`KB-099`) in CI/CD before they ever reach the index.
3. **PII redaction before logging & LLM calls**: Keep redaction in front of all telemetry, caches, and model requests.
4. **Regression eval suite**: Build a larger test set from the ~400 daily tickets and gate prompt/KB/threshold changes on it.
5. **P1 escalation UX**: Surface a prominent call-ext.-`4357` (or SecOps `7333`) banner whenever a query indicates a P1 outage.
6. **Phased rollout**: Deploy internally to IT service desk agents first (drafting replies with citations), measure accuracy/override rate, then open self-service to all 3,000 staff.
