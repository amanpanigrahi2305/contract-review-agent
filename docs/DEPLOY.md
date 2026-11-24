# Deploy (free tier): Render + Neon

Recommended option: **one Render free web service** (this repo's Dockerfile: API, UI and
an embedded job worker) and **a Neon free Postgres** (pgvector is available on the free
plan). No Phoenix in the cloud; tracing stays off.

Why this pair: Render builds the existing Dockerfile from GitHub with no code change, and
Neon gives Postgres with pgvector for free. Render's free tier has no background workers,
so the app runs its worker loop inside the web process (`JOB_MODE=embedded`); jobs are
still stored in Postgres, so a restart picks up unfinished work.

Measured fit: the container used about 112 MiB idle and up to about 277 MiB while
processing the largest CUAD contract (332 KB of text), under Render's 512 MB free
instance. Measured locally with `docker stats` on the built image.

## Free-tier limits to know (checked 2026-11-23)

- Render free web services spin down after 15 minutes without traffic; the next request
  waits about a minute. 750 free instance hours per month. The filesystem is ephemeral:
  the spend ledger (`var/spend.json`), response cache and run log are lost on every restart
  or deploy.
- Neon free: 1 GB of storage per project, compute scales to zero after 5 minutes idle
  (the first query then takes a moment), 100 compute hours per project per month.

## Before you start: cost and access

The app has **no login**. Anyone with the URL can upload contracts, and with a real
`OPENAI_API_KEY` every upload costs about USD 0.02. Because the spend ledger resets when
Render restarts, `SPEND_LIMIT_USD` alone is not a hard cap in this setup. Do at least one:

- For a public demo, set `MODEL_MODE=fake` (keyword model, no tokens, no cost).
- For real models, create a separate OpenAI **project** with its own API key and set a
  monthly **budget limit** on that project in the OpenAI dashboard. Keep the URL private.

## Steps

### 1. Neon (database)

1. Sign in at https://neon.com and create a project (any region near your Render region,
   e.g. AWS us-east-1 / Ohio). Postgres 16 or 17 both work.
2. In **Connect**, choose the database `neondb`, turn **Connection pooling OFF** (the app
   holds session advisory locks and the LangGraph checkpointer uses its own pool, so it
   needs the direct host, not the `-pooler` host), and copy the connection string. It
   looks like:
   `postgresql://USER:PASSWORD@ep-xxxx.us-east-2.aws.neon.tech/neondb?sslmode=require`
3. Change the scheme for SQLAlchemy: `postgresql://` -> `postgresql+psycopg://`. This is
   your `DATABASE_URL`.
4. You do not need to create tables or the `vector` extension: the container runs
   `alembic upgrade head` on start (the first migration runs
   `CREATE EXTENSION IF NOT EXISTS vector`), and the LangGraph checkpoint tables are
   created on first start.

### 2. Render (app)

1. Make sure the repo is on GitHub (it can stay private) and sign in at
   https://dashboard.render.com with GitHub.
2. **New > Web Service**, pick `amanpanigrahi2305/contract-review-agent`, branch `main`.
3. Runtime: **Docker** (Render finds the `Dockerfile` at the root). Instance type:
   **Free**. Region: close to the Neon region.
4. Health check path: `/health`.
5. Add the environment variables below, then **Create Web Service**. The first build
   takes a few minutes (UI build + Python deps).
6. Open `https://<your-service>.onrender.com/` for the UI and
   `https://<your-service>.onrender.com/health` to check the DB connection
   (`{"status":"ok","db":"ok",...}`).

The Dockerfile's command runs migrations, then `uvicorn` on `$PORT` (Render sets it).

### 3. Environment variables (Render > Environment)

| Variable | Value | Notes |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://USER:PASSWORD@ep-xxxx....neon.tech/neondb?sslmode=require` | from step 1, direct (non-pooled) host |
| `JOB_MODE` | `embedded` | worker loop inside the web process |
| `MODEL_MODE` | `fake` for a public demo, or `openai` | |
| `OPENAI_API_KEY` | your project key | only with `MODEL_MODE=openai`; mark as secret |
| `CHAT_MODEL_SMALL` | `gpt-4.1-mini` | must appear in `client.models.list()` for the key |
| `CHAT_MODEL_LARGE` | `gpt-4.1` | |
| `EMBED_MODEL` | `text-embedding-3-small` | the schema has 1536-dim vectors |
| `VERIFY_WITH` | `large` (approach C) or `off` (approach B, cheaper) | |
| `SPEND_LIMIT_USD` | e.g. `2` | per process lifetime on Render (ledger resets on restart) |
| `CONTRACT_COST_CAP_USD` | `0.10` | per-contract cap; extra clauses are marked not processed |
| `MAX_UPLOAD_MB` | `10` | |
| `CORS_ORIGINS` | `https://<your-service>.onrender.com` | the UI is served from the same origin |
| `SPEND_LEDGER_PATH` | `/app/var/spend.json` | default works; ephemeral on Render |

Leave `PHOENIX_COLLECTOR_ENDPOINT` unset (tracing off). Never put the API key in the repo.

### 4. Smoke test after deploy

1. `GET /health` returns `"db":"ok"`.
2. In the UI, upload a short TXT contract; the status goes Queued -> Processing -> Done or
   Needs Review within about a minute (longer if the service or Neon was asleep).
3. Open the contract, click a clause: the quote is highlighted in the contract text.
4. Review: enter your name, accept one item; **Export CSV** (top right) shows your name in the
   `reviewer` column.

## Alternative: Google Cloud Run + Neon

Also works with the same image and variables, but Cloud Run needs a billing account,
and `JOB_MODE=embedded` needs CPU outside requests (`--no-cpu-throttling`, which is not
free). Render is simpler for a free demo.
