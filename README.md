# IntelliModel

An end-to-end automated ML pipeline platform powered by LLM agents (Claude via Anthropic). Upload a CSV, and IntelliModel automatically preprocesses the data, recommends models, generates and validates training code, optionally improves it, trains the final model, and exposes a live prediction API — all orchestrated through a React UI backed by a LangGraph pipeline.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Repository Structure](#repository-structure)
3. [Technology Stack](#technology-stack)
4. [Getting Started](#getting-started)
5. [Environment Variables](#environment-variables)
6. [API Reference](#api-reference)
7. [Authentication](#authentication)
8. [Deployment API](#deployment-api)
9. [Contributing](#contributing)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         React Frontend (Vite)                        │
│   LandingPage  ·  Google OAuth  ·  PipelineView (7 steps)           │
└────────────────────────────┬────────────────────────────────────────┘
                             │ HTTP + SSE  (port 9000)
┌────────────────────────────▼────────────────────────────────────────┐
│            IntelliModel REST API  (intellimodel.api)                 │
│   FastAPI · LangGraph checkpointer · HITL interrupt gates            │
│                                                                      │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │               LangGraph StateGraph pipeline                   │   │
│  │                                                               │   │
│  │  profile → clarify → preprocess → recommend → validate       │   │
│  │       → improve → train → register                           │   │
│  │                                                               │   │
│  │  Human-in-the-loop gates at: clarify · select · review ·     │   │
│  │  confirm · deploy  (interrupt() — resumes without re-run)    │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                      │
│  ┌──────────────────────┐   ┌──────────────────────────────────┐    │
│  │  Google OAuth Auth   │   │  Training Memory (SQLite catalog) │    │
│  │  HTTP-only cookies   │   │  fingerprints · warm-start        │    │
│  └──────────────────────┘   └──────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────────┘
                             │ port 8000
┌────────────────────────────▼────────────────────────────────────────┐
│              Deployment API  (deployment/main.py)                    │
│  /predict  ·  /predict_raw  ·  /features  ·  /health                │
│  Loads latest *_full.pkl; sentinel-column preprocessing at inference │
└──────────────────────────────────────────────────────────────────────┘
```

All LLM work (preprocessing plan, code generation, model recommendation, validation, improvement) is done by **Claude** (`claude-3-5-sonnet-latest`) via LangChain's `ChatAnthropic`. Pipeline state is persisted in a SQLite checkpointer — jobs survive server restarts and support time-travel replay.

---

## Repository Structure

```
IntelliModel/
├── backend/
│   ├── intellimodel/           # Core LangGraph pipeline package
│   │   ├── api.py              # FastAPI REST surface (port 9000)
│   │   ├── graph.py            # StateGraph definition
│   │   ├── nodes.py            # Compute + gate node functions
│   │   ├── schemas.py          # IntelliModelState, TaskType, Stage enums
│   │   ├── runtime.py          # Checkpointer + resume helpers
│   │   ├── predict.py          # Predictor class (processed + raw)
│   │   ├── profiling.py        # Dataset profiler (no raw rows to LLM)
│   │   ├── config.py           # LLM factory, job_dir helper
│   │   ├── mcp_server.py       # MCP tool server (optional)
│   │   ├── llm/                # LLM node implementations
│   │   └── utils/              # Code executor, self-heal helpers
│   │
│   ├── auth/
│   │   ├── router.py           # Google OAuth + session cookie routes
│   │   ├── db.py               # SQLite users + sessions schema
│   │   └── google_verify.py    # JWT verification
│   │
│   ├── training_memory/        # Optional warm-start catalog
│   │   ├── db.py               # training_catalog.db schema
│   │   ├── ingest.py           # record_run_after_preprocess()
│   │   ├── decision.py         # decide_warm_start()
│   │   └── routes.py           # /api/training/similar/{job_id}
│   │
│   ├── deployment/
│   │   ├── main.py             # Prediction API (port 8000)
│   │   └── requirements.txt
│   │
│   ├── data/                   # SQLite databases (gitignored)
│   ├── runs/                   # Per-job artifacts (gitignored)
│   ├── requirements.txt
│   ├── .env.example
│   └── Datasets/
│       └── stock_prediction_dataset.csv   # Sample dataset
│
├── Frontend/
│   ├── src/
│   │   ├── App.tsx             # Router + RequireAuth
│   │   ├── main.tsx            # GoogleOAuthProvider bootstrap
│   │   ├── PipelineView.tsx    # 7-step pipeline UI
│   │   ├── api/
│   │   │   └── client.ts       # Typed API client
│   │   └── components/
│   │       ├── pipeline/       # Step components (Upload → Deploy)
│   │       └── landing/        # Navbar, Hero, etc.
│   ├── .env.example
│   └── package.json
│
├── LICENSE
├── CONTRIBUTING.md
└── README.md
```

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | Vite 5, React 18, TypeScript, TanStack Query, react-router-dom, shadcn/ui (Radix), Tailwind CSS, `@react-oauth/google` |
| **Backend API** | Python 3.11+, FastAPI, Uvicorn, Server-Sent Events |
| **Pipeline** | LangGraph `StateGraph`, `SqliteSaver` checkpointer, `interrupt()` HITL gates |
| **LLM** | Anthropic Claude (`claude-3-5-sonnet-latest`), LangChain `ChatAnthropic` |
| **ML** | scikit-learn, XGBoost, LightGBM, pandas, numpy, joblib |
| **Auth** | Google OAuth 2.0, HTTP-only session cookies, SQLite |
| **Persistence** | SQLite (auth + training catalog + checkpointer), `.pkl` model artifacts |

---

## Getting Started

### Prerequisites

- Python 3.11+
- Node.js 18+
- [Anthropic API key](https://console.anthropic.com/)
- [Google OAuth 2.0 Web client ID](https://console.cloud.google.com/) (optional — leave empty for local dev without auth)

### 1. Clone the repository

```bash
git clone https://github.com/your-org/IntelliModel.git
cd IntelliModel
```

### 2. Backend setup

```bash
cd backend
pip install -r requirements.txt

cp .env.example .env
# Edit .env: set ANTHROPIC_API_KEY and GOOGLE_OAUTH_CLIENT_ID
```

Start the pipeline API:

```bash
uvicorn intellimodel.api:app --host 0.0.0.0 --port 9000
```

> **Do not use `--reload`** — the pipeline writes checkpoint files on every step; file-system watchers restart the server mid-job.

### 3. Frontend setup

```bash
cd Frontend
npm install

cp .env.example .env.local
# Edit .env.local: set VITE_API_BASE_URL and VITE_GOOGLE_CLIENT_ID
```

```bash
npm run dev
```

Open [http://localhost:5173](http://localhost:5173).

### 4. (Optional) Deployment prediction server

After completing a full training run:

```bash
cd backend/deployment
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## Environment Variables

### `backend/.env`

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | **Yes** | Anthropic API key — used by Claude for all LLM steps |
| `GOOGLE_OAUTH_CLIENT_ID` | No | Google OAuth Web client ID — required for sign-in |
| `INTELLIMODEL_CORS_ORIGINS` | No | Comma-separated allowed origins (default: `localhost:5173`) |
| `INTELLIMODEL_COOKIE_SECURE` | No | Set `true` in HTTPS production |
| `TRAINING_MEMORY_DECISION_ENABLED` | No | Enable warm-start from prior runs (default: `false`) |
| `TRAINING_MEMORY_POLICY` | No | `none` or `warm_start_if_compatible` |

### `Frontend/.env.local`

| Variable | Required | Description |
|---|---|---|
| `VITE_API_BASE_URL` | **Yes** | Backend URL, e.g. `http://localhost:9000` |
| `VITE_GOOGLE_CLIENT_ID` | No | Google OAuth client ID — leave empty to skip auth in dev |

---

## API Reference

### Pipeline API (port 9000)

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/upload` | Upload CSV, set target column and goal |
| `POST` | `/api/preprocess/{job_id}` | Start preprocessing + model recommendation |
| `POST` | `/api/validate/{job_id}` | Validate selected models |
| `POST` | `/api/improve/{job_id}` | Run improvement agent |
| `POST` | `/api/confirm_improvement/{job_id}` | Accept improved code |
| `POST` | `/api/discard_improvement/{job_id}` | Discard improvement |
| `POST` | `/api/train/{job_id}` | Full training on selected model |
| `GET` | `/api/status/{job_id}` | Poll current job state |
| `GET` | `/api/stream/{job_id}` | SSE log stream |
| `GET` | `/api/deployment/{job_id}` | Prediction URLs + example payload |
| `GET` | `/api/health` | Health check |
| `POST` | `/api/auth/google` | Exchange Google credential for session cookie |
| `GET` | `/api/auth/me` | Current user info |
| `POST` | `/api/auth/logout` | Clear session |

### Deployment API (port 8000)

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Model load status |
| `GET` | `/features` | Processed feature names expected by model |
| `GET` | `/raw_features` | Original CSV column names |
| `POST` | `/predict` | Predict from processed feature values |
| `POST` | `/predict_raw` | Predict from original column values (auto-preprocesses) |

---

## Authentication

IntelliModel uses **Google OAuth 2.0** with HTTP-only session cookies (30-day expiry).

- Sign in via `POST /api/auth/google` — send the `credential` string returned by `@react-oauth/google`.
- All pipeline routes require a valid session cookie.
- Set `GOOGLE_OAUTH_CLIENT_ID` in both `backend/.env` and `Frontend/.env.local` to the same Web client ID from Google Cloud Console.
- For local development without OAuth, leave `VITE_GOOGLE_CLIENT_ID` empty.

---

## Deployment API

The separate deployment server (`backend/deployment/main.py`) loads the trained `.pkl` artifact and exposes `/predict_raw`. It accepts original column values and runs them through the exact same preprocessing the model was trained on via the **sentinel-column trick**: the user row is appended to the training data, the generated preprocessing script is run, and the result is extracted by a unique marker column. This means no separate preprocessing service is needed at inference time.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

[MIT](LICENSE)
