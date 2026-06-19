# Running & Testing the Diesel PdM API

This guide shows how to **run the service with Docker** and how to **test every
endpoint** with a concrete, copy-paste example (login, ML `/predict`, RAG `/ask`,
the full `/diagnose` loop, admin, voice, etc.).

> The examples use `curl`. On Windows 11, `curl.exe` ships with the OS — run them
> from **Git Bash** (cleanest) or PowerShell. The absolute easiest way to try
> everything by hand is the auto-generated Swagger UI at **http://localhost:8000/docs**
> — click **Authorize**, paste a token (see below), and every endpoint gets a
> "Try it out" form.

---

## 1. Seed users (login credentials)

The project does **not** ship with a `user1 / user12345` account. Real accounts are
created by the seed script from passwords in `.env`. With the current `.env`:

| Username       | Password       | Role       | Can call                                            |
|----------------|----------------|------------|-----------------------------------------------------|
| `admin`        | `Admin123`     | manager    | everything, incl. all `/admin/*`                    |
| `engineer1`    | `Engineer123`  | engineer   | `/predict`, `/diagnose`, `/ask`, … (no `/admin/*`)  |
| `operator1`    | `Operator123`  | operator   | same as engineer (no `/admin/*`)                    |
| `eval_service` | `Eval123`      | engineer   | used by the eval harness                            |

> **Note:** these seed passwords are short (8 chars). That's allowed because the
> seed script writes them straight to the DB. **Self-registration via
> `/auth/register` requires a password of at least 12 characters** (e.g.
> `Operator123456`).

Create them (run once, on the host — the DB file is mounted into the container):

```bash
python -m src.api.seed_users
```

---

## 2. Run with Docker

### Prerequisites (one-time, on the host)
The trained ML artifacts and the RAG vector store are **mounted** into the
container, not baked into the image — so build them first:

```bash
# 1. Fill in .env (copy from .env.example) — JWT_SECRET_KEY and ANTHROPIC_API_KEY
#    are REQUIRED or the app refuses to start.
cp .env.example .env        # then edit

# 2. Train ML models (writes data/processed/*.pkl + src/ml/models/*.pkl)
#    -> normally done in the Colab notebooks; artifacts must exist before `up`.

# 3. Build the RAG store from the Perkins manual PDF
python -m src.rag.ingest

# 4. Seed the login users (writes data/users.db, which is mounted in)
python -m src.api.seed_users
```

### Start everything

```bash
docker compose up --build
```

This starts three services:

| Service     | URL                          | Purpose                              |
|-------------|------------------------------|--------------------------------------|
| **api**     | http://localhost:8000        | the FastAPI service (this guide)     |
| prometheus  | http://localhost:9090        | scrapes `/metrics`                   |
| grafana     | http://localhost:3000        | dashboards (admin / `$GRAFANA_ADMIN_PASSWORD`) |

Quick smoke test (no auth needed):

```bash
curl http://localhost:8000/health
# {"status":"ok"}

curl http://localhost:8000/health/ready
# {"status":"ready","ml_loaded":true,"rag_loaded":true,"model_version":{...}}
```

Stop with `Ctrl-C`, then `docker compose down`.

### Run without Docker (local dev)
```bash
pip install -r requirements.txt
python -m src.api.seed_users
uvicorn src.api.main:app --reload
```

---

## 3. Authenticate (get a token)

Every endpoint except `/health*`, `/`, `/metrics`, and `/docs` needs a
`Authorization: Bearer <token>` header.

```bash
# Log in and capture the access token into $TOKEN (Git Bash / Linux / macOS)
TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"engineer1","password":"Engineer123"}' \
  | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

echo "$TOKEN"
```

For admin-only endpoints, log in as `admin` / `Admin123` instead and use that token.

PowerShell equivalent:

```powershell
$r = Invoke-RestMethod -Uri http://localhost:8000/auth/login -Method Post `
  -ContentType "application/json" `
  -Body '{"username":"engineer1","password":"Engineer123"}'
$TOKEN = $r.access_token
```

---

## 4. A reusable sensor row (84 features)

`/predict` and `/diagnose` take **84 engine sensor features** (or a loose string of
them). Here is one real row from the 60 dB dataset (this one is a **Normal**
engine). Save it once and reuse:

```bash
ROW='[0.98729129292975,0.987537027917174,0.9876722852224936,0.987306245672309,0.98798855723802,0.9886422534241698,0.9718254364929396,0.9982651211827932,0.9981023310747006,0.9969831480319684,0.9981740752747624,0.9986553799517944,0.0,0.0438931297709923,0.0877862595419847,0.1316793893129771,0.1736641221374045,0.2175572519083969,0.2614503816793893,0.3053435114503817,0.3473282442748091,0.3912213740458015,0.4351145038167939,0.4790076335877862,0.5209923664122138,0.5648854961832062,0.6087786259541985,0.6526717557251909,0.6946564885496183,0.7385496183206107,0.7824427480916031,0.8263358778625954,0.8683206106870229,0.9122137404580152,0.9561068702290076,1.0,0.0339152503356918,0.010837003959086,0.1864505645349629,0.044676137482832,0.2120312810918022,0.5209326556245455,0.1458845257241042,0.0497525660230385,0.0536415083255964,0.0567953473823181,0.3702601730957768,0.9689034665137656,0.0494647620983889,0.0085814336965079,0.1751417046569572,0.024124989503297,0.0102534267931761,0.1508145326311576,0.0349466036766065,0.0229835636246193,0.0219534593089264,0.0054996166499003,0.0188307569236958,0.0323842699099252,0.7138259419911085,0.2400472190613838,0.2342204059940143,0.759708407505399,0.0155543937152432,0.354140126050802,0.9274261788778698,0.7750492581748087,0.1888730048386982,0.19128158863627,0.980621538329053,0.2577182381082264,0.6036999667203312,0.7524274204408722,0.6947809643534462,0.7885928332427488,0.9417449301891117,0.3960847763085016,0.8516150770498082,0.5431819325284105,0.909329842648444,0.7502474907037731,0.4358267184251878,0.044166992464767]'
```

> To exercise a **fault** path (and the RAG repair lookup), grab a row whose
> `Fault_type` column is `1` (Intake), `2` (Compression), or `3` (Fuel) from
> `data/csv/Features_2500RPM_60dB_full.csv` (drop the last two columns,
> `Fault_type` and `Severity`).

---

## 5. Test every endpoint

Below, `$TOKEN` is the engineer token from step 3 unless it says **(manager)**.

### Auth

```bash
# Login  → returns {access_token, refresh_token, role}
curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"engineer1","password":"Engineer123"}'

# Who am I  → {user_id, username, role}
curl -s http://localhost:8000/auth/me -H "Authorization: Bearer $TOKEN"

# Self-register a new operator (password MUST be >= 12 chars)
curl -s -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username":"newoperator","password":"NewOperator123"}'

# Refresh: swap a refresh token for a fresh access+refresh pair (old one is revoked)
curl -s -X POST http://localhost:8000/auth/refresh \
  -H "Content-Type: application/json" \
  -d '{"refresh_token":"<paste refresh_token from login>"}'

# Logout: revoke the current access token (optionally its refresh token too)
curl -s -X POST http://localhost:8000/auth/logout \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"refresh_token":"<paste refresh_token>"}'
```

### Health (no auth)

```bash
curl -s http://localhost:8000/health          # liveness
curl -s http://localhost:8000/health/ready     # readiness (artifacts loaded)
```

### ML — `/predict` (fault type + confidence + severity)

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"features\": $ROW}"
# → {"fault_type":"Normal","confidence":0.99,"severity":0.0,
#    "model_version":"xgboost:...","low_confidence":false,"request_id":"..."}
```

`/predict` also accepts a **loose string** of values (auto-normalized):

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"features":"0.98, 0.98, 0.98, ... (84 values, any separators)"}'
```

### ML — `/predict/batch` (up to 100 rows)

```bash
curl -s -X POST http://localhost:8000/predict/batch \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"features\": [$ROW, $ROW]}"
# → {"predictions":[...], "count":2, "latency_ms": 12.3}
```

### ML explainability — `/predict/{request_id}/explain`

```bash
# Use the request_id returned by a /predict call above:
curl -s "http://localhost:8000/predict/<request_id>/explain?top_k=5" \
  -H "Authorization: Bearer $TOKEN"
# → top-5 SHAP feature contributions (needs the `shap` package installed)
```

### Full loop — `/diagnose` (ML → RAG repair guidance)

```bash
curl -s -X POST http://localhost:8000/diagnose \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"features\": $ROW}"
# → {fault_type, confidence, severity, urgency, repair_summary, sources,
#    retrieved_chunks[...], figures[...]}
# (For "Normal" rows it short-circuits and does NOT call RAG. Use a fault row
#  to see repair_summary + cited Perkins manual sections.)
```

### Streaming diagnose — `/diagnose/stream` (Server-Sent Events)

```bash
curl -N -X POST http://localhost:8000/diagnose/stream \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"features\": $ROW}"
# Streams: 1) fault/urgency event, 2) repair-text token events, 3) final
#          {sources, guardrail, done:true} event.
```

### Async diagnose — `/diagnose/async` + poll

```bash
JOB=$(curl -s -X POST http://localhost:8000/diagnose/async \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"features\": $ROW}" \
  | python -c "import sys,json;print(json.load(sys.stdin)['job_id'])")

curl -s "http://localhost:8000/diagnose/jobs/$JOB" -H "Authorization: Bearer $TOKEN"
# → {job_id, status: pending|done|error, result, error}
```

### Feedback — `/diagnose/{request_id}/feedback`

```bash
curl -s -X POST "http://localhost:8000/diagnose/<request_id>/feedback" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"rating":1,"comment":"Spot on, fixed the intake leak"}'
# rating must be 1 (helpful) or -1 (not helpful)
```

### RAG Q&A — `/ask` (grounded answer over the Perkins manual)

```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question":"How do I check for low engine compression?"}'
# → {answer, sources:[manual section titles], figures:[...]}
```

### Agentic RAG — `/agent/ask` (needs `AGENT_ENABLED=true`)

```bash
curl -s -X POST http://localhost:8000/agent/ask \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question":"My engine has a fuel fault — what is the repair procedure?"}'
# → {answer, sources, tools_used:[...]}   (404 if AGENT_ENABLED is not set)
```

### Unified assistant — `/assistant` (auto-routes sensor vs. question)

```bash
# Question route (→ RAG, falls back to web search if manual doesn't cover it):
curl -s -X POST http://localhost:8000/assistant \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"input":"What causes black smoke from a diesel exhaust?"}'

# Sensor route (→ ML severity bands), pass loose numbers:
curl -s -X POST http://localhost:8000/assistant \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"input":"0.98 0.98 0.98 ... (84 values)"}'
# → {path: "question"|"sensor_data", answer (markdown), sources, fault_type, ...}
```

### Voice — `/voice/transcribe`, `/speak`, `/voice/ask` (needs `AUDIO_ENABLED=true`)

```bash
# Speech-to-text
curl -s -X POST http://localhost:8000/voice/transcribe \
  -H "Authorization: Bearer $TOKEN" \
  -F "audio=@question.wav"
# → {"text":"how do I change the oil filter"}

# Text-to-speech (returns MP3 bytes)
curl -s -X POST http://localhost:8000/speak \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text":"Replace the fuel filter and bleed the lines."}' \
  --output answer.mp3

# Full voice loop: speak a question, get a grounded answer (+ spoken reply)
curl -s -X POST http://localhost:8000/voice/ask \
  -H "Authorization: Bearer $TOKEN" \
  -F "audio=@question.wav" -F "speak=true"
# → {question, answer, sources, audio_base64 (MP3 of the answer)}
```

### Admin (manager token required — login as `admin` / `Admin123`)

```bash
ADMIN=$(curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"Admin123"}' \
  | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

# List / create / deactivate users
curl -s http://localhost:8000/admin/users -H "Authorization: Bearer $ADMIN"

curl -s -X POST http://localhost:8000/admin/users \
  -H "Authorization: Bearer $ADMIN" -H "Content-Type: application/json" \
  -d '{"username":"tech2","password":"TechPass12345","role":"engineer"}'

curl -s -X DELETE http://localhost:8000/admin/users/5 -H "Authorization: Bearer $ADMIN"

# Audit log (paged + filters), dashboard stats, severity trend
curl -s "http://localhost:8000/admin/audit?limit=20&endpoint=/diagnose" -H "Authorization: Bearer $ADMIN"
curl -s "http://localhost:8000/admin/stats?days=7"  -H "Authorization: Bearer $ADMIN"
curl -s "http://localhost:8000/admin/trends?fault_type=Compression&window=7" -H "Authorization: Bearer $ADMIN"

# Feedback log + NPS, uncertain (active-learning) queue + labelling
curl -s http://localhost:8000/admin/feedback  -H "Authorization: Bearer $ADMIN"
curl -s http://localhost:8000/admin/uncertain -H "Authorization: Bearer $ADMIN"
curl -s -X POST http://localhost:8000/admin/uncertain/<sample_id>/label \
  -H "Authorization: Bearer $ADMIN" -H "Content-Type: application/json" \
  -d '{"corrected_label":"Fuel"}'   # one of: Normal, Intake, Compression, Fuel

# Model versioning
curl -s http://localhost:8000/admin/model/versions -H "Authorization: Bearer $ADMIN"
curl -s -X POST http://localhost:8000/admin/model/activate \
  -H "Authorization: Bearer $ADMIN" -H "Content-Type: application/json" \
  -d '{"version":"v1"}'
curl -s "http://localhost:8000/admin/model/compare?days=7" -H "Authorization: Bearer $ADMIN"

# Wipe the RAG store (then rebuild with: python -m src.rag.ingest)
curl -s -X POST http://localhost:8000/admin/rag/clear -H "Authorization: Bearer $ADMIN"
```

### Observability / misc

```bash
curl -s http://localhost:8000/metrics            # Prometheus metrics (no auth)
# http://localhost:8000/docs                     # Swagger UI (interactive)
# http://localhost:8000/                         # redirects to the demo UI
```

---

## 6. Run the automated test suite & eval harness

```bash
pytest                       # all unit/integration tests
pytest tests/test_data.py -v # one file
python -m eval.run           # the headline eval harness (ML + retrieval + LLM-judge)
```

---

## Endpoint cheat-sheet

| Method | Path                              | Auth      | What it does                          |
|--------|-----------------------------------|-----------|---------------------------------------|
| POST   | `/auth/login`                     | none      | get access + refresh token            |
| POST   | `/auth/register`                  | none      | self-register operator (pw ≥ 12)      |
| GET    | `/auth/me`                        | any       | current identity                      |
| POST   | `/auth/refresh`                   | none*     | rotate tokens                         |
| POST   | `/auth/logout`                    | any       | revoke token(s)                       |
| GET    | `/health`, `/health/ready`        | none      | liveness / readiness                  |
| POST   | `/predict`                        | any       | ML fault + severity                   |
| POST   | `/predict/batch`                  | any       | ML on 1–100 rows                      |
| GET    | `/predict/{rid}/explain`          | any       | SHAP feature attributions             |
| POST   | `/diagnose`                       | any       | full ML → RAG repair loop             |
| POST   | `/diagnose/stream`                | any       | SSE streaming diagnose                 |
| POST   | `/diagnose/async`                 | any       | submit async job                      |
| GET    | `/diagnose/jobs/{job_id}`         | any       | poll async job                        |
| POST   | `/diagnose/{rid}/feedback`        | any       | thumbs up/down                        |
| POST   | `/ask`                            | any       | grounded manual Q&A                   |
| POST   | `/agent/ask`                      | any       | agentic tool-calling Q&A              |
| POST   | `/assistant`                      | any       | auto-route sensor vs question         |
| POST   | `/voice/transcribe`               | any       | speech → text                         |
| POST   | `/speak`                          | any       | text → speech (MP3)                   |
| POST   | `/voice/ask`                      | any       | voice question → spoken answer        |
| *      | `/admin/*`                        | manager   | users, audit, stats, models, RAG mgmt |
| GET    | `/metrics`                        | none      | Prometheus                            |

\* `/auth/refresh` takes a valid refresh token in the body, not a bearer header.
