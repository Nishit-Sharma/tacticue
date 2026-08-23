# VOD-Net: Valorant VOD Analysis Engine

VOD-Net converts Valorant VODs into queryable events, inferred round phases, and strategy summaries.

## Architecture

- **`cv_processing/`** — CV pipeline: YOLO (minimap agents), template matching, scoreboard OCR, replay detection, and round/phase segmentation (`round_phase.py`).
- **`backend/`** — FastAPI HTTP API, Celery worker (download + analysis + DB writes), PostgreSQL models.
- **`website/`** — Next.js UI: submit jobs, browse analyses, timeline, minimap, round summaries, conclusions.

## Prerequisites

- **Docker Desktop** — Postgres, Redis, API, and (in the default compose file) the Celery worker.
- **Node.js 20+** — for the Next.js app (run on the host).
- **Python 3.11+** — only required if you run the API/worker **locally** instead of in Docker.

Optional (better scoreboard OCR on Windows):

```powershell
setx TESSERACT_CMD "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
```

### Assets the pipeline expects

| Path | Purpose |
|------|--------|
| `data/model/oldmodel.pt` | YOLO weights (worker default). |
| `templates/` or `data/templates/` | Template images for UI/killfeed matching. |
| `data/site_masks/<map>.json` or `site_masks/<map>.json` | Minimap region polygons for location labels. |

Downloads land under `data/temp_downloads/<job_id>/` (created at runtime).

---

## Run the full pipeline (recommended)

The **end-to-end path** is: website → `POST /analyses/job` → Celery worker → `HybridGameEventExtractor` → PostgreSQL → UI reads `/analyses/...`.

### 1. Start infrastructure and services

From the repository root:

```powershell
docker compose up -d --build
```

Services:

| Service | Role |
|---------|------|
| `db` | PostgreSQL (`vodnet` / `vodnet` / DB `vodnet`, port **5432**). |
| `redis` | Celery broker/backend (port **6379**). |
| `backend` | FastAPI on **http://localhost:8000** (`/docs`, `/health`). |
| `worker` | Celery worker; runs `analyze_video_task` (download + CV + analytics). |

Wait until `backend` and `worker` are healthy/up. Check worker logs if jobs stay pending:

```powershell
docker logs -f vodnet_worker
```

### 2. Configure the website

Create `website/.env.local`:

```bash
NEXT_PUBLIC_BACKEND_URL=http://localhost:8000
BACKEND_URL=http://localhost:8000
```

- **`NEXT_PUBLIC_BACKEND_URL`** — browser and server fetches to the API (analyses, jobs, conclusions).
- **`BACKEND_URL`** — used by Next API routes that proxy to the backend (e.g. `POST /api/run`).

### 3. Run the Next.js app

```bash
cd website
npm install
npm run dev
```

Open **http://localhost:3000**, go to **Run Analysis** (`/upload`), paste a **YouTube** (or supported) VOD URL, pick a **map**, and start. The UI polls `GET /jobs/{job_id}` and navigates to the analysis when complete.

### 4. Verify the API directly (optional)

- **Health:** `GET http://localhost:8000/health`
- **Queue a job:**

```bash
curl -X POST http://localhost:8000/analyses/job ^
  -H "Content-Type: application/json" ^
  -d "{\"video_url\":\"https://www.youtube.com/watch?v=VIDEO_ID\",\"map_name\":\"ascent\"}"
```

Use the returned `job_id` with `GET http://localhost:8000/jobs/{job_id}` until `status` is `completed`, then open the analysis by numeric `result_id`: `GET http://localhost:8000/analyses/{result_id}`.

---

## Run the API and worker locally (development)

Use this when you want to edit Python code without rebuilding images. You still need **Postgres** and **Redis** (easiest: `docker compose up -d db redis` only, or run them yourself).

1. Create a virtualenv and install dependencies:

```powershell
cd path\to\valorant-vod-analyzer
python -m venv .venv
.\.venv\Scripts\activate
pip install -r backend\requirements.txt
```

2. Set environment variables (adjust if your DB/Redis differ):

```powershell
$env:DB_URL = "postgresql+psycopg2://vodnet:vodnet@localhost:5432/vodnet"
$env:REDIS_URL = "redis://localhost:6379/0"
$env:CORS_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"
```

3. Initialize tables (FastAPI does this on startup) and run the API from the **repo root** so `cv_processing` is importable:

```powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

4. In a second terminal (same venv, same env vars), run the worker:

```powershell
celery -A backend.worker.celery_app worker --loglevel=info
```

5. Run the website as in [Run the full pipeline](#3-run-the-nextjs-app) with `.env.local` pointing at `http://localhost:8000`.

**Note:** The default `backend/Dockerfile` only copies the `backend/` package. For a **fully self-contained** worker image that includes `cv_processing/`, you would extend the image or bind-mount the repo; many teams run the **worker** locally (as above) while using Docker only for `db` and `redis`.

---

## What the pipeline does (short)

1. **Download** — `yt-dlp` writes video under `data/temp_downloads/<job_id>/`.
2. **Extract** — `HybridGameEventExtractor` runs `HybridDetector` on sampled frames, scoreboard + replay handling, and builds `SampleSignal` streams.
3. **Rounds / phases** — `wayfinder/game_state.py` reconstructs canonical Rounds from corroborated evidence. `cv_processing/round_phase.py` keeps timer/gap output for diagnostics only.
4. **Analytics** — `cv_processing/analytics.py` uses canonical Rounds only; unresolved sources persist a `game_state_status` event instead of legacy fallback Rounds.
5. **UI** — Next.js calls the backend for analyses, rounds, and conclusions (with filesystem fallbacks for legacy local `data/.../report` layouts).

Re-running a job (or a new analysis) re-executes the full extraction; **old JSON files or old DB rows** from before a logic change will not update until you process again.

---

## API reference (minimal)

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | DB connectivity check. |
| `POST` | `/analyses/job` | Body: `video_url`, `map_name` — enqueues work, returns `job_id`. |
| `GET` | `/jobs/{job_id}` | Job status, error, and `result_id` (analysis primary key) when done. |
| `GET` | `/analyses` | List recent analyses and event counts. |
| `GET` | `/analyses/{id_or_ext_id}` | Full payload: `events`, `rounds`, `conclusions` (`id` numeric or `ext_id` string). |

---

## Tests

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

---

## Optional tools

- `tools/site_mask_builder.py` — draw minimap polygons; save to `site_masks/<map>.json`.
- `tools/convert_mask_coords.py` — convert mask coordinates to normalized minimap space.
- `tools/export_coreml.py` — export a reviewed TorchScript checkpoint to a fail-closed Core ML ML Program plus provenance sidecar (optional `coremltools`).
- `tools/benchmark_m5.py` — select VideoToolbox when it actually runs and emit the WF-012 timing/copy/memory report; inference remains explicitly gated until a reviewed checkpoint is supplied.

---

## Contributing

Keep backend and Next.js API routes aligned when response shapes change. If you change round segmentation, add or update tests under `tests/` and golden fixtures under `tests/fixtures/round_phase/`.
