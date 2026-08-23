# Wayfinder

Wayfinder is a local-first Valorant VOD analyzer for fast professional opponent preparation. It ingests individual map VODs or long broadcasts, keeps broadcast state separate from game state, stops replay and transition footage from becoming round evidence, and exposes reviewed scouting dossiers with explicit confidence and unknowns.

## Architecture

- `wayfinder/` contains local ingestion, durable SQLite jobs, source/round truth, review corrections, tactical analysis, dossiers, veto forecasts, and portable acceleration contracts.
- `backend/` exposes the local FastAPI workflow. It uses SQLite WAL and content-addressed artifacts; Redis, Celery, Postgres, cloud services, and authentication are not required.
- `website/` is the Next.js analyst interface for Ingest, Review, Dossier, legacy analysis timelines, and visualizations.
- `cv_processing/` contains the legacy detector adapters retained by the reviewed Wayfinder extraction path.

## Prerequisites

- Python 3.11+
- Node.js 20+
- `ffmpeg` and `yt-dlp` dependencies needed by the source and extraction paths
- Optional reviewed model checkpoints for detector or accelerator-specific stages

## Run locally

From the repository root, create a Python environment and start FastAPI:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

In a second terminal, start the website:

```bash
cd website
npm ci
BACKEND_URL=http://127.0.0.1:8000 npm run dev
```

Open [http://localhost:3000/upload](http://localhost:3000/upload). Add one local path or supported YouTube/Twitch URL per line, then enter the Target Team and one exact Meta Window. The page reports every source/stage independently and exposes associated Map Games without waiting for the rest of the batch.

Local data defaults to:

- `data/wayfinder.sqlite3`
- `data/artifacts/`

Override those paths with `WAYFINDER_DB_PATH` and `WAYFINDER_ARTIFACTS_PATH`.

## Analyst workflow

1. **Ingest** accepts local files and YouTube/Twitch URLs in one batch. Invalid sources fail independently.
2. **Review** presents critical ambiguities, source evidence, competing facts, and the downstream effect before recording an append-only correction.
3. **Dossier** presents the emergency brief, map playbooks, pattern evidence, Round explorer, and Veto Forecast. Expand a claim to inspect evidence, Observations, sample/denominator, confidence, contradictions, and unknowns.

The Round explorer uses live stage intervals only. Replay and replay-transition wall time is excluded, and Setup through Resolution remains visible alongside Reaction and Pivot evidence.

## Local API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Check local SQLite connectivity and execution mode. |
| `POST` | `/workflow/batches` | Submit `sources`, `target_team`, and `meta_window_id`; returns a batch immediately. |
| `GET` | `/workflow/batches/{batch_id}` | Read per-source/stage progress and progressively available Map Games. |
| `GET` | `/workflow/review` | List unresolved ambiguity records and correction evidence. |
| `POST` | `/workflow/review/corrections` | Record an audited correction and invalidate affected stages. |
| `GET` | `/workflow/dossiers/{target_team}?meta_window_id=...` | Read the latest matching completed dossier or an explicit partial/unknown contract. |
| `GET` | `/analyses` | List legacy analysis/event records. |
| `GET` | `/analyses/{id_or_ext_id}` | Read a legacy analysis payload. |

Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Verification

```bash
python3 -m unittest discover -s tests -v
cd website
npm test
npm run build
```

The Core ML and ONNX hardware tests skip explicitly when their optional runtime dependencies are unavailable.

## Tools

- `tools/ground_truth.py` validates or manages Ground Truth packages.
- `tools/benchmark_m5.py` records truthful Apple Silicon timing, copy, and memory evidence.
- `tools/export_coreml.py` and `tools/export_onnx.py` export reviewed portable model artifacts.
- `tools/site_mask_builder.py` and `tools/convert_mask_coords.py` manage versioned map geometry inputs.
