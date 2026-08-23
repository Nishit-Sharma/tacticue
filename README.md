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

## Install once

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cd website
npm ci
cd ..
```

## Run locally

```bash
source .venv/bin/activate && python tools/dev.py
```

That one command starts FastAPI and Next.js. SQLite and the artifact directory are
created on demand; Postgres, Redis, Celery, Docker, accounts, and cloud services are
not part of the local runtime.

Open [http://localhost:3000/upload](http://localhost:3000/upload). Add one local path or supported YouTube/Twitch URL per line, then enter the Target Team and one exact Meta Window. The page reports every source/stage independently and exposes associated Map Games without waiting for the rest of the batch.

Local data defaults to:

- `data/wayfinder.sqlite3`
- `data/artifacts/`

Override those paths with `WAYFINDER_DB_PATH` and `WAYFINDER_ARTIFACTS_PATH`.

### Reviewed signal companions

The current detector checkpoints remain untrusted unless their reviewed manifests are
supplied. A local source may therefore have a compact human-reviewed companion at
`<source-path>.wayfinder.json`. The companion must use contract `1.0`, say
`"review_status": "reviewed"`, and contain the exact SHA-256 of the source. It can
carry sampled broadcast/HUD signals, official Round signals, reviewed Observations,
and reviewed veto inputs. Wayfinder validates the whole companion before persisting
it, then runs the normal Indexer, canonical Game State, tactics, dossier, and veto
paths. A missing companion never fabricates facts: the source finishes with explicit
unknowns. [The deterministic end-to-end test](tests/test_end_to_end.py) is the compact
contract example.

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
| `GET` | `/workflow/evidence/{sha256}` | Read a persisted evidence frame or clip by content hash. Original source media, unsafe MIME types, and paths outside the artifact root are rejected. |
| `GET` | `/analyses` | List legacy analysis/event records. |
| `GET` | `/analyses/{id_or_ext_id}` | Read a legacy analysis payload. |

Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Verification

```bash
python tools/verify.py --output data/verification-report.json
```

The verification tool runs Python/API/end-to-end tests, Ground Truth validation, the
website tests, focused ESLint, the production build, and `npm audit`. Core ML and ONNX
hardware tests skip explicitly when their optional runtime dependencies are
unavailable. The current non-breaking dependency remediation leaves three high
advisories in Next 15's bundled PostCSS/Sharp tree; npm only offers a breaking Next 16
upgrade, so the audit gate remains failed rather than being force-upgraded.

Release performance is measured separately:

```bash
WAYFINDER_BENCH_SINGLE_MAP=/absolute/map.mp4 \
WAYFINDER_BENCH_LONG_BROADCAST=/absolute/broadcast.mp4 \
python tools/benchmark.py --output data/benchmark-report.json
```

Both sources need hash-matched reviewed companions. The report checks the 30-minute
first-map, 90-minute full-dossier, and 5x cached-rerun budgets. It records peak memory
and temporary disk use. Without both representative sources on an actual M5 Pro the
gate is `gated`, not passed; Core ML and NVIDIA hardware remain explicit external
gates until measured.

## Tools

- `tools/ground_truth.py` validates or manages Ground Truth packages.
- `tools/dev.py` starts the complete local application.
- `tools/verify.py` runs local release checks and writes a machine-readable report.
- `tools/benchmark.py` measures representative end-to-end and cache budgets without treating synthetic samples as hardware evidence.
- `tools/benchmark_m5.py` records truthful Apple Silicon timing, copy, and memory evidence.
- `tools/export_coreml.py` and `tools/export_onnx.py` export reviewed portable model artifacts.
- `tools/site_mask_builder.py` and `tools/convert_mask_coords.py` manage versioned map geometry inputs.
