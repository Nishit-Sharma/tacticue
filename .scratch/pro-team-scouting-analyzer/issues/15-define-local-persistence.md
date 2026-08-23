# Define local persistence, resumability, and packaging

Type: grilling
Status: resolved
Blocked by: 07, 09, 14

## Question

What local storage, source-retention, intermediate-artifact, cache, job-state, retry, resume, model-data update, export, backup, and packaging contract gives a single analyst reliable operation without prematurely building cloud infrastructure?

## Answer

Use SQLite in WAL mode for canonical metadata, job state, timelines, evidence, corrections, and dossier records, with a content-addressed filesystem for source media, clips, frames, model artifacts, and larger stage outputs. Every job stage has an idempotency key, input/output version, status, progress, error, and retry metadata so interrupted work resumes from the last valid artifact.

Retain source references and hashes even when media is removed, and expose explicit cache/source cleanup, dossier export, database-plus-artifact backup, and restore verification. Package the first release as one local application and worker process; do not add Postgres, Redis, Celery, cloud object storage, accounts, or distributed scheduling until local throughput or collaboration requires them.
