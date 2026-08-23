# Wayfinder analyst interface

Install with `npm ci` in this directory. From the repository root, start the complete
local application with:

```bash
source .venv/bin/activate && python tools/dev.py
```

The UI proxies workflow and evidence requests to the local FastAPI service at
`BACKEND_URL` (default `http://127.0.0.1:8000`). See the repository README for the
ingest, review, dossier, verification, and benchmark workflow.
