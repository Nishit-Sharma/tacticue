# Claim and recover durable stages atomically

Type: implementation
Status: resolved
Ticket: WF-019
GitHub: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/21
Source plan: `plans/002-claim-and-recover-stages.md`
Blocked by: none

## Goal

Make SQLite `StageRun` ownership atomic in the local single-process runtime and
resume abandoned pending/running batches when the API restarts, without adding a
distributed queue.

## Acceptance

- Two callers for one idempotency key execute the operation at most once; a
  losing caller cannot overwrite the owner's terminal state.
- Completed stages are reused, failed owners can be retried explicitly, and
  bounded waiting reports a clear busy/interrupted outcome.
- Startup resumes pending/abandoned batches exactly once and reuses completed
  sub-stages; legitimately failed batches are not auto-retried.
- Barrier/event-based concurrency tests, restart tests, and `tools/verify.py` pass.
