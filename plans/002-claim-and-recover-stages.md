# Plan 002: Claim and recover durable stages atomically

> **Executor instructions**: Follow every step and verification gate. Stop on a
> listed STOP condition rather than inventing distributed infrastructure. Update
> this plan's status in `plans/README.md` unless the orchestrator owns the index.
>
> **Drift check (run first)**:
> `git diff --stat 30936fb..HEAD -- wayfinder/domain.py wayfinder/store.py wayfinder/jobs.py backend/main.py backend/workflow.py tests/test_jobs.py tests/test_workflow_api.py`

## Status

- **Status**: DONE
- **Priority**: P1
- **Effort**: M
- **Risk**: MED
- **Depends on**: none
- **Category**: bug
- **Planned at**: commit `30936fb`, 2026-08-23
- **Issue**: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/21

## Why this matters

`StageRun` is the durable local queue, but `JobRunner` performs a read followed
by an unconditional transition to `running`. Two callers can therefore execute
the same idempotency key and a losing caller can mark a successfully completed
row failed. Separately, a process restart discards FastAPI's in-memory callback,
leaving durable batches permanently processing even though their completed
sub-stages are resumable.

## Current state

- `wayfinder/domain.py:288-307` gives `StageRun` a unique
  `(stage_key, idempotency_key)`, status, output artifact, and timestamps.
- `wayfinder/store.py:169-208` safely creates or retrieves that unique row.
- `wayfinder/jobs.py:44-70` then treats every non-completed, non-stale row as
  claimable, calls `start_stage_run`, executes, and can call `fail_stage_run` on
  a row another caller completed.
- `wayfinder/store.py:303-320` mutates start/failure state without comparing the
  prior status or owner.
- `backend/main.py:123-130` schedules work only from the submission request.
- `backend/workflow.py:279-316` reports a durable outer batch stage as pending or
  processing but exposes no startup recovery entrypoint.
- `tests/test_jobs.py:11-63` is the existing restart/retry pattern. Extend it
  rather than creating a new queue framework.
- Accepted constraint: SQLite WAL plus idempotent local stages is intentional;
  Redis, Celery, leases across machines, and cloud workers are out of scope.

## Commands you will need

| Purpose | Command | Expected on success |
|---------|---------|---------------------|
| Job tests | `python -m unittest tests.test_jobs -v` | all tests pass |
| Workflow tests | `python -m unittest tests.test_workflow_api -v` | all tests pass |
| Full gate | `python tools/verify.py --output /tmp/wf-improve-002.json` | exit 0, status `passed` |

## Suggested executor toolkit

- Use `diagnosing-bugs` to trace every StageRun caller before editing and `tdd`
  for the two-thread regression.
- Use `codebase-design` only for the existing store/runner seam; do not introduce
  a queue abstraction with one implementation.
- Ask an independent concurrency/code-review subagent to inspect compare-and-set,
  retry, and crash-recovery semantics.

## Scope

**In scope**:

- `wayfinder/store.py`
- `wayfinder/jobs.py`
- `backend/main.py`
- `backend/workflow.py`
- `tests/test_jobs.py`
- `tests/test_workflow_api.py`

**Out of scope**:

- Redis, Celery, multiprocessing, distributed locks, cloud queues, or multiple
  machines.
- Schema migrations or a new owner/lease table unless a proven SQLite
  compare-and-set cannot satisfy the local single-process contract.
- Automatic retry of legitimately failed analysis; only abandoned
  pending/running work is recovered.

## Git workflow

- Branch: `codex/wf-019-durable-stage-claims`
- Commit style: `fix: claim durable stages atomically`.
- Do not push or open another PR.

## Steps

### Step 1: Write the concurrency failure first

Extend `tests/test_jobs.py` with two independent `JobRunner`/store sessions that
race on one stage and a barrier-controlled operation. Assert exactly one owner
executes. The loser must reuse the completed artifact or receive a specific
busy result that `JobRunner` resolves by bounded local waiting; it must never
run the operation or change the owner's terminal state.

Also test owner failure followed by a normal retry and completion.

**Verify**: `python -m unittest tests.test_jobs -v` -> the new race test fails on
the old implementation for the expected duplicate-execution/state reason.

### Step 2: Add one atomic claim operation to the store

Replace the unconditional `start_stage_run` flow with one store method that uses
a conditional SQL `UPDATE` (or equivalent SQLite transaction) to transition a
claimable `pending` or `failed` non-stale row to `running`. Return whether this
caller acquired ownership plus the refreshed row.

Completion and failure must also be owner-safe in the local contract: a caller
that failed to claim cannot complete/fail the row, and failure must not overwrite
an already completed row. Reuse `updated_at_ms`; add no token/lease column unless
the conditional update cannot distinguish the owner inside the same process.

**Verify**: `python -m unittest tests.test_jobs -v` -> simultaneous execution is
one call, one artifact, and a completed non-stale StageRun.

### Step 3: Make JobRunner handle a concurrent owner deterministically

After `get_or_create_stage_run`, attempt the atomic claim. If another local
owner is running, poll that one row with a short bounded interval and reuse its
completed artifact. If it fails, surface its recorded error; if the bound
expires, return a clear busy/interrupted error without mutating the row.

Use a small module constant for the wait bound only if tests need deterministic
override. A condition variable or queue framework is unnecessary for the local
throughput target.

**Verify**: `python -m unittest tests.test_jobs -v` -> completed reuse, concurrent
success, concurrent failure, retry, stale-row rejection, and timeout all pass.

### Step 4: Recover abandoned batches on FastAPI startup

Add a `LocalWorkflowService` query that returns batch IDs whose outer `batch`
StageRun is `pending` or was left `running` by a previous process. On application
startup, first reset abandoned `running` rows to a claimable state because no
operation from the prior process can still exist, then schedule each batch once
through the same `run_batch` method. Keep strong references to startup tasks and
observe/log failures without terminating the API.

Do not auto-retry outer rows whose status is `failed`; the recorded failure is
actionable and may reflect a bad input rather than a crash.

**Verify**: add a workflow test that creates an unfinished batch with one
completed sub-stage, constructs a fresh service/startup recovery pass, and
asserts completion without re-running the completed sub-stage.

### Step 5: Run full recovery and release checks

Verify a normal submission still returns immediately, a concurrent duplicate
cannot double-run, a restarted batch resumes, and an intentionally failed batch
stays failed.

**Verify**: `python tools/verify.py --output /tmp/wf-improve-002.json` -> exit 0.

## Test plan

- Extend `tests/test_jobs.py`; use `threading.Barrier`, `threading.Event`, and
  temporary SQLite/artifact roots. No sleep-based ordering.
- Extend `tests/test_workflow_api.py` using its temporary service/store pattern.
- Cases: two successful owners, loser cannot fail winner, owner failure/retry,
  abandoned-running startup recovery, pending startup recovery, completed-stage
  reuse, failed batch not auto-retried.

## Done criteria

- [x] One idempotency key executes at most once concurrently.
- [x] A non-owner cannot overwrite completed or failed state.
- [x] Startup resumes pending/abandoned batches once and reuses completed stages.
- [x] Legitimately failed batches remain failed until an explicit retry path.
- [x] Focused tests and `tools/verify.py` pass.
- [x] No distributed runtime or files outside Scope were added.

## STOP conditions

- SQLite conditional updates cannot provide an atomic claim in the existing
  engine/session configuration; report exact evidence before changing schema.
- Correct recovery requires deciding whether a failed user source should retry;
  leave it failed and defer that product policy.
- A fix would require Redis/Celery or multiple-process ownership.

## Maintenance notes

If the runtime later becomes multi-process or cloud-hosted, replace the local
startup assumption with an explicit lease/heartbeat design. Reviewers should
focus on terminal-state monotonicity, transaction boundaries, bounded waiting,
and restart behavior after partial stage completion.
