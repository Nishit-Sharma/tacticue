# Plan 003: Validate reviewed companions before persistence

> **Executor instructions**: Follow the steps in order. Preserve the automatic
> unreviewed progressive path and stop if validation cannot be separated from
> durable writes without a broad workflow rewrite. Update the plan index when
> done unless the orchestrator owns it.
>
> **Drift check (run first)**:
> `git diff --stat 30936fb..HEAD -- wayfinder/reviewed_manifest.py backend/workflow.py wayfinder/indexer.py wayfinder/game_state.py tests/test_end_to_end.py tests/test_workflow_api.py`

## Status

- **Status**: DONE
- **Priority**: P1
- **Effort**: M
- **Risk**: MED
- **Depends on**: `plans/002-claim-and-recover-stages.md`
- **Category**: bug
- **Planned at**: commit `30936fb`, 2026-08-23
- **Issue**: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/22

## Why this matters

The README promises that a reviewed companion is fully validated before it is
persisted. Today observation IDs, timestamps, live-window ownership, veto data,
and media bounds are validated only after the manifest stage and canonical Map
Game/Round/StateInterval rows can be committed. A bad reviewed record therefore
fails the source but leaves trusted-looking durable state behind.

## Current state

- `wayfinder/reviewed_manifest.py:26-58` checks the contract, source hash,
  collection size, metadata, index samples, and Round signals. It does not parse
  every observation or veto despite the line-54 comment.
- `wayfinder/reviewed_manifest.py:201-239` validates full observations only after
  canonical `RoundContext` objects exist.
- `wayfinder/reviewed_manifest.py:242-268` validates observation uniqueness and
  live-window ownership late in the workflow.
- `backend/workflow.py:470-483` persists the manifest stage before probing media
  duration or completing those checks.
- `backend/workflow.py:511-562` persists canonical Game State inside the indexer's
  progressive callback.
- `backend/workflow.py:607-674` performs the remaining reviewed observation checks
  after those writes.
- `tests/test_end_to_end.py:88-312` is the reviewed-source contract pattern.
- Accepted truth boundary: Broadcast VOD is untrusted; Ground Truth is reviewed
  reference data. Invalid reviewed input must fail closed and must not become a
  Map Game, Round, StateInterval, Observation, Inference, or Recommendation.

## Commands you will need

| Purpose | Command | Expected on success |
|---------|---------|---------------------|
| Reviewed manifest tests | `python -m unittest tests.test_end_to_end -v` | all tests pass |
| Workflow tests | `python -m unittest tests.test_workflow_api -v` | all tests pass |
| Full gate | `python tools/verify.py --output /tmp/wf-improve-003.json` | exit 0, status `passed` |

## Suggested executor toolkit

- Use `domain-modeling` for the Ground Truth/durable-truth boundary and
  `diagnosing-bugs` to trace every write before the late validator.
- Use `tdd` with malicious/malformed companion fixtures. Use `code-review` or a
  separate trust-boundary subagent before merging.
- Do not use a frontend skill; this is a backend truth transaction.

## Scope

**In scope**:

- `wayfinder/reviewed_manifest.py`
- `backend/workflow.py`
- `tests/test_end_to_end.py`
- `tests/test_workflow_api.py`

**Out of scope**:

- Changing the reviewed companion contract version or inventing new annotation
  fields.
- Automatic model training, annotation management, or making companions required.
- Delaying automatic unreviewed Map Game publication; that path must remain
  progressive and fail closed for official Rounds.
- A broad split of `backend/workflow.py` unless a small prepare/commit seam is
  required by this plan.

## Git workflow

- Branch: `codex/wf-020-reviewed-validation`
- Commit style: `fix: validate reviewed companions before persistence`.
- Do not push or create a separate PR.

## Steps

### Step 1: Characterize every late failure and durable residue

Add table-driven reviewed-source cases for:

- duplicate or empty observation IDs;
- non-integer/negative/out-of-media timestamps;
- companion `end_ms` beyond probed source duration;
- observation outside a live canonical Round window;
- observation referencing a missing Round;
- invalid or mismatched veto input.

For each, assert source failure and zero new reviewed manifest stage, Map Game,
Round, StateInterval, observation/tactical stage, dossier, or veto record. The
ingested Source/artifact may remain because acquisition is valid and immutable.

**Verify**: `python -m unittest tests.test_end_to_end -v` -> new cases expose the
old durable residue before the fix.

### Step 2: Parse all trust-boundary record shapes up front

In `reviewed_manifest.py`, add the minimum structural parser for reviewed
observations that validates reviewed flag, non-empty/local-unique ID, integer
non-negative timestamp, Round identity fields, kind/value, evidence array,
team role, and attributes shape without needing a `RoundContext`.

Validate veto shape and target-team inclusion before persistence as well. Avoid
constructing a final `AnalysisObservation` until canonical contexts exist, but
return a typed/simple prepared value reused by the later constructor so schemas
cannot drift.

**Verify**: focused unit/E2E cases for malformed observation and veto shapes pass
without creating any durable workflow row.

### Step 3: Probe media bounds before accepting reviewed timing

Move `probe_duration_ms(source_path)` before the manifest StageRun. Validate:

- `end_ms <= duration_ms` with at most one source-frame tolerance only if probe
  rounding proves it necessary;
- every index sample, Round signal, and observation timestamp is within source
  bounds;
- ordered intervals/signals do not extend beyond reviewed `end_ms`.

Do not silently clamp reviewed timestamps; reject them with an actionable source
error because clamping changes Ground Truth.

**Verify**: overrun cases fail before manifest/game-state persistence; exact-end
and valid truncated-source fixtures still pass.

### Step 4: Split reviewed analysis into prepare then commit

For a reviewed override, run index fusion, canonical game-state reconstruction,
observation-window validation, and final observation construction in memory
first. Only after all reviewed facts validate should the workflow:

1. persist the reviewed manifest artifact/stage;
2. persist canonical Map Games/Rounds/StateIntervals;
3. materialize content-addressed evidence clips;
4. persist observation/tactical/dossier stages.

The automatic unreviewed path keeps its current progressive `on_deep_ready`
commit behavior. Reuse existing pure functions and introduce at most one small
prepared-result data structure; do not duplicate the entire workflow.

If clip materialization fails after the truth commit, keep the StageRun failed
and the truth auditable; this plan guarantees invalid reviewed facts do not
commit, not an impossible cross-filesystem/database transaction.

**Verify**: reviewed happy-path output remains semantically identical; every
late-validation regression leaves zero reviewed truth rows.

### Step 5: Verify restart and correction compatibility

Run reviewed-source analysis twice to prove idempotency, then apply an existing
correction and rerun to prove the corrected dossier remains effective. Confirm
Plan 002's concurrent owner cannot expose a partially prepared reviewed result.

**Verify**: `python tools/verify.py --output /tmp/wf-improve-003.json` -> exit 0.

## Test plan

- Extend existing generated-video/reviewed companion helpers; do not add media
  to Git.
- Query the temporary SQLite store after each rejected companion and assert exact
  table/stage absence.
- Cover happy path, truncated valid input, media-overrun, duplicate ID, missing
  Round, out-of-live-window, invalid veto, repeat/idempotency, and correction rerun.
- Keep automatic no-companion progressive tests green.

## Done criteria

- [x] Every companion collection and timing value is validated before reviewed
  manifest or canonical truth persistence.
- [x] Invalid companions leave only valid acquired Source/artifact state.
- [x] Automatic unreviewed Map Game publication stays progressive.
- [x] Reviewed happy path, rerun, and correction behavior remain green.
- [x] `tools/verify.py` passes and no file outside Scope changed except plan status.

## STOP conditions

- The only solution appears to be one transaction spanning SQLite and FFmpeg
  filesystem writes; preserve auditability and report the exact atomicity gap.
- Validation needs a new product decision about acceptable timing tolerance;
  reject rather than clamp and record the question for the user.
- The automatic unreviewed path would lose progressive publication.

## Maintenance notes

Future companion contract versions must add structural and cross-reference
validation to the prepare phase before any new durable truth write. Reviewers
should inspect the first write in `_analyze_source`, media-bound comparisons,
and parity between prepared observation schemas and final construction.
