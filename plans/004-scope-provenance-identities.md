# Plan 004: Make observation and correction identities scope-safe

> **Executor instructions**: Preserve original reviewed labels and immutable
> correction rows while fixing canonical identity and effective-history rules.
> Run every gate; stop instead of rewriting historical rows. Update the plan
> index when done unless the orchestrator owns it.
>
> **Drift check (run first)**:
> `git diff --stat 30936fb..HEAD -- wayfinder/reviewed_manifest.py wayfinder/analysis/aggregate.py wayfinder/store.py wayfinder/corrections.py wayfinder/review.py backend/recompute.py backend/workflow.py tests/test_review.py tests/test_invalidation.py tests/test_end_to_end.py`

## Status

- **Status**: DONE
- **Priority**: P1
- **Effort**: M
- **Risk**: MED
- **Depends on**: `plans/003-validate-reviewed-companions.md`
- **Category**: bug
- **Planned at**: commit `30936fb`, 2026-08-23
- **Issue**: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/23

## Why this matters

Companion observation IDs are only unique inside one file but become global
dossier identifiers unchanged, so two valid VODs can collide. Correction
supersession is similarly under-scoped: any correction on the same target row can
supersede another kind, and a partial revision drops the predecessor's untouched
fields. Both defects break the evidence/provenance contract without modifying the
immutable original records.

## Current state

- `wayfinder/reviewed_manifest.py:242-268` enforces observation ID uniqueness
  only within one payload.
- `wayfinder/reviewed_manifest.py:220-237` assigns the raw local ID directly to
  `AnalysisObservation.id`.
- `backend/workflow.py:1041-1081` aggregates observations from every source.
- `wayfinder/analysis/aggregate.py:298-306` requires global uniqueness and raises
  on a collision.
- `wayfinder/store.py:250-264` permits supersession whenever target table and ID
  match; kind, Map Game, review item, and active-leaf status are not checked.
- `wayfinder/corrections.py:62-75` drops superseded rows wholesale and merges only
  active leaves, so partial revisions lose predecessor fields.
- `wayfinder/review.py:89-95` marks any review item key with any correction row as
  resolved, even when that row is no longer an effective leaf.
- Existing correction tests live in `tests/test_review.py`; effective recompute
  and multi-Map Game behavior live in `tests/test_invalidation.py`.
- Domain constraint: an Observation is a source-supported fact; Ground Truth
  supersedes detector output through an explicit immutable revision chain.

## Commands you will need

| Purpose | Command | Expected on success |
|---------|---------|---------------------|
| Review tests | `python -m unittest tests.test_review -v` | all tests pass |
| Recompute tests | `python -m unittest tests.test_invalidation -v` | all tests pass |
| E2E tests | `python -m unittest tests.test_end_to_end -v` | all tests pass |
| Full gate | `python tools/verify.py --output /tmp/wf-improve-004.json` | exit 0, status `passed` |

## Suggested executor toolkit

- Use `domain-modeling` to preserve Observation/Ground Truth terminology and
  `tdd` for revision-chain cases.
- Use `diagnosing-bugs` to trace every consumer of `AnalysisObservation.id` and
  `supersedes_id` before changing signatures.
- Have a code-review subagent independently audit provenance and recompute output;
  use Ponytail to avoid a generic event-sourcing framework.

## Scope

**In scope**:

- `wayfinder/reviewed_manifest.py`
- `wayfinder/store.py`
- `wayfinder/corrections.py`
- `wayfinder/review.py`
- `backend/workflow.py`
- `backend/recompute.py` only if its effective-correction call requires updating
- `tests/test_review.py`
- `tests/test_invalidation.py`
- `tests/test_end_to_end.py`

**Out of scope**:

- Rewriting or deleting historical correction rows.
- A global UUID service, event-sourcing framework, or database table for
  companion-local observation labels.
- Changing evidence artifact hashes or serving original source media.
- New correction kinds or review UI redesign.

## Git workflow

- Branch: `codex/wf-021-provenance-identities`
- Commit style: `fix: scope observation and correction histories`.
- Do not push or open another PR.

## Steps

### Step 1: Reproduce cross-source observation collisions

Create two reviewed generated-video sources in one batch. Give both a natural
local observation ID such as `round-1-setup`, but different source hashes and/or
Map Games. Assert the batch completes, both Observations survive, their canonical
IDs differ, and each claim still resolves its own evidence clip.

Also submit the same canonical source twice and assert byte-identical observations
are collapsed for aggregation rather than double-counted; conflicting reviewed
facts for the same canonical source/local ID must fail explicitly.

**Verify**: `python -m unittest tests.test_end_to_end -v` -> old implementation
fails the new valid-two-source case for duplicate observation identity.

### Step 2: Derive a stable canonical observation ID

Keep the companion-local ID as input/audit metadata, but derive the public
canonical ID deterministically from:

- source content SHA-256;
- canonical Map Game identity (or numeric ID after accepted persistence);
- companion-local observation ID.

Use a readable versioned prefix plus a SHA-256 digest; do not expose absolute
paths. The same source/Map Game/local ID must reproduce the same canonical ID on
rerun, while different sources or Map Games cannot collide. Update only the
minimum constructor/call signatures.

At batch aggregation, deduplicate exact canonical repeats before deriving claims.
If repeats disagree in context, kind, value, timestamp, evidence, location,
player, role, or attributes, raise a trust-boundary error rather than choosing.

**Verify**: two-source, repeated-source, conflicting-repeat, and rerun cases pass.

### Step 3: Define active correction chains by scope

In `WayfinderStore.apply_correction`, when `supersedes_id` is supplied, require
the predecessor to match:

- target type and target ID;
- correction kind;
- Map Game ID;
- review item key (both same value, including `None`);
- active-leaf status (no existing correction already supersedes it).

Reject branched revisions and cross-kind/cross-item supersession. Existing rows
remain immutable.

**Verify**: focused review tests reject cross-kind, cross-Map Game, cross-review
item, missing, and already-superseded predecessors.

### Step 4: Merge partial revisions over their chain

Change effective replacement evaluation so each active chain begins at its root
and applies replacement dictionaries in order to the leaf. Independent active
correction kinds on one target must then merge without deleting one another.
Detect cycles or broken predecessor scope defensively and fail with an actionable
error; do not silently choose an order.

Compute review-item resolution from effective active leaf chains, not every
historical row. A superseded correction only keeps an item resolved when its
active descendant still applies to that same review item.

**Verify**: partial score revision preserves untouched score fields; a side
revision cannot remove score; independent interval and live/replay corrections
both remain effective; branched/cyclic malformed history fails closed.

### Step 5: Prove recompute and dossier stability

Apply sequential corrections on different Map Games, revise one correction
partially, rerun the source, and assert both effective histories and unrelated
StageRuns remain correct. Ensure dossier evidence uses canonical observation IDs
and all links still resolve.

**Verify**: `python tools/verify.py --output /tmp/wf-improve-004.json` -> exit 0.

## Test plan

- Extend `tests/test_review.py` for correction-scope and active-leaf rules.
- Extend `tests/test_invalidation.py` for chain merge, recompute, unrelated-map
  preservation, and rerun safety.
- Extend `tests/test_end_to_end.py` for same local observation IDs across two
  sources and repeated canonical source behavior.
- Assert exact effective replacement dictionaries and evidence linkage, not only
  stage completion.

## Done criteria

- [x] Canonical observation IDs are stable and source/Map Game scoped.
- [x] Byte-identical repeated observations do not double-count; conflicts fail.
- [x] Supersession is same-kind, same-scope, and active-leaf only.
- [x] Partial correction revisions retain predecessor fields.
- [x] Review resolution reflects effective active chains.
- [x] Focused tests and `tools/verify.py` pass.

## STOP conditions

- An existing external consumer contract requires raw companion-local IDs as the
  public identifier; preserve an explicit `local_id` and report before breaking it.
- Historical persisted rows already contain a branched/cyclic chain in a real
  user database; do not rewrite them without a migration/recovery decision.
- Deduplicating a repeated source requires a new policy on statistical weighting;
  collapse exact canonical repeats and record the question rather than counting
  them twice.

## Maintenance notes

Any new correction kind must define its own chain scope and merge behavior in the
central correction policy. Any new reviewed import format must namespace its
local fact IDs before aggregation. Reviewers should inspect deterministic IDs,
chain ordering, review resolution, and repeated-source denominators.
