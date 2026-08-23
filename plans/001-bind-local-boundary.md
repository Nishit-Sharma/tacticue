# Plan 001: Bind the local analyst boundary and contain legacy file routes

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving on. If a
> STOP condition occurs, stop and report instead of improvising. When done,
> update this plan's row in `plans/README.md` unless the orchestrator owns it.
>
> **Drift check (run first)**:
> `git diff --stat 30936fb..HEAD -- tools/dev.py website/package.json website/src/app/api/_utils.js 'website/src/app/api/analysis/[id]/visualizations/route.js' 'website/src/app/api/conclusions/[id]/route.js' 'website/src/app/api/masks/[map]/route.js' website/src/lib`
> If an in-scope path changed, compare it with the Current state before editing.

## Status

- **Status**: DONE
- **Priority**: P1
- **Effort**: S
- **Risk**: LOW
- **Depends on**: none
- **Category**: security
- **Planned at**: commit `30936fb`, 2026-08-23
- **Issue**: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/20

## Why this matters

Wayfinder intentionally has no authentication because its first release is a
single-analyst, local-only tool. FastAPI binds to loopback, but Next currently
listens on all interfaces and exposes proxies that can submit local paths and
record corrections. Three retained legacy routes also let request parameters
choose a filesystem base without first proving that base is below the intended
data root.

## Current state

- `tools/dev.py:27-43` launches FastAPI with `--host 127.0.0.1`, then launches
  `npm run dev` without an equivalent host restriction.
- `website/package.json:7-9` defines `next dev --turbopack` and `next start`.
- `website/src/app/api/_utils.js:3-10` has path helpers but no fixed-root
  containment helper.
- `website/src/app/api/analysis/[id]/visualizations/route.js:5-24` checks that
  `img` stays below a directory selected by the request-controlled `id`; it
  never proves that directory stays below `data/`.
- `website/src/app/api/conclusions/[id]/route.js:17-67` decodes `id` and joins it
  into `data/${id}/report` without a root check.
- `website/src/app/api/masks/[map]/route.js:13-23` joins the decoded map value
  below each configured mask directory without a root check.
- The evidence endpoint is the secure exemplar: `backend/workflow.py:405-433`
  resolves the candidate, proves it remains below the artifact root, checks the
  allowlisted MIME type, and verifies the file hash before serving it.
- Domain constraint from `CONTEXT.md`: use Target Team/Opponent terminology and
  preserve the local-only first-release boundary; do not add accounts or auth.

## Commands you will need

| Purpose | Command | Expected on success |
|---------|---------|---------------------|
| Focused JS tests | `cd website && npm test` | exit 0, all Node tests pass |
| Full frontend lint | `cd website && npx eslint src` | exit 0 |
| Frontend build | `cd website && npm run build` | exit 0 |
| Repository gate | `python tools/verify.py --output /tmp/wf-improve-001.json` | exit 0, report status `passed` |

## Suggested executor toolkit

- Use `cso` or the security lane of `thermos` if available to review the final
  trust boundary; use `tdd` for path-containment regressions.
- Use `code-review` after implementation and the in-app browser/local QA tooling
  to confirm the UI remains reachable only on loopback.
- A merger subagent should independently inspect every filesystem-serving route.

## Scope

**In scope**:

- `tools/dev.py`
- `website/package.json`
- `website/src/app/api/_utils.js`
- `website/src/app/api/analysis/[id]/visualizations/route.js`
- `website/src/app/api/conclusions/[id]/route.js`
- `website/src/app/api/masks/[map]/route.js`
- `website/src/lib/path-boundary.test.js` (create)

**Out of scope**:

- Authentication, accounts, TLS, remote/LAN access, cloud hosting.
- The content-addressed `/workflow/evidence/{sha256}` endpoint; it already has a
  stronger source/media/hash boundary.
- Redesigning or deleting the legacy analysis UI.

## Git workflow

- Branch: `codex/wf-018-local-boundary`
- Use conventional commits matching the branch history, for example
  `fix: bind Wayfinder to loopback`.
- Do not push or create a second PR; the orchestrator merges this into PR #2.

## Steps

### Step 1: Bind both Next launch modes to loopback

Change `website/package.json` so both `dev` and `start` explicitly pass hostname
`127.0.0.1`. Keep FastAPI's existing loopback host. Do not add a configurable
public host in this first-release plan.

Add a focused Python assertion in the existing release-tool test only if the
launch command cannot be checked through the Node/package test without adding a
new test runner.

**Verify**: `python -m unittest tests.test_release_tools -v` -> all tests pass and
the launch contract asserts loopback for both services.

### Step 2: Add one fixed-root path helper

In `_utils.js`, add the minimum helper that:

1. accepts an already-resolved trusted root plus untrusted path segments;
2. resolves the final candidate;
3. accepts the root itself or a descendant using `path.relative`, never a string
   prefix comparison;
4. rejects absolute segments, traversal, NULs, and an escaped result with a
   small typed error or `null` contract used consistently by the routes.

Export it for Node tests. Do not create a class or dependency.
Update `website/package.json` so `npm test` discovers both schema and path
boundary `*.test.js` files; do not leave the security regression behind a
one-off command that the release gate never runs.

**Verify**: `cd website && node --test src/lib/path-boundary.test.js` -> valid
children pass; `..`, encoded/decode-result separators, absolute paths, and
same-prefix sibling roots fail.

### Step 3: Route every legacy read through the helper

- For visualizations, prove `id/visualizations` stays below repository `data/`,
  then prove `img` stays below that fixed directory. Serve only regular files
  with existing supported image extensions.
- For conclusions, prove the report directory stays below `data/` before either
  JSON read. Preserve the repository-root legacy fallback because it is not
  request-selected.
- For masks, validate each requested map file below each configured mask root.
  A configured absolute `DATA_MASKS_DIR` is a trusted root, not an untrusted
  child; the request-derived filename still must stay below it.
- Return the routes' existing not-found/empty contracts for invalid paths; do not
  expose resolved local paths in errors.

**Verify**: `cd website && npm test && npx eslint src && npm run build` -> exit 0.

### Step 4: Launch-check the boundary

Start `python tools/dev.py`, inspect listeners with the host's read-only socket
tool, and request `http://127.0.0.1:3000/upload`. Confirm port 3000 and 8000 both
listen only on loopback. Exercise one valid mask/visualization route and one
encoded traversal attempt; the valid route retains its contract and the invalid
request returns no local file content.

**Verify**: `python tools/verify.py --output /tmp/wf-improve-001.json` -> exit 0.

## Test plan

- Model the Node test after `website/src/lib/schema.test.js` using `node:test`
  and `node:assert/strict`; add no browser-test dependency.
- Cover fixed-root descendants, root equality if required by a caller,
  same-prefix sibling directories, `..`, absolute children, separators after
  decode, and NUL.
- Cover valid simple analysis IDs, filenames, and map names through pure route
  helpers if route modules cannot be imported safely in Node.
- Retain the existing Python/API/E2E suite.

## Done criteria

- [x] Next dev and start commands bind to `127.0.0.1` explicitly.
- [x] All request-derived legacy filesystem reads use one fixed-root helper.
- [x] Traversal and same-prefix sibling cases are executable regression tests.
- [x] `cd website && npm test && npx eslint src && npm run build` exits 0.
- [x] `python tools/verify.py --output /tmp/wf-improve-001.json` exits 0.
- [x] No file outside Scope changed except the plan status row.

## STOP conditions

- A supported analysis ID intentionally contains `/` or `\\` as data rather than
  as a separator; report the real compatibility case before inventing escaping.
- LAN access is a documented first-release requirement; it contradicts the
  accepted local-only security boundary and needs user approval.
- Securing a route appears to require broad legacy UI removal.

## Maintenance notes

If remote/shared access is added later, replace the loopback assumption with an
explicit authenticated deployment design. Reviewers should scrutinize decoded
route parameters, configured external mask roots, symlink behavior, regular-file
checks, and error responses for path disclosure.
