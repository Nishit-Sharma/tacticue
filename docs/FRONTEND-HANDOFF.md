# Tacticue analyzer continuation

## Goal and source

Continue the local professional Valorant analyzer, preserving its accepted workflow,
evidence boundaries, and user changes. This slice makes a running batch reopenable
after reload/navigation and keeps progress polling small and recoverable.

Baseline is `codex/wayfinder-v1` at `6ed02aa78a208e2e9e7df8c49e8b05e00b34666d`.
The original repository is `/Users/sharm1/Downloads/projects/valorant-vod-analyzer`.
Its tracked files were clean; its existing untracked `.scratch/` and `.gstack/`
material remains untouched. Implementation and runtime data are isolated in the
2026-10-15 task-9 workspace.

## Guidance and scope

Read the installed `end-to-end` and `frontend-aio` skills, Matt's `tdd`,
`codebase-design`, and `code-review`, and pstack's feature playbook as reference.
Use the public workflow service and browser flow as test seams under the user's
autonomous implementation/testing grant. Do not require another seam approval.
Independent Standards and Spec reviews were run using the selected Matt review
guidance. A fresh reviewer verified the repaired proxy cancellation finding.
Guidance source hashes are saved in the evidence manifest.

Roadmap sources are `plans/README.md` and the original local
`.scratch/wayfinder-autonomous-continuation-handoff.md`. Completed plans 001–005
are not reopened. The selected backlog covers small progress payloads and analyst
progress/recovery smoke coverage. No new detector, model promotion, game mechanic,
deployment, credential, or security-setting change is included.

## Design assessment before UI changes

Read `redesign-existing-projects` for the existing application assessment.
The rendered baseline has a coherent dark two-column ingest screen, established
Geist typography, red primary action, and legible source/status panels. Preserve
that composition and existing tokens. The observed primary-flow defect is that
submitting leaves the address at `/upload`; reloading returns to the empty form
and loses the visible batch. Progress failures have no immediate retry control.
Use a batch URL, inline reopening/error states, existing button styles, and
keyboard focus restoration. Do not add gallery-page composition or decoration.

## Findings

- Implemented: optional compact service responses retain source stages, errors,
  scope and Map Games, while omitting full source analyses. Public progress uses
  the compact response; internal analysis/correction paths keep detailed results.
- Verified: durable batch URL, sequential abortable polling, retry and loading/error
  states, reload and Back/Forward navigation, source-focus restoration, reconnect
  after backend restart, missing-batch handling, partial dossier navigation, and
  390px layout without horizontal overflow. Four explicit test batch creations
  still produced exactly four persisted batch records after navigation/recovery.
- Verified: the proxy forwards browser cancellation and bounds upstream fetch plus
  response-body consumption to 15 seconds. Both regression tests failed before
  the fix and passed afterward. This closes the independent review's P2 finding.
- Verified: progress retains separate successful/failed source outcomes, shows the
  recorded patch/phase label, and uses a useful terminal empty state. Full source
  analyses are absent from the live HTTP progress response.
- Verified baseline: Python suite, Ground Truth validator, manifest validator,
  website tests and focused ESLint pass. The exact external corpus's three media
  files match their hashes, sizes and probed metadata.
- Blocked baseline: normal production build cannot fetch Google Fonts and npm
  audit cannot reach its advisory service. Automatic review denied escalated
  network build access, citing the instruction against bypassing denials. No
  retry of that denied operation has been made. UI-only QA uses the existing
  cached font bytes and Next's documented internal test-response mechanism;
  that does not establish the normal release build or audit gate. The production
  compiler also passes with those cached font test inputs. It is labeled an
  offline compile rather than a normal release-gate pass.
- Evidence integrity: the expanded local reference accounts for 2,054 posts and
  782 candidates, with 92 Full and 617 Partial. Acquisition, sampled video frames,
  and caption review do not establish complete audiovisual review or current
  game validation. Full-core vision remains gated.

## Final evidence and review

Evidence root: `/Users/sharm1/Documents/Codex/2026-10-15/task-9/evidence`.

- `final-python-tests.log`: 247 tests, four explicit optional-runtime/hardware
  skips, exit 0. Existing runtime is Python 3.9.6. README requires 3.11+;
  Python 3.12.14 exists but does not have the project dependencies installed.
- `final-website-tests.log`: six tests passed, including cancellation/deadline
  regressions. `final-eslint.log` is clean. `offline-build.log` compiles and
  prerenders all routes using cached local font test inputs.
- `corpus-local-media.json`: all three exact external recordings match hashes,
  sizes and probed media metadata. This certifies bytes, not reviewed events.
- `browser-smoke-results.json`, `compact-api-response.json`, and
  `no-duplicate-batches.json`: browser/API acceptance observations.
- `final-batch-desktop.jpg` and `final-batch-mobile.jpg`: final rendered source.
  Connection interruption, backend recovery, missing batch and partial dossier
  screenshots are saved beside them.
- `guidance-sha256.json` and `final-verification.json`: guidance identities,
  check results and precise open gates.

Independent review found one P2 in the proxy's missing upstream cancellation;
it is fixed, regression-tested and independently rechecked. No material findings
remain. The original backend/frontend test servers and temporary browser tab
are stopped. No deployment, model promotion or security-setting change occurred.

## Open gates and next permitted work

The normal font-fetch build was denied escalated network access by automatic
review, which cited the instruction against bypassing denials. Retry that exact
operation only with materially new user approval. The npm advisory audit remains
network-blocked and has no fresh result.

The exact five-minute real-VOD rerun was interrupted with exit 130 after several
minutes to release the shared Mac. Its traceback identifies the OpenCV/Tesseract
killfeed path; no final report was produced and no new precision/recall or M5
performance is claimed. The timing-review candidate is not a compatible
`--review-labels` artifact; use the checked-in companion plus hash-bound kill
review decision for this source. Keep the historical 21-kill result labeled as
prior evidence until a rerun finishes.

Next steps are to provision the documented supported Python runtime, confirm
native Vision/decoder availability without changing security settings, and
sequence the exact-VOD rerun on the shared host. Continue the existing corpus
review and extraction roadmap; preserve partial-source and full-core-vision gates.
