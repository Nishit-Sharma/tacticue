# Plan 005: Bound automatic broadcast indexing and reject false slates

> **Executor instructions**: This path may emit candidates but never official
> Round truth. Improve resource use without weakening fail-closed behavior. Run
> the negative fixtures and full gate; stop if a change needs real-corpus tuning
> that is unavailable. Update the plan index unless the orchestrator owns it.
>
> **Drift check (run first)**:
> `git diff --stat 30936fb..HEAD -- wayfinder/extraction/automatic_broadcast.py wayfinder/extraction/decode.py cv_processing/scoreboard_detector.py tests/test_extraction_contract.py tests/test_coreml_parity.py tests/test_end_to_end.py tests/test_broadcast_signals.py`

## Status

- **Status**: DONE
- **Priority**: P1
- **Effort**: M
- **Risk**: MED
- **Depends on**: none
- **Category**: perf
- **Planned at**: commit `30936fb`, 2026-08-23
- **Issue**: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/24

## Why this matters

The automatic coarse index is the critical path for a nine-hour broadcast. It
currently can launch up to seven Tesseract processes per sample and retains every
raw frame in a 128-frame decode chunk (about 760 MiB at 1080p). Its structural
slate fallback also measures raw nonzero grayscale pixels, which labels almost
any normal colorful frame as a slate candidate and can turn ordinary HUD loss
after live play into a false terminal Map Game end.

## Current state

- `wayfinder/extraction/automatic_broadcast.py:32-43` plans at most 4,000 samples
  and decodes in 128-frame chunks.
- `wayfinder/extraction/automatic_broadcast.py:58-74` receives a complete
  `DecodeResult.frames` tuple before detecting any frame.
- `wayfinder/extraction/automatic_broadcast.py:88-95` unconditionally invokes
  scoreboard OCR, general OCR, and replay detection.
- `cv_processing/scoreboard_detector.py:91-128` can invoke Tesseract four times
  across two scoreboard crops; `:175-196` adds two replay OCR calls; general OCR
  adds one more.
- `wayfinder/extraction/decode.py:349-388` allocates and retains one
  `width * height * 3` buffer for every selected frame before returning.
- `wayfinder/extraction/automatic_broadcast.py:188-194` uses
  `cv2.countNonZero(gray) / size`; typical non-black video has center density near
  1.0, so `structural_slate` is normally true.
- `wayfinder/extraction/automatic_broadcast.py:112-119` treats that structural
  candidate as PRE_MAP before live play and MAP_END after any live overlay.
- `tests/test_end_to_end.py:57-85` validates black frames with rendered text, not
  negative desk, colorful gameplay, replay, highlight, or transient HUD-loss
  frames.
- Accepted truth constraint: replay/transition/desk footage never advances Game
  State, EOF never proves completion, and unsupported evidence remains unknown.

## Commands you will need

| Purpose | Command | Expected on success |
|---------|---------|---------------------|
| Decode tests | `python -m unittest tests.test_extraction_contract tests.test_coreml_parity -v` | pass, optional hardware skip remains explicit |
| Broadcast/E2E tests | `python -m unittest tests.test_broadcast_signals tests.test_end_to_end -v` | all tests pass |
| Full gate | `python tools/verify.py --output /tmp/wf-improve-005.json` | exit 0, status `passed` |
| Benchmark truth | `env -u WAYFINDER_BENCH_SINGLE_MAP -u WAYFINDER_BENCH_LONG_BROADCAST python tools/benchmark.py --output /tmp/wf-improve-005-benchmark.json` | exit 1, status `gated` |

## Suggested executor toolkit

- Use `benchmark` for call-count/memory evidence, `diagnosing-bugs` for false
  state transitions, and `tdd` for the negative generated corpus.
- Use `codebase-design` only to share the existing decode loop between tuple and
  visitor consumers; avoid a new pipeline framework.
- Use a performance subagent and a separate round-truth/code-review subagent.
  Real-media QA remains an external corpus gate, not an excuse to tune by guess.

## Scope

**In scope**:

- `wayfinder/extraction/automatic_broadcast.py`
- `wayfinder/extraction/decode.py`
- `cv_processing/scoreboard_detector.py` only for reusable cheap/OCR seams
- `tests/test_extraction_contract.py`
- `tests/test_coreml_parity.py`
- `tests/test_broadcast_signals.py`
- `tests/test_end_to_end.py`
- `tests/fixtures/broadcast_signals/` for compact generated/metadata fixtures

**Out of scope**:

- Claiming real M5 performance without representative sources.
- Producing official Rounds, agents, utility, or tactics from these candidates.
- Model training, a new OCR engine/dependency, INT8, or cloud/GPU orchestration.
- Lowering the accepted 30/90-minute budgets.

## Git workflow

- Branch: `codex/wf-022-bounded-auto-index`
- Commit style: `perf: bound automatic broadcast indexing`.
- Do not push or open another PR.

## Steps

### Step 1: Add a generated negative broadcast corpus

Create deterministic small frames/video segments representing:

- colorful non-HUD gameplay-like motion;
- desk/intermission with arbitrary digits;
- replay/highlight text and replayed HUD;
- valid top HUD frames;
- one- and two-sample transient HUD loss;
- explicit MAP/agent-select text;
- explicit final-score/MAP COMPLETE text.

Assert ordinary colorful/desk frames cannot become structural PRE_MAP/MAP_END,
transient HUD loss cannot terminally end a candidate, replay cannot own live
state, and explicit repeated markers still produce the intended candidates.
Keep official Rounds empty without reviewed signals.

**Verify**: focused broadcast/E2E tests fail against the permissive old fallback
for the expected false-slate reason.

### Step 2: Make structural layout evidence genuinely conservative

Replace raw grayscale `countNonZero` with cheap normalized features that detect a
specific HUD/text layout (for example thresholded foreground/edge density in
fixed ROIs plus variance) and return confidence/feature evidence, not a bare
boolean. Most normal frames must fail the cheap gate.

Structural evidence alone may request OCR, but it must not assert terminal
`post_map_slate`. MAP_END requires an explicit OCR/template marker or reviewed
signal supported across the existing temporal minimum. A missing HUD becomes
unknown, never map end.

Do not hard-code colors from one broadcast package. Leave thresholds as named
module constants with generated regression coverage; any real-corpus calibration
remains an external measured task.

**Verify**: negative corpus stays unknown/desk/replay as appropriate; explicit
map markers remain detectable; no official Round is fabricated.

### Step 3: Collapse OCR into a gated cascade

Run cheap structural/template checks first. Only run scoreboard OCR when the HUD
ROI passes the HUD candidate gate; only run replay OCR when cheap replay template
or transition features justify it; only run slate/full text OCR when the frame is
a slate candidate. Stop trying alternate/inverted crops after required fields are
resolved.

Add injectable OCR call functions or a narrow counter seam so tests can assert a
hard per-frame call budget without launching Tesseract. Target zero OCR calls for
most negative frames and at most two calls for a candidate frame. If reliable ROI
mapping can be retained, compose compatible ROIs into one OCR image; otherwise a
gated small number of calls is preferable to a clever parser.

**Verify**: generated sequence preserves candidate outputs and asserts bounded
OCR call counts. The long-source plan remains capped at 4,000 samples.

### Step 4: Visit decoded frames without retaining the chunk

Extract the existing OpenCV/VideoToolbox decode loops into one internal visitor
path that sends each validated `Frame` to a callback immediately and returns
`DecodeStats`. Implement current `decode_selective` by collecting through that
visitor so its public tuple contract and parity tests remain unchanged.

Update `AutomaticCandidateStream` to collect only small `IndexSample` results per
chunk (or yield them after the visitor returns), never raw frame buffers. Preserve
the corrected nonzero VideoToolbox seek, exact frame/timestamp checks, pipe cleanup,
copy counts, backend/fallback fields, and progressive callback timing.

**Verify**: a focused test holds weak references or counts live frame buffers and
proves the automatic visitor does not retain the full chunk. Existing selective
decode and VideoToolbox parity tests remain unchanged and green.

### Step 5: Measure honestly and run all gates

Record generated-fixture wall time, OCR call count, planned/decoded frames, peak
retained frames, and candidate output before/after in test diagnostics. Do not
write a passing M5 release report from synthetic results.

Run the no-source benchmark and confirm it remains `gated`; do not change its
budgets or external gates in this plan.

**Verify**: full `tools/verify.py` passes; no-source benchmark exits 1/gated.

## Test plan

- Unit-test cheap feature/OCR cascade with generated arrays and injected OCR
  functions; no real child processes needed for call-count tests.
- Test decode visitor order, timestamps, cleanup on callback error, empty plan,
  nonzero seek, and bounded retained-frame count.
- Extend generated-video E2E with desk/replay/transient HUD-loss negatives and an
  explicit positive map sequence.
- Keep automatic official Round output empty without reviewed truth.

## Done criteria

- [x] Structural evidence alone never creates MAP_END.
- [x] Generated colorful/desk/replay/HUD-loss negatives do not create a terminal
  selected Map Game.
- [x] OCR call count is zero for most negatives and bounded for candidates.
- [x] Automatic indexing does not retain all raw frames in a decode chunk.
- [x] Progressive publication, nonzero seek, decode stats, and fail-closed Round
  behavior remain green.
- [x] Full verify passes; real benchmark remains explicitly gated.

## STOP conditions

- A threshold choice depends on unavailable real footage; keep it fail-closed,
  add an explicit unknown, and record the exact calibration question.
- Reducing OCR calls lowers a reviewed positive fixture's recall with no cheap
  discriminator; preserve the call and report measured evidence.
- Streaming requires changing the public `DecodeResult` contract used by other
  acceleration paths; keep that contract and add the visitor underneath it.

## Maintenance notes

Every new broadcast package should add positive and negative reviewed samples
before changing thresholds. Reviewers should reject performance claims based on
synthetic media, any MAP_END path lacking explicit terminal evidence, and any
optimization that changes official truth semantics.
