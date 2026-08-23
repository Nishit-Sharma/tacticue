# Wayfinder MVP implementation graph

Exploration date: 2026-08-23
Repository: `/Users/sharm1/Downloads/projects/valorant-vod-analyzer`
Scope source: `CONTEXT.md` and `.scratch/pro-team-scouting-analyzer/`

## Outcome

Rebuild the current VOD-Net prototype as a single-analyst, local-first Wayfinder MVP that accepts local files, YouTube/Twitch URLs, or bulk URL lists; automatically isolates relevant Map Games from individual-map uploads or multi-Series broadcasts; reconstructs evidence-safe official Rounds; progressively publishes evidence-linked Target Team dossiers for every Official Map in the selected Meta Window; and produces a rule-aware Veto Forecast.

The MVP must run well on an M5 Pro. It must also preserve one versioned model/output contract and produce a parity-checked NVIDIA artifact, but cloud orchestration is not part of this graph.

## Accepted product decisions carried into implementation

- VLR and rib.gg are independent Riot-derived operational feeds; Riot publications supply patch/rule context where available. Provider lineage, URL, retrieval time, raw values, disagreements, and analyst corrections remain visible.
- Broadcast State and canonical Game State are separate timelines. Replay, transition, desk, and intermission footage never advances Game State or contributes tactical evidence.
- Setup is part of a Round and belongs to the following Round. EOF never proves a Round or Map Game ended.
- The dossier has four primary surfaces: emergency brief, Official Map playbook, pattern library, and evidence-backed Round explorer. Claims expose evidence, sample size, confidence, contradictions, and unknowns.
- The evidence chain is `Source -> Segment -> Series -> MapGame -> Round -> StateInterval` and `RawSample -> Detection -> Observation -> Inference -> Recommendation`. Detector confidence and scouting confidence are separate.
- Meta aggregation uses the exact Patch Window/Competition Phase intersection, raw counts, recency, general versus opponent-specific splits, side/composition splits, and opportunity-adjusted denominators.
- Long broadcasts use a cheap full-source pass followed by deep analysis only for relevant Map Games. Results appear progressively; corrections invalidate only affected downstream artifacts.
- Tactical interpretation is deterministic/statistical first. An LLM may summarize already-supported claims later but may not invent evidence or decide truth.
- Veto forecasting is a sequential, rule-constrained probabilistic simulator.
- Persistence is SQLite in WAL mode plus content-addressed filesystem artifacts. Stage outputs are idempotent and resumable; Postgres, Redis, and Celery are removed from the first release.
- Official Map assets live in a versioned registry. Unknown map revisions block geometry-dependent observations instead of silently using a nearby version.

## Current-code salvage boundary

### Reuse after tests prove it

- `cv_processing/hybrid_detector.py`: YOLO loading, normalized minimap crop, detection serialization.
- `tools/site_mask_builder.py`, `tools/convert_mask_coords.py`, and `data/site_masks/ascent.json`: seed geometry tooling/data, not an all-map contract.
- `backend/serializers.py`: response-building pattern.
- `website/src/components/minimap-canvas.js`, `timeline.js`, `events-table.js`: display primitives after changing them from `Ally`/`Enemy` to Target Team/Opponent identities.
- The checked-in `.pt` checkpoints only as candidate artifacts. They are not accepted until their classes, training provenance, and reviewed-corpus performance are recorded.

### Replace or retire

- `cv_processing/round_phase.py`: timer jump/gap inference creates rounds from untrusted samples, ignores `is_scoreboard_trusted`, starts at the first sample, and ends the last round at the last sample.
- `cv_processing/scoreboard_detector.py`: one generic OCR strip plus pointwise replay detection cannot establish broadcast intervals or official score transitions. Its image preprocessing may be retained behind new detectors.
- `cv_processing/analytics.py`: elapsed-time bins and unproven string conclusions conflate detections, observations, inferences, and recommendations.
- `backend/worker.py`, `backend/database.py`, `backend/models.py`, `docker-compose.yml`: the default Postgres/Redis/Celery workflow conflicts with the accepted local-first persistence/resume contract.
- `website/src/app/api/run/route.js`: silently submits only the first URL and requires an analyst-supplied map.

Baseline check: `python3 -m unittest discover -s tests -p 'test_*.py'` passes 4 tests, but the only round fixtures are synthetic timer-reset/gap cases. They do not cover replay wipes, desks, pauses, halftime, overtime, map end, or truncation.

## Graph overview

```text
WF-001 domain/store ----+---- WF-004 local jobs -----------+
                       +---- WF-005 metadata/maps ---------+---- WF-008 game truth ---- WF-009 corrections
WF-002 truth corpus ----+---- WF-006 broadcast signals ---- WF-007 broadcast index ---+
WF-003 model contract --+-----------------------------------+---- WF-010 deep HUD -------+
                                                            +---- WF-011 tactical obs ---+---- WF-014 dossier
WF-003 + WF-010/011 ----------------------------------------+---- WF-012 M5 runtime -----+
                                                            +---- WF-013 NVIDIA artifact+
WF-005 ----------------------------------------------------------- WF-015 veto ----------+
WF-009 + WF-014 + WF-015 --------------------------------------------- WF-016 API/UI -------+
WF-002 + WF-007 + WF-012/013 + WF-014/015/016 ------------------------- WF-017 release gates
```

Initial frontier: **WF-001, WF-002, WF-003**.
After WF-001: **WF-004 and WF-005** can run concurrently.
After WF-002 + WF-003: **WF-006** can run while WF-004/WF-005 are underway.

## MVP tickets

### WF-001 — Establish the canonical evidence model and SQLite store

**Goal**

Implement the accepted domain records, provenance chain, correction history, content-addressed artifact references, and resumable stage/job state using the existing SQLAlchemy dependency with SQLite WAL. Detection confidence and claim confidence must be separate fields. Original detector output is immutable; Ground Truth supersedes it through explicit revision links.

**Likely files/modules**

- Add `wayfinder/domain.py`, `wayfinder/store.py`, `wayfinder/artifacts.py`.
- Replace `backend/database.py` and `backend/models.py`; update `backend/serializers.py`.
- Add `tests/test_store.py` and a temporary-directory SQLite fixture.

**Acceptance checks**

- A test creates Source, Segment, Series, MapGame, Round, StateInterval, RawSample, Detection, Observation, Inference, Recommendation, GroundTruthCorrection, Artifact, and StageRun records and traverses every provenance edge.
- Reopening the same SQLite file retains data, reports WAL mode, and an idempotency key prevents duplicate stage output.
- Applying a correction preserves the original record and records which downstream stage keys are stale.
- No production path requires Postgres, Redis, or Celery.

**Dependencies**: none.
**Concurrency**: initial-frontier ticket; can run with WF-002 and WF-003.

---

### WF-002 — Build the reviewed Ground Truth fixture and evaluation harness

**Goal**

Turn the truth contract into small, distributable fixtures and metrics before rewriting detectors. Include interval labels and official timeline labels for live observer feed, replay, replay transition, desk/intermission, pause/timeout, halftime, overtime, map end, truncated source, Setup, live start, and official Round resolution. Avoid checking large copyrighted VODs into Git; fixtures may reference locally supplied source hashes and store compact signal/annotation slices.

**Likely files/modules**

- Add `tests/ground_truth/schema.json`, `tests/ground_truth/*.json`.
- Add `wayfinder/evaluation.py`, `tools/ground_truth.py`, `tests/test_evaluation.py`.
- Replace the assumptions in `tests/fixtures/round_phase/` with accepted canonical labels while keeping legacy cases as regression inputs.

**Acceptance checks**

- Fixture validation rejects overlapping official rounds, replay-owned Game State, a following Setup assigned to the previous Round, and a complete Map Game without terminal evidence.
- Evaluation reports interval IoU/boundary error, round identity/order accuracy, replay leakage, completion/truncation accuracy, and claim evidence precision.
- The corpus has at least one labeled example of every listed edge case and at least two broadcast packages/resolutions; unavailable local media produces a clear skip rather than a false pass.

**Dependencies**: none.
**Concurrency**: initial-frontier ticket; can run with WF-001 and WF-003.

---

### WF-003 — Define the shared extraction/model contract and CPU reference path

**Goal**

Create one versioned frame, tensor, model-output, and postprocessing contract that all CPU, Apple, and NVIDIA paths share. Register existing checkpoints as untrusted candidates until class labels/provenance are known. Decode only requested timestamps/intervals and measure copies instead of running OpenCV sequentially over every frame.

**Likely files/modules**

- Add `wayfinder/extraction/contract.py`, `wayfinder/extraction/decode.py`, `wayfinder/extraction/models.py`.
- Refactor reusable pieces from `cv_processing/hybrid_detector.py`.
- Add `tests/test_extraction_contract.py` with reviewed frame/output fixtures.

**Acceptance checks**

- Given the same reviewed frames, CPU FP32 output is deterministic within declared tolerances and serializes to the versioned Detection schema.
- Unknown model classes/checkpoint metadata fail closed; they are never reported as named players, agents, or utility.
- Timestamp-selective decode reads only planned intervals and preserves source timestamp accuracy within one source frame.

**Dependencies**: none.
**Concurrency**: initial-frontier ticket; can run with WF-001 and WF-002.

---

### WF-004 — Implement local source ingestion, deduplication, and resumable jobs

**Goal**

Accept local video files, YouTube/Twitch URLs, and newline/bulk URL lists. Probe before download, fingerprint sources, cache them, create resumable stage runs, expose progress, and allow a Target Team hint without requiring map clipping or an analyst-supplied map.

**Likely files/modules**

- Add `wayfinder/ingest.py`, `wayfinder/jobs.py`, `wayfinder/cli.py`.
- Refactor `_download_video` from `backend/worker.py`; remove Celery dispatch.
- Update `backend/main.py`; later WF-016 completes the public endpoints.
- Add `tests/test_ingest.py`, `tests/test_jobs.py`.

**Acceptance checks**

- A local file and mocked remote URL create the same Source when their content fingerprint matches.
- A bulk list schedules every valid input, reports each invalid input independently, and never drops entries after the first.
- Killing and restarting a job resumes from the last completed idempotent stage without re-downloading or repeating completed artifacts.
- Source paths/URLs are validated at the trust boundary and filenames cannot escape the artifact root.

**Dependencies**: WF-001.
**Concurrency**: can run with WF-005 and WF-006.

---

### WF-005 — Add competitive context ingestion and the versioned all-map registry

**Goal**

Normalize VLR and rib.gg snapshots independently into teams, rosters, Series, Map Games, scores, compositions, vetoes, Patch Windows, and Competition Phases. Add a versioned Official Map registry with source-date validity, layout revision, callouts, orientation, minimap transforms, and asset status for every map found in selected competition data.

**Likely files/modules**

- Add `wayfinder/competitive.py`, `wayfinder/meta.py`, `wayfinder/maps.py`.
- Add `data/maps/registry.json` and per-revision geometry files under `data/maps/<map>/<revision>/`.
- Migrate the Ascent seed from `data/site_masks/ascent.json`; reuse the mask tools.
- Add `tests/test_competitive.py`, `tests/test_maps.py` with recorded provider payloads.

**Acceptance checks**

- Recorded VLR/rib fixtures normalize independently while retaining provider, upstream lineage, URL, retrieval time, and raw values.
- Conflicts are stored and surfaced; neither provider silently overwrites the other or reviewed VOD truth.
- Meta Window is exactly Patch Window intersected with Competition Phase and can split on a roster change without deleting prior evidence.
- Every map referenced by test competition data has an explicit revision/asset state; unknown revisions block geometry-dependent analysis.

**Dependencies**: WF-001.
**Concurrency**: can run with WF-004 and WF-006.

---

### WF-006 — Replace pointwise replay/OCR with interval-level broadcast signal extraction

**Goal**

Extract cheap, timestamped candidate signals for Broadcast State and scoreboard/HUD identity: overlay presence/layout, scores, timer state, team names/colors, map/agent-select slates, replay bugs, wipe transitions, pauses, desk footage, and post-map slates. Use temporal smoothing and explicit unknown intervals; a single frame must not flip state.

**Likely files/modules**

- Add `wayfinder/extraction/broadcast_signals.py`, `wayfinder/extraction/hud.py`.
- Salvage preprocessing from `cv_processing/scoreboard_detector.py`; retire `ReplayDetector.is_replay` as the truth source.
- Add `tests/test_broadcast_signals.py` and reviewed image/sequence fixtures.

**Acceptance checks**

- Sequence tests distinguish a replay interval plus both wipes from live observer feed, even when replayed HUD values look valid.
- Score transitions, timer modes, and overlay absence return confidence/evidence/conflicts; `None` is preserved rather than guessed.
- Detector output on desk/intermission frames cannot be marked live merely because OCR finds digits.
- Results satisfy the signal-level thresholds declared by WF-002.

**Dependencies**: WF-002, WF-003.
**Concurrency**: can run with WF-004 and WF-005 once its dependencies finish.

---

### WF-007 — Implement the fast broadcast index and progressive Map Game selection

**Goal**

Run a cheap full-source pass that segments Broadcast State, proposes Series/Map Game intervals, resolves candidate team/map identities against metadata, and queues deep analysis only for relevant Target Team intervals. It must continue after a confirmed map end to find later Series in a long broadcast.

**Likely files/modules**

- Add `wayfinder/indexer.py`, `wayfinder/pipeline.py`.
- Update `wayfinder/jobs.py`, `backend/main.py` progress serialization.
- Add `tests/test_indexer.py` with synthetic nine-hour timestamp streams and reviewed shorter clips.

**Acceptance checks**

- One-map, multi-map Series, multi-Series broadcast, repeated highlights, and unrelated-content fixtures produce the expected ordered candidate intervals.
- Target Team selection deep-queues only relevant Map Games while preserving all indexed intervals for audit.
- The first selected Map Game becomes available to downstream processing before the full broadcast index job finishes when confidence is sufficient.
- Indexing a synthetic nine-hour timeline is bounded by sample count, not every source frame, and restart reuses the completed index.

**Dependencies**: WF-004, WF-005, WF-006.
**Concurrency**: single convergence ticket; after completion WF-008 becomes available.

---

### WF-008 — Reconstruct canonical Game State and official Round boundaries

**Goal**

Fuse interval-level VOD signals, metadata, and Ground Truth into the canonical Series/MapGame/Round timeline. Each Round owns Setup, live start, official resolution, score/side, winner, spike state, evidence/conflicts, and confidence. Critical Ambiguities block only affected units. No timer-gap, first-frame, or EOF fallback may create completion.

**Likely files/modules**

- Add `wayfinder/game_state.py`, `wayfinder/rounds.py`.
- Replace `cv_processing/round_phase.py`; update or retire `cv_processing/analytics.segment_events_into_rounds`.
- Add `tests/test_game_state.py`, `tests/test_rounds.py` using WF-002 fixtures.

**Acceptance checks**

- Reviewed cases pass for replay/wipe, following-round Setup ownership, pause inside a Round, halftime side swap, overtime, map terminal score, late-start source, early EOF, and lost-HUD gaps.
- Replay observations never advance score/round identity or enter Round evidence.
- A complete Map Game requires corroborated final-round outcome plus terminal score/post-map evidence; otherwise it is truncated at the last corroborated interval.
- Boundary metrics and replay-leakage gates from WF-002 pass; legacy timer/gap fixtures remain diagnostic but cannot define official truth alone.

**Dependencies**: WF-001, WF-002, WF-005, WF-007.
**Concurrency**: convergence ticket; WF-009, WF-010, and WF-011 open after it completes.

---

### WF-009 — Add analyst corrections, ambiguity review, and selective invalidation

**Goal**

Expose unresolved critical boundaries/identity conflicts as review items; accept interval, identity, map revision, score, round, side, and live/replay corrections as Ground Truth; and invalidate/recompute only affected downstream stages and claims.

**Likely files/modules**

- Add `wayfinder/review.py`; extend `wayfinder/store.py`, `wayfinder/pipeline.py`.
- Add review endpoints in `backend/main.py`.
- Add `tests/test_review.py`, `tests/test_invalidation.py`.

**Acceptance checks**

- Correcting one replay interval rebuilds only its Map Game/round evidence and dependent claims, not unrelated sources or maps.
- Original detector output and correction author/time/reason remain queryable.
- A dossier cannot become ready while an affected Map Game has a Critical Ambiguity, but unrelated ready Map Games remain publishable.
- Re-applying the same correction is idempotent.

**Dependencies**: WF-004, WF-008.
**Concurrency**: can run with WF-010, WF-011, and WF-015.

---

### WF-010 — Extract identity, composition, economy, objective, and combat Observations

**Goal**

On canonical target intervals only, extract Target Team/Opponent identity, player/agent assignments, composition, side, economy/buy when observable, objective state, kills/trades, and utility-use observations. Every Observation links to a source timestamp/clip and the detector/model version; unknown values stay unknown.

**Likely files/modules**

- Add `wayfinder/extraction/observations.py`, `wayfinder/extraction/killfeed.py`, `wayfinder/extraction/clips.py`.
- Refactor candidate templates/YOLO use from `cv_processing/hybrid_detector.py` and `optimized_template_matcher.py`.
- Add `tests/test_observations.py` and reviewed HUD/killfeed sequence fixtures.

**Acceptance checks**

- Golden sequences produce typed Observations with source/round ownership and no replay leakage.
- Agent-select plus live-HUD evidence resolves players/compositions when corroborated and emits conflicts instead of guessing when sources disagree.
- Duplicate on-screen kill/utility frames collapse to one event interval with retained supporting detections.
- Clips are content-addressed and can be regenerated from source/timestamps.

**Dependencies**: WF-003, WF-005, WF-008.
**Concurrency**: can run with WF-009, WF-011, and WF-015.

---

### WF-011 — Track minimap movement, setups, utility, and Pressure Signals on every map

**Goal**

Convert live-only minimap/HUD detections into player tracks and map-relative Observations for Setup positions, routes, revealed/running players, footsteps when visually indicated, gunfire, utility, location, duration, and timing. Derive Pressure Signals from those observables, never from commentator/crowd volume. Geometry-dependent outputs require an exact registry revision.

**Likely files/modules**

- Add `wayfinder/extraction/tracking.py`, `wayfinder/extraction/pressure.py`.
- Extend `wayfinder/maps.py`; reuse validated crop/mask functions from `cv_processing/hybrid_detector.py` and map tools.
- Add `tests/test_tracking.py`, `tests/test_pressure.py` with multi-frame tracks on multiple map revisions.

**Acceptance checks**

- Tracks preserve stable Target Team/Opponent and player identity through short occlusions without crossing replay or Round boundaries.
- Setup positions are sampled before barrier drop and stored on the correct Round.
- A reviewed A-main-pressure/B-split case reports participating-player count, util categories, revealed/running/gunfire footprint, duration/timing, pivot, and final commitment with evidence links.
- Missing/unknown map geometry suppresses location and route claims while retaining raw detections.

**Dependencies**: WF-003, WF-005, WF-008.
**Concurrency**: can run with WF-009, WF-010, and WF-015.

---

### WF-012 — Ship the optimized M5 Pro decode/inference path

**Goal**

Export validated models to Core ML ML Program, decode with VideoToolbox/Core Video where available, minimize frame copies, and preserve exact WF-003 semantics/postprocessing. PyTorch MPS is a correctness fallback, not the claimed optimized path.

**Likely files/modules**

- Add `wayfinder/accel/coreml.py`, `tools/export_coreml.py`, `tests/test_coreml_parity.py`.
- Extend `wayfinder/extraction/decode.py`, model manifests, and benchmark commands.

**Acceptance checks**

- Reviewed-frame and decoded-event parity passes against CPU FP32 within declared tolerances; failures identify the model/output field.
- The backend reports whether VideoToolbox/Core ML or fallback executed and never labels fallback timings as optimized.
- On the representative M5 Pro corpus, measurements include wall time, peak memory, decode/inference/postprocess time, copies, thermals/energy where available, and progressive first-map latency.

**Dependencies**: WF-003, WF-010, WF-011.
**Concurrency**: can run with WF-013, WF-014, and WF-016 once dependencies permit.

---

### WF-013 — Produce the NVIDIA NVDEC/TensorRT-CUDA artifact and parity gate

**Goal**

Export the same accepted checkpoints to ONNX/TensorRT-compatible artifacts, keep decoded frames on-device through NVDEC/CUDA, and use TensorRT with CUDA fallback without changing output semantics. This ticket supplies the optimized execution path, not cloud deployment.

**Likely files/modules**

- Add `wayfinder/accel/nvidia.py`, `tools/export_onnx.py`, `tests/test_nvidia_parity.py`.
- Extend model manifests and benchmark commands.

**Acceptance checks**

- Artifact export and CPU-readable ONNX validation run locally; reviewed-frame/output parity is automated.
- On a supported NVIDIA host, the job proves NVDEC plus TensorRT/CUDA provider selection, records copy counts/latency/memory, and passes decoded-event parity.
- Without NVIDIA hardware the suite reports an explicit unverified hardware gate; it must not claim optimized NVIDIA performance from CPU-only execution.

**Dependencies**: WF-003, WF-010, WF-011.
**Concurrency**: can run with WF-012, WF-014, and WF-016 once dependencies permit.

---

### WF-014 — Build tendency aggregation, tactical interpretation, dossier claims, and counterplay

**Goal**

Aggregate exact-Meta-Window Observations into general and opponent-specific map/side/composition/player tendencies. Deterministically derive Setup, Opening, Mid-round, Commitment, Resolution, Reaction, Pivot, player-centered gameplans, Candidate/Confirmed Tells, strengths, weaknesses, and ranked Recommendations. Generate emergency brief, map playbook, pattern library, and Round explorer payloads with evidence, denominators, recency, contradictions, confidence, and explicit unknowns.

**Likely files/modules**

- Add `wayfinder/analysis/aggregate.py`, `tactics.py`, `counterplay.py`, `dossier.py`.
- Retire `cv_processing/analytics.py` string-conclusion generation.
- Add `tests/test_aggregation.py`, `test_tactics.py`, `test_counterplay.py`, `test_dossier.py`.

**Acceptance checks**

- Candidate Tell requires at least two Observations; Confirmed Tell requires at least three Rounds across two Map Games, with raw numerator/denominator exposed.
- Exact Meta Window, recency, opponent-specific, side, composition, roster, and opportunity denominators produce stable, tested partitions.
- The reviewed pressure-to-B-split case yields an evidence-backed Recommendation to weight mid/B, and contradictory A finishes lower confidence/rank rather than disappearing.
- No Inference or Recommendation exists without linked Observations; no deterministic rule claims hidden intent or causation.
- Every dossier section can render partial/unknown data without fabricated prose.

**Dependencies**: WF-001, WF-002, WF-005, WF-010, WF-011.
**Concurrency**: can run with WF-012, WF-013, and WF-015.

---

### WF-015 — Implement rule-constrained probabilistic Veto Forecasts

**Goal**

Simulate the complete ban/pick/side-choice sequence using applicable format/map-pool rules and both teams' recency, preference, strength, weakness, and sample sufficiency. Fall back transparently when exact rules are unavailable and store actual veto outcomes for calibration.

**Likely files/modules**

- Add `wayfinder/analysis/veto.py` and recorded format/veto fixtures under `tests/fixtures/veto/`.
- Extend `wayfinder/competitive.py`, `wayfinder/store.py`; add `tests/test_veto.py`.

**Acceptance checks**

- BO1/BO3/BO5 known-rule fixtures generate only legal ordered sequences whose probabilities normalize at each step.
- Reasons expose both teams' input features, sample sizes, data recency, rule source, and missing-data fallback.
- Historical replay evaluation records top-choice accuracy, sequence likelihood/Brier-style calibration, and separates predictions created before outcomes from backfilled tests.

**Dependencies**: WF-005.
**Concurrency**: can run early in parallel with WF-009, WF-010, and WF-011.

---

### WF-016 — Deliver the local API and three analyst workflow surfaces

**Goal**

Expose local batch submission/progress, ambiguity review/correction, and progressive dossier exploration through the FastAPI/Next.js application. The dossier UI must include emergency brief, map playbook/patterns, Round explorer, and Veto Forecast while keeping evidence/uncertainty one click away.

**Likely files/modules**

- Update `backend/main.py`, `backend/serializers.py`; remove worker/broker assumptions.
- Update `website/src/app/upload/page.js`, `analysis/[id]/page.js`, API routes, `lib/schema.js`, `lib/derive.js`.
- Add focused components for `review-queue`, `dossier-brief`, `map-playbook`, `pattern-evidence`, `round-explorer`, and `veto-forecast` only where existing primitives do not fit.
- Add backend API tests and the repository's minimal browser/UI checks.

**Acceptance checks**

- A bulk submission accepts every local/remote source, selects a Target Team/Meta Window, shows per-source/stage progress, and displays the first ready Map Game before the entire batch finishes.
- Review shows source frame/clip, competing evidence, effect of the correction, keyboard/focus behavior, and critical versus non-critical status.
- Each claim expands to timestamps/clips, Observations, denominator/sample size, confidence, contradictions, and unknowns; Recommendations are visually distinct from facts.
- The Round explorer excludes replay/transition wall time and exposes Setup through Resolution plus Reaction/Pivot evidence.
- `npm run build` and API contract tests pass.

**Dependencies**: WF-009, WF-014, WF-015.
**Concurrency**: backend endpoints and frontend shells can be separate implementer branches, but final contract integration is one ticket; can overlap WF-012/WF-013.

---

### WF-017 — Enforce performance, packaging, and end-to-end release gates

**Goal**

Package a reliable single-command local application, remove mandatory Postgres/Redis/Celery services, benchmark representative sources, and prove the complete evidence path. First relevant Map Game target is 30 minutes and full relevant dossier target is 90 minutes on the M5 Pro; cached reruns target at least 5x faster. Report misses rather than changing budgets without evidence.

**Likely files/modules**

- Update `README.md`, dependency files, `docker-compose.yml` or replace it with a local launcher where Docker hurts M5 acceleration.
- Add `tools/benchmark.py`, `tools/verify.py`, `tests/test_end_to_end.py` and benchmark manifests.
- Remove retired runtime code/assets only after reference checks.

**Acceptance checks**

- One documented command starts the local app, initializes storage, and processes a local Map Game without external DB/broker services.
- A representative single-map and long-broadcast run prove ingestion, indexing, correct round stop, replay exclusion, progressive report, correction/resume, dossier, and veto output.
- M5 measurements report the provisional 30/90-minute ceilings, peak memory/disk, stage latency, and cached-rerun speed; failures block readiness or are explicitly waived with evidence.
- NVIDIA hardware parity/performance is either proven by WF-013 or remains an explicit external gate; no unverified claim is made.
- Python tests, API tests, Next build, fixture evaluation gates, and an end-to-end smoke all pass from a clean checkout.

**Dependencies**: WF-002, WF-007, WF-012, WF-013, WF-014, WF-015, WF-016.
**Concurrency**: final convergence/release ticket; documentation/launcher prep may start earlier but final acceptance cannot.

## Improve AIO second-wave tickets

The first implementation wave completed through WF-017. A standard read-only
Improve AIO audit at commit `30936fb` selected the following five non-blocked,
highest-leverage follow-ups. Their self-contained executor plans live under
`plans/`; other credible findings and product directions remain indexed in
`plans/README.md` instead of being mixed into this defect frontier.

### WF-018 — Bind the local analyst boundary and contain legacy file routes

**Goal**

Bind Next dev/start and FastAPI to loopback and route every request-derived
legacy filesystem read through one fixed-root containment helper.

**Acceptance checks**

- Both local listeners bind only to `127.0.0.1`.
- Visualization, conclusion, and mask reads reject traversal, absolute children,
  same-prefix siblings, symlink escapes, and unsupported files.
- Valid legacy contracts, full frontend lint/build, and release verification pass.

**Dependencies**: none.
**Plan**: `plans/001-bind-local-boundary.md`.
**Issue**: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/20.

---

### WF-019 — Claim and recover durable stages atomically

**Goal**

Use SQLite compare-and-set stage ownership so one idempotency key executes once,
then resume abandoned batches on application startup without Redis/Celery.

**Acceptance checks**

- A losing concurrent caller cannot execute or overwrite the owner's terminal state.
- Startup resumes pending/abandoned batches once and reuses completed sub-stages.
- Failed inputs are not retried automatically; concurrency/restart tests pass.

**Dependencies**: none.
**Plan**: `plans/002-claim-and-recover-stages.md`.
**Issue**: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/21.

---

### WF-020 — Validate reviewed companions before persistence

**Goal**

Prepare and cross-check every reviewed companion fact, media bound, canonical
Game State, Observation, and veto input before committing reviewed truth.

**Acceptance checks**

- Invalid reviewed input leaves no reviewed manifest/Map Game/Round/StateInterval
  or derived stage, while valid acquired source artifacts remain immutable.
- Reviewed analysis uses a small prepare/commit seam.
- Automatic unreviewed indexing remains progressive and fail-closed for Rounds.

**Dependencies**: WF-019.
**Plan**: `plans/003-validate-reviewed-companions.md`.
**Issue**: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/22.

---

### WF-021 — Make Observation and correction identities scope-safe

**Goal**

Namespace companion-local Observation IDs and constrain correction revision
chains so independent facts, partial revisions, reruns, and duplicate source
inputs remain deterministic and evidence-safe.

**Acceptance checks**

- Canonical Observation IDs are stable and source/Map Game scoped.
- Exact repeated canonical Observations collapse; conflicts fail closed.
- Supersession is same-kind/scope/active-leaf only and partial revisions preserve
  predecessor fields; review/recompute output remains correct.

**Dependencies**: WF-020.
**Plan**: `plans/004-scope-provenance-identities.md`.
**Issue**: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/23.

---

### WF-022 — Bound automatic broadcast indexing and reject false slates

**Goal**

Stream decoded frames, gate OCR behind conservative cheap evidence, and forbid
structural layout guesses or transient HUD loss from ending a Map Game.

**Acceptance checks**

- Generated negative broadcast states cannot create PRE_MAP/MAP_END or Rounds.
- MAP_END requires explicit repeated terminal evidence.
- OCR calls and retained raw frames have executable bounds while public decode,
  progressive publication, and truthful external benchmarks remain intact.

**Dependencies**: none.
**Plan**: `plans/005-bound-automatic-indexing.md`.
**Issue**: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/24.

## Explicitly later, not hidden in the MVP tickets

- Cloud deployment, object storage, distributed queues, multitenancy, accounts, permissions, synchronization, and collaboration.
- Continuous real-time guidance during an ongoing match.
- Authenticated stream capture or screen recording.
- INT8 or speculative model compression before FP16 parity/quality and profiling prove it is needed.
- Automatic detector retraining and an annotation-management platform; the MVP uses versioned reviewed fixtures and explicit model import/export tools.
- LLM-generated tactical claims. A later prose layer may summarize already-supported structured claims only.
- Audio-based team-comms, emotion, or intent inference. Commentary/crowd volume is never a Pressure Signal.
- Non-official/custom maps.

## Recommended implementation frontier sequence

1. Launch WF-001, WF-002, and WF-003 concurrently.
2. When WF-001 lands, launch WF-004 and WF-005.
3. When WF-002 and WF-003 land, launch WF-006.
4. Merge WF-004/005/006, then run WF-007 followed by WF-008.
5. Launch WF-009, WF-010, WF-011, and WF-015 concurrently.
6. Launch WF-012 and WF-013 after both observation extractors land; launch WF-014 as soon as WF-010/011 land.
7. Launch WF-016 after review, dossier, and veto contracts land.
8. Run WF-017 as the only final convergence ticket.
9. Launch WF-018, WF-019, and WF-022 concurrently after the first wave is audited.
10. Run WF-020 after WF-019 owns durable stage claims.
11. Run WF-021 after WF-020 establishes the reviewed prepare/commit boundary.
12. Re-run independent standards/spec review, browser QA, and release verification.

The initial ordering kept round truth on the critical path. The second wave now
hardens the local trust boundary, durable execution, reviewed provenance, and the
automatic broadcast index before any deferred product-direction work.
