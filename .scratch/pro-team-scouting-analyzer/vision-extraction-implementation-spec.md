# Wayfinder visual extraction implementation specification

Date: 2026-08-23
Status: accepted for implementation
Parent map: GitHub issue #25

## Outcome

Replace the untrusted minimap-agent-only checkpoint path with a reviewed,
versioned visual extraction stack that turns professional Valorant broadcast UI
into immutable detections and then into evidence-linked Observations. The stack
must run locally on an M5 Pro, preserve a CPU FP32 correctness oracle, and return
unknown when the broadcast does not support a claim.

## Product boundary

- Post-VOD analysis only; no live-match assistance.
- All Official Maps and all supported agents within the selected Meta Window.
- Modern ten-player side rails are the primary Ability State signal.
- Killfeed is the primary combat signal. Minimap and selected-player HUD are
  corroboration only.
- Economy, damage, commentary-derived facts, and inferred intent are excluded.
- Raw VODs and large checkpoints stay outside Git. Contracts, manifests, hashes,
  annotations, compact approved crops, and generated fixtures may be committed.
- Missing icon/template candidates may be acquired selectively from Riot's
  patch-pinned Public Content Catalog; attributed wiki assets are a fallback.
  Every downloaded asset records its source URL, retrieval date, SHA-256,
  license/provenance, patch/catalog version, and broadcast-crop calibration
  status. Game or wiki icons are never reviewed broadcast-state truth by
  themselves.

## Public seams

The implementation is test-driven at these stable boundaries:

1. A versioned JSONL annotation or model manifest either validates completely or
   fails closed without loading an untrusted checkpoint.
2. A source frame plus a known broadcast layout produces normalized named ROIs;
   unknown, hidden, replay, timeout, desk, transition, and unreadable states
   produce explicit unknown coverage.
3. A detector lane converts timestamped ROI evidence into immutable
   `DetectedFact` records with source, layout, model/rule, identity, confidence,
   evidence, and conflicts.
4. A legal player-agent ability-state sequence produces bounded Ability Use
   intervals between the last old state and first new state. It never invents an
   exact cast time, target, or location.
5. A killfeed sequence produces first-seen/visible combat facts; trades are
   versioned derived facts from two qualifying kills rather than model labels.
6. Workflow persistence, review corrections, and recomputation consume the same
   detection/Observation contract and cannot overwrite newer Ground Truth.
7. The local Review surface can accept, edit, or reject a candidate while showing
   its clip/crops and before/after evidence with complete keyboard access.
8. Evaluation and benchmark commands emit machine-readable quality, coverage,
   parity, latency, throughput, and memory reports.

## Versioned fact contract

### Coverage

Each sampled interval records one of:

- `visible`: the required HUD lane is present and readable;
- `hidden`: the package deliberately hides it;
- `replay`: replay/highlight content, never live evidence;
- `non_live`: timeout, desk, full scoreboard, transition, pre-map, or post-map;
- `unknown_layout`: no reviewed layout profile matches;
- `unreadable`: expected ROI exists but compression/occlusion prevents reading.

Unknown coverage is not negative evidence and cannot become an absence claim.

### Identity

Player identity is bound by recorded roster, team side, rail slot, and agent. OCR
is constrained to the recorded roster. A mismatch or ambiguous bind yields an
unknown player and blocks dependent critical events.

### Ability State and Ability Use

- Ability State records player, agent, named ability, discrete availability or
  remaining charges, optional ultimate points/readiness, interval, coverage,
  detector provenance, and supporting crops.
- Continuous resources may be recorded only when directly readable; otherwise
  they are unsupported, not estimated.
- Ability Use is derived from a legal state transition. The event interval starts
  at the last accepted old state and ends at the first accepted new state.
- Agent/patch-specific rules constrain consumption, recharge, reset, death, and
  revive transitions. Ambiguous individual abilities remain unknown and block
  claims that depend on them.

### Combat

- A kill records killer, victim, both team roles, weapon, headshot, wallbang or
  environmental evidence when visible, explicit assists when visible, first-seen
  time, last-visible time, layout, detector provenance, and crops.
- Assists are separate evidence and are never inferred from nearby players.
- A trade is a versioned deterministic derived Observation from two kills within
  the configured round-scoped interval.
- Cross-round ownership or uncertain player identity is release-blocking.

### Objective

Carrier, pickup, drop, plant, defuse, detonation, and terminal state may be
recorded. Site/location is populated only when corroborated. Uncertain terminal
state or live/replay ownership is release-blocking.

### Provenance and correction

The data flow is:

`pixels -> immutable detections -> versioned temporal rules -> Observations`

Stage keys include source SHA-256, contract version, layout version, model or
template hash, and temporal-rule version. Corrections append reviewed Ground
Truth and trigger Map Game-scoped selective recomputation. A stale run cannot
overwrite a newer correction or dossier.

## Extraction architecture

1. Classify broadcast package and live/non-live state before reading event ROIs.
2. Normalize frames into a reviewed layout profile with named side-rail,
   killfeed, objective, scoreboard, and replay-marker ROIs.
3. Use OpenCV template/color/structure checks and roster-constrained Tesseract as
   the first baseline.
4. Add a small pretrained crop classifier only for reviewed fixed-ROI families
   that miss their quality gate.
5. Add a small detector only when a required element cannot be localized by the
   reviewed fixed layout.
6. Fuse each specialized lane with deterministic temporal rules. Do not build a
   monolithic full-frame model.

The existing `.pt` files remain quarantined unless they gain safe manifests,
reviewed provenance, hashes, compatible outputs, and measured gate-passing
results.

## Annotation and training

- Seed the first JSONL manifest from the in-repo five-minute Map Game, including
  live samples and hard negatives for replay, hidden HUD, scoreboard, timeout,
  desk, transition, and compression artifacts.
- Store change points and intervals rather than dense boxes except when a learned
  localizer requires boxes.
- Split by entire broadcast/Series/package so adjacent frames never cross splits.
- The agent proposes deterministic labels; only ambiguous or disputed candidates
  require analyst review.
- Training is local by default. Renting a GPU requires explicit approval.
- No automatic retraining. Promotion requires a reviewed corpus, held-out
  improvement with no critical regression, a model card, immutable hashes, and a
  rollback pointer.

## Runtime targets

- CPU FP32 is the semantic oracle.
- Core ML FP16 is the first M5 acceleration target.
- ONNX Runtime and TensorRT must later prove semantic/tolerance parity against the
  same corpus; unavailable NVIDIA hardware is reported, not simulated.
- INT8 is excluded until representative measurements justify it.

## Release gates

Quality is measured separately from HUD coverage.

| Capability | Promotion gate |
| --- | --- |
| Player-agent binding | at least 99.5% accuracy |
| Ability State on visible intervals | at least 99% accuracy |
| Ability Use | at least 99% precision and 97% recall |
| Kill | at least 99.5% precision and 99% recall |
| Objective terminal event | 100% observed precision and at least 99% recall |
| Timing | within one configured sampling interval |
| Critical integrity | zero replay leakage, cross-round duplicates, or wrong-player critical events |
| Review burden before unattended use | fewer than 5% of otherwise-visible candidates |

The full core-vision release flag requires identity, kills, Ability State,
Ability Use, and objective support. Assists, continuous resources, target, and
location may remain explicitly unsupported. Capability flags prevent a partial
stack from being described as full coverage.

Before promotion, the held-out corpus must cover independent Series, at least two
official broadcast layouts/resolutions, and every supported agent/ability. The
in-repo five-minute VOD proves the full path but cannot prove release quality by
itself.

## Implementation graph

1. **VEX-001 - Contract, layout registry, and seed annotation manifest**
   - Extend the domain contract without conflating detections, Observations, and
     derived facts.
   - Add reviewed layout profiles, coverage states, ROI normalization, JSONL
     validation, leakage-safe split validation, and deterministic unreviewed
     seed-manifest writing.
2. **VEX-002 - Ability State and Ability Use lane** (depends on VEX-001)
   - Add rail/slot identity binding, legal agent/patch state rules, state
     stabilization, bounded use intervals, and fail-closed facts.
3. **VEX-003 - Combat and objective lanes** (depends on VEX-001)
   - Add killfeed first-seen/visible facts, explicit assist/headshot/weapon
     evidence, objective transitions, and round-scoped derived trades.
4. **VEX-004 - Training, evaluation, export, and promotion tooling**
   (depends on VEX-001)
   - Add decoder-driven five-minute seed candidate generation with hard-negative
     coverage, deterministic baseline reports, optional small-model training
     seams, CPU/Core ML parity, model cards, promotion checks, and rollback
     metadata.
5. **VEX-005 - Workflow, corrections, API, and local Review surface**
   (depends on VEX-002, VEX-003, and VEX-004)
   - Produce production `DetectedFact` records from pixels, persist artifacts,
     selectively recompute corrected Map Games, and provide clip/crop review.
6. **VEX-006 - Real-VOD, quality, and M5 release gates** (depends on VEX-005)
   - Exercise the full five-minute path, run broader held-out gates when media is
     available, selectively acquire and calibrate missing permitted template
     assets, record warm/cold M5 behavior, and surface explicit unavailable gates
     without fabricating success.

## Done

- The six tickets above are implemented and reviewed.
- The five-minute VOD completes ingest, extraction, review, correction,
  recomputation, and dossier generation without unsupported claims.
- CPU verification and repository-owned quality lanes pass.
- A reviewed promoted Core ML artifact and representative held-out measurements
  are required before the full core-vision capability flag can be enabled.
- Missing external corpus or hardware evidence stays an explicit release gate;
  code completion alone does not convert it into a passing measurement.
