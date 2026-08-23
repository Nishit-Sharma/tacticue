# Pro-Team Valorant Scouting Analyzer

Label: wayfinder:map

## Destination

An implementation-ready product and technical specification for rebuilding VOD-Net into a local-first professional scouting system that converts individual Map Game VODs or full event broadcasts into trustworthy, evidence-linked Target Team dossiers and veto forecasts.

## Notes

- Route resolved: the accepted decisions below define the first-release implementation contract.
- Canonical language lives in [`CONTEXT.md`](../../CONTEXT.md).
- First release: single analyst, local M5 Pro, VCT Tier 1 data, every official Riot map, post-VOD analysis.
- The processing design must also have an optimized NVIDIA/CUDA path for later cloud execution.
- Inputs: local files, YouTube/Twitch URLs, and bulk URL lists; one Map Game or multi-Series broadcasts.
- Evidence contract: distinguish Observations, Inferences, and Recommendations; include timestamps/clips, sample size, confidence, contradictory evidence, and explicit unknowns.
- Human corrections become reviewed Ground Truth and regression evidence.
- Initial M5 Pro ceiling: first relevant Map Game within 30 minutes and the complete relevant dossier within 90 minutes.
- Always consult `wayfinder`, `grilling`, `domain-modeling`, and Ponytail. Use `research` for primary-source facts; `prototype`, `frontend-aio`, `better-interface`, `better-accessibility`, and `better-writing` for analyst workflows; `diagnosing-bugs`, `codebase-design`, `benchmark`, `tdd`, `code-review`, `thermos`, and `qa` for later technical validation.
- Use research subagents for independent primary-source investigations and parallel fact-finding where a ticket permits it. Prefer local profiling, sampled video inspection, golden corpora, and browser QA over assumptions.

## Decisions so far

- [Select authoritative competitive-data sources](issues/01-select-competitive-data-sources.md): Use Riot-derived VLR and rib.gg feeds with provider-level provenance, Riot publications for rules when available, and VOD plus reviewed analyst corrections deciding conflicts.
- [Establish portable Apple and NVIDIA acceleration options](issues/02-establish-portable-acceleration-options.md): Share PyTorch model semantics and parity gates, but optimize native VideoToolbox/Core ML and NVDEC/TensorRT-CUDA execution paths separately.
- [Define source, Map Game, and Round truth](issues/03-define-source-and-round-truth.md): Separate Broadcast State from canonical Game State, require corroborated official boundaries, exclude replay/transition time, stop at confirmed map end, and review critical ambiguity only where it can corrupt evidence.
- [Define the scouting dossier contract](issues/04-define-scouting-dossier-contract.md): Ship emergency brief, map playbook, pattern library, and Round explorer views with evidence, contradictions, confidence, and unknowns attached to every claim.
- [Define the observation and evidence schema](issues/05-define-evidence-schema.md): Persist separate timeline-truth and evidence-derivation chains with versioned provenance, corrections, and distinct detector versus scouting confidence.
- [Define Meta Window aggregation and tendency confidence](issues/06-define-meta-aggregation.md): Aggregate inside exact meta intersections with visible denominators, split contexts, opportunity adjustment, and explicit tell thresholds.
- [Define long-broadcast ingestion and correction](issues/07-define-long-broadcast-ingestion.md): Index full sources cheaply, deep-analyze only relevant Map Games, publish progressively, and resume or invalidate at stage boundaries.
- [Prototype the dossier and review workflow](issues/08-prototype-dossier-review-workflow.md): Connect Ingest, Review, and Dossier screens around progressive availability and evidence-first correction.
- [Choose the extraction architecture and salvage boundary](issues/09-choose-extraction-architecture.md): Use persisted staged extraction and temporal fusion; retain only detector assets proven by the golden corpus and replace timer-jump/replay heuristics.
- [Define tactical interpretation and causal limits](issues/10-define-tactical-interpretation.md): Derive tactical structure deterministically and statistically from Observations; use language models only to summarize structured evidence.
- [Define veto forecasting and evaluation](issues/11-define-veto-forecast.md): Use a rule-constrained probabilistic sequential simulator and evaluate both accuracy and calibration.
- [Define counterplay generation and validation](issues/12-define-counterplay-contract.md): Rank structured, traceable recommendations from repeated patterns, outcomes, contradictions, feasibility, and analyst review.
- [Define the Ground Truth corpus and quality gates](issues/13-define-validation-protocol.md): Gate release on layered reviewed fixtures spanning every map and broadcast edge case, with critical truth errors blocking release.
- [Set performance budgets and benchmark protocol](issues/14-set-performance-budgets.md): Target a 20-30 minute long-source index, first relevant Map Game within 30 minutes, full dossier within 90 minutes, and at least 5x cached reruns on M5 Pro.
- [Define local persistence, resumability, and packaging](issues/15-define-local-persistence.md): Use SQLite WAL plus content-addressed artifacts and idempotent local stages without distributed infrastructure.
- [Define all-map versioning and onboarding](issues/16-define-map-versioning.md): Resolve every Map Game through a versioned Official Map registry and block position claims on unknown revisions.

## Deferred implementation detail

- Modality-specific models and training-data volume are selected by measured golden-corpus performance, not fixed by this product specification.
- UI refinements beyond the Ingest, Review, and Dossier workflow depend on analyst use.
- Cloud deployment and shared-team operation remain later phases.

## Out of scope

- Real-time guidance during an ongoing match.
- Cloud deployment, multitenancy, accounts, permissions, synchronization, and collaboration.
- Capturing authenticated streams or recording the screen.
- Team communications, emotions, or unobserved intent.
- Non-official/custom maps.
