# Vision data contracts

`layouts.json` is the reviewed normalized-ROI registry. Its first profile is
bound to the SHA-256 of the in-repo five-minute VCT EMEA 2025 Map Game and the
1920x1080 package geometry inspected at 60 seconds. Geometry alone never selects
that profile; an exact reviewed source hash or package ID is required.

`annotation.schema.json` documents each JSONL row accepted by
`wayfinder.extraction.load_annotations`. The Python validator is authoritative
for cross-row rules: a broadcast, Series, or package may belong to only one
train/validation/test split. `unreviewed` candidates are not Ground Truth.

Raw VODs, generated crop bytes, and model checkpoints stay ignored. Commit only
reviewed annotations, compact approved crops, hashes, schemas, and model cards.

`five-minute-seed-plan.json` is a visually inspected candidate plan for the
registered five-minute source. `tools/vision.py seed` selectively decodes only
those timestamps and writes unreviewed JSONL plus crop-hash evidence; it does not
turn the plan or its outputs into Ground Truth. Missing timeout and compression
hard negatives remain explicit gates until another reviewed broadcast supplies
them.

`tools/vision.py evaluate` scores only reviewed annotation rows. Its report keeps
HUD coverage separate from fact correctness and records capability, critical
error, timing, review-burden, and CPU/Core ML parity gates. `train` and `promote`
refuse unless the deterministic baseline, corpus lineage, hashes, rollback
metadata, and measured parity evidence justify the action.

Fact labels use `<capability>:<lane-specific-value>` for `identity`,
`ability_state`, `ability_use`, `kill`, and `objective_terminal`. The evaluator
matches timing/ROI first, then compares the full label and bound identity.
Reviewed Ability Use, kill, and objective-terminal facts also carry `round_id`;
missing or mismatched ownership fails the critical-integrity gate. A baseline is
reported as measured only when `evaluate --baseline` receives explicit
template/OCR/transition evidence; runtime availability alone is not a result.
