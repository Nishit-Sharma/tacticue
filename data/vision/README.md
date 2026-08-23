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
