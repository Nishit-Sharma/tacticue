# Vision data contracts

`layouts.json` is the reviewed normalized-ROI registry. Its first profile is
bound to the SHA-256 of the five-minute VCT EMEA 2025 clip, the SHA-256 of the
complete map it was cut from, and the 1920x1080 package geometry inspected at 60
seconds. Geometry alone never selects
that profile; an exact reviewed source hash or package ID is required.

`scoreboard-types.json` holds the scoreboard types of the official VCT broadcasts: two
that differ in how high the score is printed, and two of the Chinese league, whose Round
label is Chinese. `label_language` says so, and only that label is read in Chinese. A
recording whose hash is not listed in `layouts.json` is compared with all of them, and one
is used only when many pictures follow the rules of the game: the Round number fits the
score, the clock runs down, the side colors differ, the teams stay the same, and the score
and the Round label sit in their cells at the right size, give or take a few lines. The
rule is in `wayfinder/extraction/layout_recognition.py`. Each type has regions for the
scoreboard and the killfeed only, because the other panels differ between seasons. To add
a type, add its regions here and check it on recordings of every known type: none may be
accepted as another.

`annotation.schema.json` documents each JSONL row accepted by
`wayfinder.extraction.load_annotations`. The Python validator is authoritative
for cross-row rules: a broadcast, Series, or package may belong to only one
train/validation/test split. `unreviewed` candidates are not Ground Truth.

Raw VODs, generated crop bytes, and model checkpoints stay ignored. Commit only
reviewed annotations, compact approved crops, hashes, schemas, and model cards.

`vod-corpus.json` binds two complete maps and one full broadcast in the external
VOD corpus to exact hashes and media metadata. It proves source acquisition and
coverage, not reviewed event truth. Validate local bytes with
`python3 tools/corpus.py --media-root /absolute/wayfinder-vod-corpus`.

`assets.json` pins the eight agents in the checked-in MKOI/FNATIC VOD and their
32 icon-bearing abilities to exact candidate bytes. Riot's 1.23 GB Public
Content Catalog remains the preferred source but has no selective-file endpoint,
so these small candidates use the recorded Valorant-API community mirror. Fetch
them into an external cache with `python3 tools/vision.py assets
/absolute/cache --manifest data/vision/assets.json`. They remain `uncalibrated` and never
become reviewed broadcast truth by being downloaded.

`minimap-positions.json` pins the pictures the minimap reader needs (map plans,
agent portraits, ability icons) by SHA-256, from Riot's own Public Content
Catalog, and the hash of the network trained from them. The catalog's zip can be
read in parts with HTTP ranges, so `python3 tools/positions.py fetch
/absolute/cache` downloads only those pictures. Neither the pictures nor the
network are in this repository.

`five-minute-seed-plan.json` is a visually inspected candidate plan for the
registered five-minute source. `tools/vision.py seed` selectively decodes only
those timestamps and writes unreviewed JSONL plus crop-hash evidence; with
`--crop-cache` it also writes the matching content-addressed PNG bytes to an
external directory. It does not turn the plan or its outputs into Ground Truth.
Live samples may carry candidate `round_id` values without becoming reviewed.
Missing timeout and compression hard negatives remain explicit gates until
another reviewed broadcast supplies them.

`five-minute-reviewed-companion.json` binds the human-reviewed Setup, live-start,
outcome, replay, and interstitial decisions to that exact source. When earlier
Setup footage is unavailable or replay-obscured, the first visible live-observer
millisecond is the reviewed Setup boundary. The companion intentionally ends
after the source's third and final visible Round; it does not invent the rest of
a Map Game.

`tools/vision.py evaluate` scores only reviewed annotation rows. Its report keeps
HUD coverage separate from fact correctness and records capability, critical
error, timing, review-burden, and CPU/Core ML parity gates. Supplying
`--checkpoint` binds the report to the exact checkpoint, reviewed corpus, and
prediction artifact; promotion rejects an unbound or mismatched report. `train`
and `promote` refuse unless the deterministic baseline, corpus lineage, hashes,
rollback metadata, and measured parity evidence justify the action. `train` consumes only
reviewed train/validation annotations and hash-matching external crop bytes;
held-out test rows remain evaluation-only. Ability rows that
share one source crop and rail slot are grouped into one whole-slot class with
the agent, life state, and complete reviewed ability list. Training then writes
an unreviewed TorchScript candidate, runtime-consumable class/input contract, and
CPU artifact metadata outside the repository.

Fact labels use `<capability>:<lane-specific-value>` for `identity`,
`ability_state`, `ability_use`, `kill`, and `objective_terminal`. The evaluator
matches timing/ROI first, then compares the full label and bound identity.
Every visible reviewed core capability carries `round_id`. Ability Use, kill,
and objective-terminal events are additionally cross-Round duplicate-scoped;
missing or mismatched ownership fails the critical-integrity gate. A baseline is
reported as measured only when `evaluate --baseline` receives explicit
template/OCR/transition evidence; runtime availability alone is not a result.

`tools/vision.py real-vod` runs the existing ingest-to-dossier workflow in an
isolated temporary store and emits the `real-vod-report.schema.json` contract.
It applies a correction only when an explicit SHA-256 validates a human-reviewed,
source- and companion-bound decision selecting one actual persisted vision item.
The checked-in five-minute companion contains 21 user-certified killfeed events
from its three reviewed Rounds,
and its source-bound decision accepts one actual detection to exercise selective
recomputation. The report measures this incomplete source scope without treating
it as independent held-out truth. Missing review decisions, reviewed quality, or
held-out evidence remain explicit `gated` results. Each
specialized lane model requires two reviewed test layouts and resolutions plus
every agent and ability declared by that lane's model card. `full_core_vision`
remains an aggregate release flag and cannot be promoted by one model card.
`fnatic-koi-kill-timing-review-candidate.json` records the accepted 33 ms
native-frame timing audit for those 21 kills. `minimap-runtime-review.json`
records the supplied YOLO checkpoint, raw 54-class ML Program, CPU/Core ML
parity, and M5 timings; missing reviewed minimap labels and training lineage keep
that candidate out of production.

Production objective templates are reviewed Broadcast VOD crops, not downloaded
game/wiki icons. Each runtime entry binds a separate reviewed record containing
the source VOD, crop, layout registry, Patch Window, reviewer/time, and calibrated
state/threshold hashes. Every referenced file must exist in the local cache and
match its digest, and runtime must match the reviewed Patch Window; there is no
production network fallback.

`read_ability_charge_dots` and `read_objective_indicator_candidate` are cheap
source-HUD candidate readers. The objective reader requires the planted-spike
icon and deliberately ignores the red low-clock timer. The charge reader also
requires a separately reviewed live-player state; neither reader is a
production adapter. Patch-bound rules, exact ten-slot source identity, and
human-reviewed labels must pass the existing evaluation and runtime-manifest
gates first.

`five-minute-ability-objective-review-candidate.json` keeps only the two
user-reviewed Round 3 utility uses and corrected plant timestamp; the incorrect
automatic charge-dot list was withdrawn, with two explicit rejections retained
as review history.
`nrg-giantx-haven-review-candidate.json` records the reviewed replay/plant
timings plus eight human-reviewed killfeed events across two Rounds. Its four
GIANTX spike-detonation deaths are excluded from ordinary kill statistics and
carry the reviewed economy/ultimate-denial interpretation. The artifact remains
partial because it does not cover the complete Map Game or promote the layout.
