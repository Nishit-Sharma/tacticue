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

Raw VODs, generated crop bytes, and model checkpoints stay ignored. Commit only
reviewed labels, compact approved crops, and hashes.

`vod-corpus.json` binds two complete maps and one full broadcast in the external
VOD corpus to exact hashes and media metadata. It proves source acquisition and
coverage, not reviewed event truth. Validate local bytes with
`python3 tools/corpus.py --media-root /absolute/wayfinder-vod-corpus`.

`minimap-positions.json` pins the pictures the minimap reader needs (map plans,
agent portraits, ability icons) by SHA-256, from Riot's own Public Content
Catalog, and the hash of the network trained from them. The catalog's zip can be
read in parts with HTTP ranges, so `python3 tools/positions.py fetch
/absolute/cache` downloads only those pictures. Neither the pictures nor the
network are in this repository.

`five-minute-reviewed-companion.json` binds the human-reviewed Setup, live-start,
outcome, replay, and interstitial decisions to that exact source. When earlier
Setup footage is unavailable or replay-obscured, the first visible live-observer
millisecond is the reviewed Setup boundary. The companion intentionally ends
after the source's third and final visible Round; it does not invent the rest of
a Map Game.

The five-minute companion contains 21 user-certified killfeed events from its three
reviewed Rounds. `fnatic-koi-kill-timing-review-candidate.json` records the accepted
33 ms native-frame timing audit for those 21 kills.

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
human-reviewed labels must pass the runtime-manifest gates first.

`five-minute-ability-objective-review-candidate.json` keeps only the two
user-reviewed Round 3 utility uses and corrected plant timestamp; the incorrect
automatic charge-dot list was withdrawn, with two explicit rejections retained
as review history.
`nrg-giantx-haven-review-candidate.json` records the reviewed replay/plant
timings plus eight human-reviewed killfeed events across two Rounds. Its four
GIANTX spike-detonation deaths are excluded from ordinary kill statistics and
carry the reviewed economy/ultimate-denial interpretation. The artifact remains
partial because it does not cover the complete Map Game or promote the layout.
