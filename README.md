# TactiCue

TactiCue is a local-first Valorant VOD analyzer for fast professional opponent preparation. It ingests Broadcast VODs containing one or more Map Games, keeps broadcast state separate from game state, stops replay and transition footage from becoming Round evidence, and exposes reviewed scouting dossiers with explicit confidence and unknowns.

## Architecture

- `wayfinder/` contains local ingestion, durable SQLite jobs, source/round truth, review corrections, tactical analysis, dossiers, and veto forecasts.
- `backend/` exposes the local FastAPI workflow. It uses SQLite WAL and content-addressed artifacts; Redis, Celery, Postgres, cloud services, and authentication are not required.
- `website/` is the Next.js analyst interface for Ingest, Review, and Dossier.

## Prerequisites

- Python 3.11 or 3.12 (3.12 verified)
- Node.js 20+
- `ffmpeg` with `libx264` and AAC encoders, `ffprobe`, `yt-dlp`, and the `tesseract` executable needed by the source and OCR paths

## Install once

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cd website
npm ci
cd ..
```

Use a Python 3.11 or 3.12 interpreter to create the environment; `python3.12` above is
an example. Install from the pinned backend requirements for the default local
runtime. The root `requirements.txt` points to the same file. The standard OpenCV distribution provides `cv2`. Do not install a headless
OpenCV wheel alongside it in the same environment.

## Run locally

```bash
source .venv/bin/activate && python tools/dev.py
```

That one command starts FastAPI and Next.js. SQLite and the artifact directory are
created on demand; Postgres, Redis, Celery, Docker, accounts, and cloud services are
not part of the local runtime.

Open [http://localhost:3000/upload](http://localhost:3000/upload). Add one local path or supported YouTube/Twitch URL per line, enter the Target Team by any recorded name (`FNC`, `Fnatic`, `Movistar KOI`), then submit. With a GRID key the app finds the match and its Meta Window from the recording. Without a match, such as for a scrim, the rounds are saved under the two team names on the scoreboard. You can also choose one exact Meta Window recorded from the checked-in VLR and rib.gg provider snapshots. The page reports every source/stage independently and exposes associated Map Games without waiting for the rest of a long broadcast. Free text is not accepted as proof of an exact Patch Window x Competition Phase.

Submitting opens `/upload?batch=<batch-id>`. The home page lists the saved batches,
newest first, with a link to each one, and to the dossier from each batch that is in it. Reopening reads its existing state without
resubmitting sources. Progress requests run one at a time, recover after a local
connection interruption, and stop when the batch finishes. An unavailable batch
has inline retry and start-over controls. The progress API retains source stages,
errors and Map Game readiness while omitting full source analysis results.

Local data defaults to:

- `data/wayfinder.sqlite3`
- `data/artifacts/`
- `data/official/`, the official matches and answers saved from GRID, next to the database

Override those paths with `WAYFINDER_DB_PATH` and `WAYFINDER_ARTIFACTS_PATH`.

### Automatic indexing and reviewed overrides

Every source is automatically decoded from its acquired local artifact, including
downloaded YouTube/Twitch sources. The selective VideoToolbox/OpenCV path samples the
broadcast, emits conservative scoreboard/replay/slate candidates, temporally smooths
them, and progressively indexes target Map Games. Insufficient or conflicting frame
signals stay unknown and cannot create official Rounds.

Named agents, utility, and official Round boundaries still require reviewed facts. A
local source may provide a compact human-reviewed override/test adapter at
`<source-path>.wayfinder.json`. The companion must use contract `1.0`, say
`"review_status": "reviewed"`, and contain the exact SHA-256 of the source. It can
carry sampled broadcast/HUD signals, official Round signals, reviewed Observations,
and reviewed veto inputs. TactiCue validates the whole companion before persisting
it, then runs the same Indexer, canonical Game State, tactics, dossier, and veto paths.
The override does not replace automatic source indexing. A missing override never
fabricates facts: automatic Map Game indexing can complete while unsupported details
remain explicit unknowns. [The deterministic end-to-end test](tests/test_end_to_end.py)
is the compact contract example.

Add the companion before the first analysis. A recording the app has already analyzed
without one cannot take it afterwards: the run stops, and the earlier result stays. To
use the companion then, start the app with other, empty data paths, as described above.

Confirmed claims and recommendations only display when every evidence identifier
resolves to a persisted, content-addressed frame or clip regenerated from the hashed
source. Arbitrary companion strings and original source files are never served as
claim evidence.

New evidence clips are re-encoded as H.264 MP4 within the requested source
interval for browser playback. Older stored Matroska clips remain accessible,
but their stream-copy cuts may include footage outside the requested interval
and may not play in the browser. Reprocess the source into a fresh local data
store to generate new clips; existing artifacts are not automatically replaced.

## Analyst workflow

1. **Ingest** accepts local files and YouTube/Twitch URLs in one batch. Invalid sources fail independently.
2. **Review** presents critical ambiguities, source evidence, competing facts, and the downstream effect before recording an append-only correction.
3. **Dossier** presents the emergency brief, map playbooks, pattern evidence, Round explorer, and Veto Forecast. Expand a claim to inspect evidence, Observations, sample/denominator, confidence, contradictions, and unknowns. **Rounds read by the app** lists, apart from everything reviewed, the Rounds and kills the app read itself, each kill with its clip. Nobody has checked them. **What may be missing on <map>** groups the notices of that map by kind; each round number opens its Round, where the full notice is. **Partly read** marks a Round with any notice other than only that the scoreboard left right after it.

The Round explorer uses live stage intervals only. Replay and replay-transition wall time is excluded, and Setup through Resolution remains visible alongside Reaction and Pivot evidence.

### Recognizing the broadcast

The app knows the two scoreboards of most official VCT broadcasts since 2023, and the two
of the Chinese league, from 2025 and 2026. It looks at about 150 pictures spread over the
recording and uses a scoreboard only when it is certain. Otherwise it reads no rounds or
kills, and the report says why: the scoreboard is not known, too little play was shown, or
the picture has another size than 1920 by 1080 or 1280 by 720. Choose 1080p where you can.
The decision is saved with the recording and used again until the version of the reader or the
list of known scoreboards changes.

Use the original full picture. One that was clearly moved, cropped or resized is refused, but
a small change can pass. In tests on four recordings, some copies moved by up to 20 pixels
or resized to between 94 and 106 percent were accepted. On the one recording whose kills were
read from such copies, no kill or score was wrong, but in one copy one of six kills was missed.

### Reading kills from the video

Player names in the killfeed are read with the text recognition built into macOS,
or with Tesseract where that is missing. Before a video is read, the app checks
that text recognition works by reading a test image, and waits up to two minutes
for macOS to load it. If the check keeps failing, that video stops with an error
that says so, and no result is saved for it. If no text reader is installed at all,
the video stops at once and the error says what to install. Other videos in the
batch continue.

If text recognition works but fails on some frames, the rest of the video is still
read. The report lists each affected Round under its unknowns, with the time span
and the number of frames, because kills there may be missing. A row that stays on
screen across such a gap is counted once. If the text of the scoreboard could not be read in
some frames, the next run reads it again. When a run stops in one map of a recording, for
example because text recognition stops or the disk is full, the maps read before it are
saved and shown, and the report and the batch name the missing ones. The next run reads
only those. A result that has more of the recording is never replaced by such a run. One Tesseract read may take at most two
seconds; a slower one counts as a failed frame.

A report holds every published recording of its team and event, whatever batch it came with. An official
map counts once, also when two recordings show it. "Recordings" at the top of the report lists them
with their state, and one button leaves a recording out or takes it back. Nothing is deleted.

Small or blurred names, as in a 720p video, can stay unreadable while text recognition
works. When something that looks like a killfeed row stays on screen for a second or
more and its names are never read, the report lists that Round and time under its
unknowns. Sometimes that is only a wall behind the killfeed.

- **Who killed whom:** the name on the left of a row is the killer and the name on the right
  is the victim. A row that does not clearly show two different players gives no kill.
- **Two teammates in one row:** this is usually one bringing the other back to life, so it is never
  counted. Some abilities can kill a teammate, though. When the row is read for a second or more, shows
  no ring and its left player is not Sage, the report names both players and the time, so that a
  person can check it. This needs a Mac: with Tesseract, a row in one team color is not read.
- **Misread names:** a name with one or two letters taken for look-alikes, such as I for l, is
  still accepted. When the text could just as well be another player of either team, it stays unread.
- **Which kills count:** a kill counts when its row first appears between the start
  of the live round and seven seconds after the outcome, when the next buy phase
  begins. Rows from up to two seconds before the live start also count, in case the
  start was marked a little late.
- **Rounds the app read itself:** the same rules apply. When the broadcast does not
  show the start of such a round, kills count from the first moment the scoreboard
  proves live play. When it does not show the end, no row is left out for being late.
  A row that was already on screen when the scoreboard came into view, or that no picture
  since then clearly lacks, is left out, and the report names it with the span its kill
  must be from. When the scoreboard leaves while kills still count, the report says that
  kills there may be missing. After a restart, only play after the last start counts.
- **Which kill came first:** where a kill's time can be late and nothing else about the kills is
  open, the report asks a person which kill of the round came first. The answer settles only that,
  not the times. When the round later shows something else there, it is asked again.
- **The time of a missed kill:** pause a clip of the round when the kill line appears and press
  "Use this moment", or type the time.
- **A side that could not be read:** in rounds 1 to 12 a team is on one side, and in rounds 13
  to 24 on the other. When the known rounds of the half agree and the other half does not contradict
  them, the round gets their side, and it says so. That needs two other rounds that were read when
  the other half was on the other side, and three without that. One is enough when a person or the
  official record gives its side. Nothing of this is saved, so a correction changes it at once. When
  a person confirms the round, the side they were shown is saved as their word. Overtime rounds never
  get a side this way.
- **One map at a time:** a scoreboard of another match, or of an old round, does not
  change the map being read, and neither does a score that is misread for some seconds:
  a score that falls back was not this map's. When nothing shows whether the round went on
  or had ended, the report says that the moment it ended is unknown. A last score that was
  read only briefly is named, because nothing after it confirms it. When two scores were
  read after a round, or its score was read for only a few seconds, and no later score
  settles it, the report says that the winner is unknown. When a recording shows
  more than one map, the report names each with its times. The app reads the one between
  the two registered teams if there is only one; otherwise it reads none and says why. When
  the last score read is not a final score, the report says the map is not finished in the
  recording. Overtime rounds are read like the others. A score in a notice names its teams, or says
  that it is in the order on screen when the app does not know which side is which team.
- **Replays:** broadcasts replay kills after a round, and the same rows show again.
  A row that repeats a kill already counted in that round is left out if it appears
  three seconds or more after the outcome. Before that it counts, because a revived
  player can be killed again by the same opponent. On the reviewed full map, the
  earliest replayed row came 5.0 seconds after the outcome.
- **Rows left out:** the report names a left-out row under its unknowns, with the
  players, the time and the reason, unless it is clearly a replay:
  - A repeat after the outcome is not named when the victim could not have come back:
    all five agents on their team are known, none is Sage, and the victim is not
    playing Clove or Phoenix.
  - A row from outside the round is not named when the same kill was already counted
    in that round or the one before.
  - When the same opponent kills a revived player again while the first row is still
    on screen or has just left it, the two rows can look like one. The second kill is
    then left out. It is usually named, with a time that can be a few seconds early.
    It is not named if the names were often unreadable at that moment.
- **A ring beside the victim:** a white ring just left of the victim's name says that they may
  come back. For KAY/O, knocked down in his ultimate, and Phoenix, who returns from his, the game
  counts no death, so that row is not a kill. Their real death afterwards is. If the picture cuts
  away within about 1.5 seconds of such a row, a death shown there can be hard to tell from that
  row. It is then left out and named. For any other agent, or when the agent is not known, the kill
  counts and the report asks a person to check it. The same goes for KAY/O and Phoenix when the ring
  only becomes clear more than about 1.5 seconds after the row was first read.
  If the ring is lost while the row still shows, the row is not counted. The report names it,
  because it can also be a second kill. When the real death already shows below it, the row can
  still count as a second kill.
- **Kill times:** after the first pass, the app takes a second look at the five
  seconds before each row was read, ten frames per second, and times the kill at the
  first frame from which the row stays on screen. If the killfeed is hidden for a
  moment just after a row appears, the kill can be timed up to about four seconds late.
  If the second look fails, the kills stay and the report says that their times are
  less exact. Without macOS text recognition there is
  no second look: each kill is timed at the first checked frame where its names could
  be read, which can be later than the kill.
  The same happens to a single row whose place on screen was not found. The report names
  every kill timed that way, because its time can be up to five seconds late.
- **Evidence clips:** a detected event is left out when no complete clip can be cut
  for it. The report names the event, the players, the time and the reason. A trade is
  left out together with a kill it rests on. A reviewed event without a clip, or a file
  that no longer matches its recorded hash, stops the video instead.

### After an update of the app

Every new result says which version of the reader made it. That version changes only when the
app reads recordings differently. After an update that changes neither it nor the list of known
scoreboards, the saved results stay in use and nothing is saved twice. After any other, the next
run of a recording reads it again.

- **Corrected maps:** you can run their recording again. A map that you corrected keeps the
  readings your corrections were made on, and the report says that a newer reader exists. The
  other maps of the recording get the new readings. If the new reader no longer finds the
  corrected map in the same place, or finds another map where its rounds are, the run stops
  and the earlier result stays.
- **An older app on the same data:** it does not replace what a newer one has read, and says
  that it needs an update. Apps from before results had a version do not have this check.
- **A page left open:** when a map got new readings since you opened the Review page, or the page
  is from before results had a version, a correction from it is refused. The form keeps what you wrote.

### Checking against the official record

With your own [GRID Open Access](https://grid.gg/riot-open-access) key, the app finds the
official match a recording shows and compares every Round it read with that match: winner,
side, score, and each player's kills and deaths. Enter the key once on the Ingest page. It
is kept in the macOS Keychain, or in a private file under `~/.config/tacticue` on other
systems. "Remove key" on the same page deletes it, and matches found earlier stay. A key
in a file of your own, named by `GRID_KEY_FILE`, is only read. Without
a key, the app still reads the scoreboard, but it cannot save rounds or kills for a match
it does not know.

- **Finding the match:** the scores must fit exactly one official map in 16 readings, or
  in 19 with one that does not fit, and both teams must be known from their tags or from
  two player names each. Otherwise the report says why, and the Ingest page lists the
  closest matches for you to choose from.
- **Several maps in one recording:** each map gets its own match by the same rule. The maps
  around it only settle which of several fitting matches it is. A map without a match is
  a group of its own in the report, never counted together with the others, and the next
  run looks for its match again. A map whose match is from another event is left out. One report covers one event: the one you choose, or else the one with the
  most maps. When two events have as many, the app asks you.
- **No match:** for a scrim, choose "No official match (scrim)" on the Ingest page. The
  report then names the teams as the scoreboard does and the maps "unknown map 1, 2, 3", in
  a group with its own counts. When the name you typed does not settle which team you scout,
  the page asks, and you can change the answer later. Kills are not read, because that needs
  the names of the players.
- **Match not known yet:** without an event and a match, the rounds are saved in the same
  way under this name, and the page gives the reason. The app looks for the match again when
  it starts and when you open the batch or the report, at most once an hour, or when you
  press "Look for the match again". When it finds the match, the rounds move to the report
  of its event and the recording is analyzed again with it. Corrections stay. A scrim is
  never looked for, and a recording that you run again as a scrim leaves the match that was
  found for it. When you corrected rounds of that match, take those corrections back first.
- **Changing the match:** open the batch, expand its source and use "Change match". The
  reports then hold only the match you chose, for that map when the recording has several.
  Your newest choice counts: another map that had the same official map loses it, and the
  page and the report tell you which one. The app itself never replaces a match you chose.
  A report for another event leaves that map out, and your choice counts again in a report
  for its own event. A choice is lost, and named on the page or in the report, only when a
  newer choice takes its official map or the recording no longer shows the map you chose it
  for. The app refuses when a person has corrected or reviewed a map that would lose its
  match or move to another part of the recording.
- **Differences:** the report names each one on its Round. Nothing the app read is changed.
  Only a winner and score the video does not show are taken from the official record, and
  the Round says so. A correction by a person always wins. Kills of a Round whose play the
  recording hides, for example behind a replay, are named as not read, not as a difference.
- **Offline:** official answers are saved in `data/official/`, so a report opens without
  internet. Delete that folder to remove them. Reports already made keep the comparison.
- **GRID's terms** apply to your key and to the saved data. They allow non-commercial use
  and ask for the credit that the app shows on every page once it has saved such data. Read
  them before you share any.

## Local API

Every request that changes something must be sent as `application/json`.
The API and the website answer only when they are opened as `localhost`, `127.0.0.1` or
`[::1]`, on any port.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Check local SQLite connectivity and execution mode. |
| `GET` | `/workflow/meta-windows` | List exact recorded Patch Window x Competition Phase choices and roster revisions. |
| `POST` | `/workflow/batches` | Submit `sources`, `target_team`, and `meta_window_id`; returns a batch immediately. An empty `meta_window_id` means the event of the match the app finds, or `match-not-known` when it finds none. `no-official-match` means a scrim. |
| `POST` | `/workflow/batches/{batch_id}/scouted-team` | Say which `team` of the two `names` on the scoreboard of recording number `source` is the scouted one, and start the batch again. |
| `POST` | `/workflow/match-search` | List the recordings of one report (`target_team`, `meta_window_id`) without their match, and look again for those that are due, or for all with `again`. |
| `POST` | `/workflow/batches/{id}/official-match` | Choose the official map (`series_id`, `ordinal`) for the recording `source`, and `start_ms` of the map when it has several, and start its batch again. |
| `GET` | `/workflow/official-data` | Say whether a GRID key is saved. |
| `GET` | `/workflow/official-data/credit` | Say whether anything from GRID is saved, so that a page must show its credit. |
| `POST` | `/workflow/official-data/key` | Try a GRID key and save it when it works. |
| `DELETE` | `/workflow/official-data/key` | Remove the GRID key that the app saved. |
| `GET` | `/workflow/batches/{batch_id}` | Read per-source/stage progress and progressively available Map Games. |
| `GET` | `/workflow/review` | List unresolved ambiguities, facts the app read with their evidence, and stretches it could not read. Each kill is one item, and a correction may name any of its `keys`. Frames where nothing was found are left out. |
| `POST` | `/workflow/review/corrections` | Record an audited correction and invalidate affected stages. |
| `POST` | `/workflow/readings/corrections` | Correct one round or kill that the app read itself: `map_game_id`, the `key` from the report, `change`, `author`, `reason`, and `saw`, the round's `state` that the page showed. A `change` of `null` takes the correction back. |
| `POST` | `/workflow/readings/newer-reader` | Read the recording of `map_game_id` again with the newest reader and keep the corrections of its rounds. |
| `POST` | `/workflow/recordings/left-out` | Leave the recording `source_id` out of the report of `target_team` and `meta_window_id`, or take it back, with `left_out` true or false. Nothing is deleted. |
| `GET` | `/workflow/dossiers/{target_team}?meta_window_id=...` | Read the latest matching completed dossier or an explicit partial/unknown contract. |
| `POST` | `/workflow/clips` | Get the clip of any stretch of a recording, of at most 15 seconds: `source_id`, `start_ms` and `end_ms`. It is cut now, unless it was opened before. The answer has its `sha256` for the address below, and the `start_ms` and `end_ms` that its pictures show. |
| `GET` | `/workflow/evidence/{sha256}` | Read a persisted evidence frame or clip by content hash. Original source media, unsafe MIME types, and paths outside the artifact root are rejected. |

Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Verification

The tests need the packages in `requirements-dev.txt` too:

```bash
pip install -r requirements-dev.txt
python tools/verify.py --output data/verification-report.json
```

GitHub runs the same checks on every pull request and on every push to main, with the
backend tests on macOS (`.github/workflows/checks.yml`). The job named `checks` passes
only when all the others did. A run tests the pull request merged with its base as it was
at that moment. A push or an edit to the pull request starts a new run; a later change to
the base does not. Run some of the checks with `--only`, for example
`python tools/verify.py --only python_tests --jobs 8`.

The backend tests are shared out over five Macs by the times in `tools/test_seconds.json`.
A test that is not in that file still runs; it counts as one second. Each report lists the seconds,
and names every test that took more than 5 seconds and is not in the file: add those.
The test processes of one run share the recordings that the tests draw, and what the app decoded
from them (`tests/generated.py`), so the first test that uses a recording takes longer than the others.
Python, FFmpeg and Tesseract come from a cache that the run on main saves
(`.github/mac-tools.sh`). A pull request that changes only Markdown files does not run
the backend tests. So that no test can depend on one, the other runs delete them first.

The verification tool runs Python/API/end-to-end tests, Ground Truth validation, the
website tests, ESLint, the production build, the browser tests, and `npm audit`. The browser tests
(`website/browser-tests`) open the built report page in Google Chrome over the real backend, with a
recording drawn for them. They need Chrome, or another Chromium named in `BROWSER_PATH`. The website remains on Next 15.5 and pins its vulnerable transitive
PostCSS and Sharp packages to patched releases; `npm audit --audit-level=high` is a
required gate.

When a change makes the app read recordings differently, raise `READER_VERSION` in
`wayfinder/reader_version.py` and save the new readings with
`python -m tests.test_saved_readings --save`. `tests/test_saved_readings.py` fails when that was
forgotten. It covers the scoreboard, the rounds and the killfeed, but not abilities or the spike.

## Tools

- `tools/ground_truth.py` validates or manages Ground Truth packages.
- `tools/corpus.py` validates the hash-bound external complete-map and full-broadcast corpus.
- `tools/dev.py` starts the complete local application.
- `tools/verify.py` runs local release checks and writes a machine-readable report.
- `tools/killbench.py` runs the killfeed reader over each round of a recording and writes the kills it found.
- `tools/score_kills.py` compares those kills with labels made by a person: matched, missed, extra, and the timing error.
- `tools/positions.py` fetches the pictures for the minimap reader and trains and measures its network.

Reviewed vision assets are local-only and optional: set `WAYFINDER_VISION_RUNTIME_MANIFEST`,
`WAYFINDER_VISION_RUNTIME_MANIFEST_SHA256`, and `WAYFINDER_VISION_CACHE` together. Ability
rules are hash-bound reviewed assets. Objective templates additionally require a separate
hash-bound review record for the source Broadcast VOD, crop, layout, Patch Window,
reviewer/time, and calibration; downloaded candidate icons cannot load. A model that reads
the ability icons additionally requires a single promotion record that cross-binds its
checkpoint, model card, held-out gate report, Core ML artifact/parity report, reviewed
corpus and prediction lineage, and rollback checkpoint. No such model is approved, and this
repository has no tool to make one. Missing or partial configuration fails closed.
