# Official-broadcast HUD invariants and package variance

Research date: 2026-08-23

## Decision

Treat the **meaning** of the official observer HUD as stable and its pixels as package-specific.

Wayfinder may label ten-player Ability State from the two side rails during calibrated **modern-package** live-play coverage and derive an `AbilityUse` observation from a temporal state transition. It must not claim that the rails are universal or continuous. An official 2024 Americas Spanish feed provides a direct legacy/minimal-layout counterexample: player status is arranged across the top and there are no ten-player ability rails. Replays, desk/player cameras, full-screen scoreboards, pauses, wipes, low-resolution encodes, hidden/minimal HUD modes, and unrecognized packages create explicit coverage states. A state change across one of those gaps is an interval-bounded observation or `unknown`, never a fabricated frame-exact cast. ([official 2024 Americas Spanish counterexample](https://www.youtube.com/watch?v=uIJ8CEhdWDk&t=3601s))

The smallest reliable design is therefore:

1. classify the broadcast phase (`live`, `replay`, `timeout_or_pause`, `scoreboard_or_post_round`, `transition_or_non_gameplay`, or `unknown`);
2. recognize a versioned package/layout before interpreting fixed regions;
3. read side rails, killfeed, top scoreboard, minimap, and selected-player HUD independently;
4. fuse only live, visible, calibrated observations over time;
5. emit an explicit coverage mask for every claimed fact.

This conclusion is based on first-party Riot documentation and sampled official Riot/VCT broadcasts from modern 2024 global, 2025 EMEA/Americas/Pacific, and 2026 Americas packages, plus the official 2024 Americas legacy counterexample. English, Japanese, Portuguese, and Spanish feeds were sampled. The modern samples show the same core observer semantics but different branding, colors, spacing, overlays, camera inserts, and replay treatments. ([2025 EMEA sample](https://www.youtube.com/watch?v=IuxNn1UMqiI&t=60s), [2025 Americas sample](https://www.youtube.com/watch?v=rajW2dqh2Gw&t=448s), [2025 Pacific sample](https://www.youtube.com/watch?v=hdotlYcOOIs&t=4500s), [2024 Champions Japanese sample](https://www.youtube.com/watch?v=gIfwiZ_YM20&t=4500s), [2026 Americas Portuguese sample](https://www.youtube.com/watch?v=SNdXzVqg1dg&t=1801s), [2024 Americas Spanish counterexample](https://www.youtube.com/watch?v=uIJ8CEhdWDk&t=3601s))

## First-party sample set

| Package dimension | Official sample | What it establishes |
| --- | --- | --- |
| VCT EMEA 2025, map-only, English, 1080p source | [MKOI vs. FNC — Stage 2 Map 1](https://www.youtube.com/watch?v=IuxNn1UMqiI&t=60s) | The live observer frame carries two five-player side rails. Visible live slots include agent/player identity, health, credits, armor/loadout, basic-ability icons and state marks, and ultimate state; the selected-player bottom HUD repeats the observed player's abilities at larger scale. The rail collapses dead players and production overlays can cover other regions. |
| VCT Americas 2025, map-only, English | [NRG vs. MIBR — Stage 1 Map 1](https://www.youtube.com/watch?v=rajW2dqh2Gw&t=448s) | The same semantic regions exist, but team treatment, sponsor placement, rail styling, and scoreboard geometry differ from EMEA. |
| VCT Pacific 2025, full-day English feed | [PRX vs. GE / T1 vs. FS — Stage 1 Playoffs Day 2](https://www.youtube.com/watch?v=hdotlYcOOIs&t=4500s) | A long broadcast interleaves desk segments, walkouts, player cameras, match graphics, live play, full scoreboards, and explicit replay cards. Live gameplay retains the two five-player rails, minimap, top score/timer, killfeed, and selected-player HUD. |
| Champions Seoul 2024, global English package | [VIT vs. TE](https://www.youtube.com/watch?v=bN3TDSjKLKY&t=300s) | The earlier global package retains the same semantic HUD regions while changing branding, colors, sizes, and overlay styling. |
| Champions Seoul 2024, official Japanese feed | [Group Stage Day 1](https://www.youtube.com/watch?v=gIfwiZ_YM20&t=4500s) | Localized commentary/desk/graphic text can change while agent art, player IDs, ability glyphs, weapon glyphs, minimap, scoreboard values, and killfeed structure remain largely language-neutral. The Japanese feed still includes player-camera and transition intervals with no gameplay HUD coverage. |
| VCT Americas 2026, official English and Portuguese feeds | [English live sample](https://www.youtube.com/watch?v=emCBQFzKC0I&t=1523s); [Portuguese live sample](https://www.youtube.com/watch?v=SNdXzVqg1dg&t=1801s) | Both use the modern two-rail geometry in live play. The Portuguese feed supplies especially clear state boundaries: [replay with rails suppressed and an explicit `REPLAY` mark](https://www.youtube.com/watch?v=SNdXzVqg1dg&t=1829s), [full economy/scoreboard replacing the rails](https://www.youtube.com/watch?v=SNdXzVqg1dg&t=1841s), [desk/break with game HUD absent](https://www.youtube.com/watch?v=SNdXzVqg1dg&t=3013s), and [tactical timeout with game HUD absent](https://www.youtube.com/watch?v=SNdXzVqg1dg&t=4131s). Riot identifies English, Spanish, and Portuguese as official Americas broadcast languages. ([Riot broadcast listing](https://valorantesports.com/en-US/news/vct-americas-2025-stage-2-everything-you-need-to-know)) |
| VCT Americas 2024, official Spanish feed, legacy/minimal package | [EG vs. FUR / SEN vs. KRÜ at 1:00:01](https://www.youtube.com/watch?v=uIJ8CEhdWDk&t=3601s) | Live play has the minimap, top score/status row, and selected-player HUD but no two five-player side rails. This package cannot supply always-visible ten-player Ability State and must never be sent through a modern-rail decoder. |

These are representative observations, not a proof that every Riot-authorized regional or third-party co-stream uses one overlay. Riot explicitly supports a `Minimal Broadcast HUD` for custom observer perspectives, so a valid official-looking match can intentionally omit ordinary in-game UI for an external overlay. ([VALORANT Patch Notes 1.14](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-1-14/))

## Stable semantic signals and their limits

| Region | Stable enough to label when visible | What varies | Required fail-closed behavior |
| --- | --- | --- | --- |
| Ten-player side rails | In calibrated modern packages: team side; five player slots per team; agent/player identity; alive/dead state; health; credits; armor/loadout; weapon; basic-ability state marks; ultimate readiness/progress. Sampled modern 2024–2026 packages preserve these meanings. Riot calls this the player loadout HUD and has changed its team-color treatment, confirming that the concept is first-party while the rendering is mutable. ([Patch Notes 2.09](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-2-09/)) | The rails do not exist in the sampled official 2024 Americas Spanish legacy/minimal layout. Where rails exist, left/right team assignment, attacker/defender color, order, dimensions, typography, portraits, icon art, sponsor adjacency, selected-slot highlight, dead-player collapse, and external-overlay substitution still vary. Riot has changed dead-player rendering and team-side behavior across patches. ([official legacy counterexample](https://www.youtube.com/watch?v=uIJ8CEhdWDk&t=3601s), [Patch Notes 0.50](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-0-50/), [Patch Notes 1.0](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-1-0/)) | Classify package/state before rail extraction. If the package has no rails, or a live player's rail slot/glyph is missing, clipped, too small, occluded, or unmapped, emit `ability_state=unknown`. A dead/inactive modern-rail slot is `not_applicable_dead`, not an invented inventory state. |
| Killfeed | A transient elimination record with killer and victim identities plus a weapon/ability glyph; sampled packages place it in the upper-right region and use team tinting. The feed can also express multi-kills and special glyphs such as headshots when the package exposes them. | Exact anchor, direction, font, row count, fade duration, icon schema, team colors, assist representation, and ordering. Riot has fixed observer killfeed team colors and multi-kill ordering in separate patches, proving both fields can be wrong or change over time. ([Patch Notes 3.0](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-3-0/), [Patch Notes 6.11](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-6-11/)) In 2026 Riot added assist/assisting-ability data to the team killfeed; that does not establish that every observer overlay exposes it, so it needs a package-specific acceptance test. ([Patch Notes 12.05](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-12-05/)) | Dense-sample the killfeed while rows are on screen. Never turn a missing row into “no kill.” Mark clipped/faded/unreadable fields unknown, preserve row order as observed, and gate every row by live/replay state before canonicalizing it. |
| Top scoreboard and objective strip | Team identities, score, current-round clock, side/color, and spike/round phase are stable semantic anchors during ordinary live play. Riot observer updates explicitly cover consistent attacker/defender coloring and scoreboard correctness. ([Patch Notes 1.0](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-1-0/)) | Shape, location, logos, names/abbreviations, series/map counters, timeout markers, sponsor marks, overtime treatment, and plant animation. A full scoreboard is a separate overlay and can obscure live regions. | Do not infer a clock, score, plant, or round boundary from a region whose package/layout is unrecognized. Use cross-frame agreement; treat wipes and full-scoreboard intervals as non-live/unknown until the live anchors stabilize again. |
| Minimap | Map geometry, team-colored player markers, currently exposed player/observer information, and some placed/projectile utility are useful observations. Riot documents observer-specific team colors for placeable utility and observer minimap controls. ([Patch Notes 2.09](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-2-09/)) | Map rotation/scale, crop, portrait versus numeric marker, team color, observer fog/information rules, and which abilities render. Riot has fixed individual abilities missing or appearing incorrectly and allows minimal-HUD observers to inherit minimap toggle settings. ([Patch Notes 1.0](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-1-0/), [Patch Notes 3.04](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-3-04/)) | The minimap is supporting evidence, not complete ability truth. If hidden, toggled, occluded, or below the calibrated resolution, mark minimap coverage unknown without downgrading a simultaneously readable side rail. Never conclude that utility was unused because its world/minimap marker was absent. |
| Selected-player HUD | Spectated player identity, health, weapon/ammo, and larger ability glyph/state are stable when a first-person player is selected. It is valuable redundancy for the selected rail slot. | Placement and styling vary; the region disappears or changes under free/cinematic camera, death, drone/projectile follow, minimal UI, full overlays, and some transitions. Riot explicitly removed the ability HUD while an observer enters drone camera and allows observers to hide the in-game UI. ([Patch Notes 0.49](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-0-49/), [Patch Notes 1.07](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-1-07/)) | Use it to corroborate the selected player, not as the only all-player source. A conflict with the rail becomes a review item; disappearance alone is not an ability use. |
| Replay/timeout/transition state | Sampled VCT packages display replay cards/ribbons, round-win cards, scoreboard overlays, stage/desk shots, and player cameras. In the official 2026 Portuguese sample, replay suppresses the rails, the full economy overlay replaces them, and timeout/desk states remove the gameplay HUD entirely. ([replay](https://www.youtube.com/watch?v=SNdXzVqg1dg&t=1829s), [economy overlay](https://www.youtube.com/watch?v=SNdXzVqg1dg&t=1841s), [desk](https://www.youtube.com/watch?v=SNdXzVqg1dg&t=3013s), [timeout](https://www.youtube.com/watch?v=SNdXzVqg1dg&t=4131s)) Riot defines tactical timeouts as 60-second movement freezes and distinguishes technical pauses. ([Patch Notes 2.09](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-2-09/)) | Text, language, color, placement, wipe animation, picture-in-picture treatment, lead/lag relative to replay content, and whether a timeout uses gameplay, player camera, desk, or full graphic. | Exclude replay/pause/non-gameplay intervals from live facts. Because a replay label may lag the first replay frame or disappear before the final wipe, expand the exclusion interval to adjacent discontinuities and require stable live anchors before resuming. If classification is uncertain, the interval is unknown. |

## Ability Use is a temporal HUD transition

The user's scope is correct for the modern package: its side rails expose all ten visible players' Ability State during ordinary live play, even when the ability's world effect is outside the minimap or observed camera. The fact to derive is the UI transition, not an unseen animation. Legacy/minimal packages without those rails have no equivalent ten-player source and must abstain.

For an alive player in a calibrated live interval:

| Transition | Allowed observation | Caveat |
| --- | --- | --- |
| finite charge `n -> n-1` | `AbilityUse` occurred within the interval between the last readable `n` state and first readable `n-1` state | Purchases, sellbacks, round reset, agent-specific recharge/retrieval, or corrections during non-live phases are not uses. Mapping is agent- and patch-specific. |
| `ready -> cooldown` | `AbilityUse` occurred within the transition interval | The HUD may expose activation, deployment, active, cooldown, destruction, or retrieval as distinct or visually similar states. Preserve the raw before/after state and map only reviewed transitions. |
| ultimate `ready/points -> spent/new points` | Ultimate-use candidate within the interval | Cross-check live phase, selected-player HUD, killfeed/world evidence, and round reset. Do not equate every point change with a cast. |
| state differs across a short readable sampling gap | interval-bounded candidate with reduced timing precision | Store `[last_visible_time, first_visible_time]`; do not assign the midpoint as ground truth. |
| state differs across replay, timeout, wipe, scoreboard, round boundary, missing rail, or unrecognized layout | `unknown`; no automatic `AbilityUse` | The changed state may have occurred while uncovered, during a reset, or only in replay footage. |

Every derived event must retain both source frames, player/agent/ability identity, raw state labels, package ID, patch window, timestamps, transition interval, per-endpoint confidence, and the live/coverage decision. This makes later correction or a new package decoder recomputable rather than silently rewriting the original observation.

## Package and quality variance

### Layout and language

The sampled packages share broad anchors—minimap upper-left, score/timer upper-center, killfeed upper-right, two side rails, selected-player HUD along the bottom—but this is a routing hint, not a universal coordinate contract. EMEA, Americas, Pacific, and global Champions differ in rail width, row height, team palette, logos, selected-player highlight, sponsor blocks, full-scoreboard presentation, player-camera picture-in-picture, and replay ribbons.

Language mainly changes desk/analyst text, transition graphics, scoreboard labels, and some banners. Agent portraits, ability/weapon glyphs, numeric health/credits/ammo, player IDs, and minimap geometry are largely language-neutral in the sampled Japanese and Portuguese modern feeds. OCR still needs the package language because team names, round/timeout/replay text, and full-screen graphics can be localized. More importantly, language does not identify layout: Riot lists English, Spanish, and Portuguese as official Americas feeds, yet the sampled 2024 Spanish legacy package lacks the rails seen in sampled 2025–2026 modern feeds. ([Riot broadcast listing](https://valorantesports.com/en-US/news/vct-americas-2025-stage-2-everything-you-need-to-know), [legacy sample](https://www.youtube.com/watch?v=uIJ8CEhdWDk&t=3601s))

### Patch/version drift

Riot's own notes show that observer semantics and rendering are versioned product behavior, not immutable pixels:

- dead players changed between hidden/greyed/collapsed treatments and team colors/positions changed across side swaps; ([Patch Notes 0.50](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-0-50/), [Patch Notes 1.0](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-1-0/))
- minimap utility colors, active-ultimate state, and specific ability visibility have received observer fixes; ([Patch Notes 2.09](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-2-09/), [Patch Notes 3.0](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-3-0/))
- killfeed colors, ordering, and assist fields have changed; ([Patch Notes 3.0](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-3-0/), [Patch Notes 6.11](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-6-11/), [Patch Notes 12.05](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-12-05/))
- minimal broadcast HUD, hidden UI, cinematic/projectile/drone cameras, and observer-follow modes can intentionally suppress or alter ordinary regions. ([Patch Notes 1.14](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-1-14/), [Patch Notes 1.07](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-1-07/), [Patch Notes 3.04](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-3-04/))
- Minimal HUD has even omitted observer plant/defuse bars, and Riot fixed abilities displaying the wrong observer team color in 2025. Presence and color are evidence with a versioned reliability limit, not oracle truth. ([Patch Notes 4.10](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-4-10/), [Patch Notes 10.00](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-10-00/))

The package ID must therefore include at least event/region, season or effective interval, broadcast-language treatment, source resolution/aspect, and layout fingerprint. Patch is separately required for agent/ability-state semantics.

### Resolution and compression

Nominal resolution is not enough. In the inspected 1920×1080 EMEA frame, individual rail ability glyphs occupy only a few dozen source pixels; a 360p transcode reduces them to roughly single-digit dimensions before compression. At that scale the broad rail and score remain detectable while individual ability charge/state marks are not reliable. Motion, smoke/flash effects, bitrate changes, rescaling, letterboxing, stream overlays, and repeated encoding further damage small glyphs and killfeed text.

Use an empirical per-region capability gate, not a guessed global “HD” flag:

- locate package anchors and calculate the actual glyph/character pixel size;
- reject a region when its calibrated quality model cannot meet held-out precision/recall;
- allow coarse scoreboard/phase coverage while fine ability/killfeed coverage is unknown;
- validate 1080p first, then admit 720p or lower only when the reviewed corpus passes the same event-level gate.

## Coverage contract

Coverage must be independently recorded for `side_rail`, `killfeed`, `top_scoreboard`, `minimap`, `selected_player_hud`, and `broadcast_phase`.

Recommended reason values:

- `visible_calibrated`
- `not_applicable_dead`
- `hud_hidden_or_minimal`
- `replay`
- `timeout_or_pause`
- `scoreboard_or_post_round`
- `transition_or_non_gameplay`
- `occluded_or_clipped`
- `below_quality_threshold`
- `unrecognized_package`
- `ambiguous_state`
- `decode_or_sampling_gap`

An all-player Ability Use claim is permitted only when the relevant player's rail transition has two readable endpoints inside one continuous live round and the agent/patch transition mapping is known. A world or minimap effect can corroborate it but is not required. Conversely, a visible world effect does not repair an unknown player/ability attribution.

Killfeed coverage is event-window coverage, not frame coverage. A sparse sampler can miss an entire row between samples; “killfeed visible but empty” at one frame cannot prove no elimination occurred. Use dense sampling around combat/health/alive-state changes and retain `unknown` when the row's arrival or fade is outside the sampled interval.

## Training and evaluation implications

1. **Do not train one full-frame class to memorize one VCT skin.** Train/evaluate package recognition and small semantic ROI readers; retain deterministic temporal fusion.
2. **Label raw state before derived events.** Ground Truth should contain rail-slot crops and state, killfeed rows, top score/objective state, minimap visibility, selected-player state, broadcast phase, package ID, and coverage reason. `AbilityUse` and kill events are temporal products of those labels.
3. **Split by package/event, not random frame.** A held-out event/season/language must remain unseen so near-identical adjacent frames cannot inflate accuracy.
4. **Include hard negatives.** Replays of earlier kills/uses, round-reset/purchase transitions, dead-slot collapse, full scoreboards, timeout still frames, player cams, desks, wipes, sponsor overlays, drone/projectile cameras, and low-bitrate encodes are required negatives or unknowns.
5. **Score event timing as intervals.** Evaluate identity and transition correctness plus overlap/error against the reviewed time interval; do not demand fictional frame-exact labels when the HUD only bounds the event.
6. **Measure coverage and error separately.** Report supported-live minutes, unknown minutes by reason, precision/recall on covered events, and false-live events from replay/transition leakage. A model that abstains on an unsupported package is better than one that reports plausible fiction.

## Initial support boundary

The first trained/evaluated release should target calibrated 16:9 official VCT footage from the sampled modern 2024 global, 2025 EMEA/Americas/Pacific, and 2026 Americas package families at a proven fine-HUD quality tier. It should support:

- ten-player side-rail state and transition-derived Ability Use;
- live killfeed eliminations with only fields visibly present in that package;
- top score/clock/spike phase;
- minimap and selected-player HUD as independent supporting observations;
- explicit replay, timeout/pause, scoreboard/post-round, transition, low-quality, hidden-HUD, and unknown-package exclusion.

Out of automatic ten-player Ability coverage until separately calibrated and evaluated: the sampled legacy/minimal layout with no side rails, unofficial overlays/co-streams, vertical/cropped video, POV recordings without the broadcast HUD, packages using external overlays with no readable ten-player state, and any resolution/compression tier that fails the fine-HUD gate. Legacy layouts may still provide score, killfeed, minimap, and selected-player facts through their own calibrated readers; they cannot be promoted to all-player ability coverage.

## Decision in one line

**Label all ten players' visible side-rail Ability State and derive Ability Use from reviewed live temporal transitions, but version the pixels by package/patch and make every hidden, replayed, transitional, uncalibrated, or unreadable interval an explicit coverage unknown.**
