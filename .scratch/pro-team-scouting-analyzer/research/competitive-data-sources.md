# Authoritative competitive-data sources

Research date: 2026-08-22

## Recommendation

Use a two-source authoritative stack:

1. **GRID's VALORANT Data Portal/Data Platform** for machine-readable VCT entities and match telemetry. Riot calls the portal the official home for VALORANT in-game data and says it gives pro teams detailed official-match and scrim data; Riot and GRID later made GRID the worldwide official VCT data partner and the only distributor of real-time official VCT data. ([Riot's VDP announcement](https://valorantesports.com/en-US/news/riot-games-and-grid-launch-new-valorant-data-portal/), [Riot on GRID as its trusted data source](https://www.riotgames.com/en/news/esports-betting-sponsorships), [GRID partnership announcement](https://grid.gg/riot-games-and-grid-announce-exclusive-global-esports-data-partnership/))
2. **Riot's first-party competition and game publications** for competition-phase definitions, event formats, veto procedure, patch applicability, and game-content/version context: the [VCT League Handbook](https://valorantesports.com/en-US/season/115571062868511862/handbook), event-specific rules in Riot's [Competitive Operations Library](https://competitiveops.riotgames.com/en-US/library?game=val), official [VALORANT Esports news](https://valorantesports.com/en-US/news), and official [patch notes](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-13-02/).

Normalize those sources into a small, source-linked local **Event Manifest**. Do not treat that manifest as a new authority: every value must retain its owning source, document version, effective interval, and retrieval time.

This decision has an access gate. Do not make GRID a hard runtime dependency until a real account has proven field coverage and the current written license permits this product's storage, transformation, report output, and possible commercial/team use. Until then, the implementation may use VOD-derived observations plus analyst-confirmed Riot event metadata, but not unofficial scraped match databases as substitute truth.

## Why the public Riot API is not the answer

Riot documents `VAL-CONTENT-V1` and `VAL-MATCH-V1`, but the latter is player-account match history keyed by match ID or opted-in PUUID, not a VCT tournament discovery API. More importantly, Riot's current VALORANT developer policy says personal-key applications are unsupported, requires player opt-in for player data, and explicitly lists **scouting—seeing an opponent's stats before a match—as an unapproved use case**. ([VALORANT developer policy and API list](https://developer.riotgames.com/docs/valorant))

Therefore:

- Do **not** use `VAL-MATCH-V1`, RSO, leaked match IDs, or an undocumented Riot endpoint for this scouting product.
- The VDP/GRID professional-team or custom license is the appropriate authorized route because Riot created it specifically for professional match and scrim analysis.
- The official [Public Content Catalog](https://developer.riotgames.com/docs/valorant#assets) may be used for permitted names/assets, but Riot warns that it is manually updated and can lag a patch. It cannot establish which patch or map version an event actually used.

## Coverage decision by required fact

| Required fact | Authoritative source | Decision and limitation |
| --- | --- | --- |
| VCT season, event, and competition phase | Riot League Handbook and event news; GRID tournament/series IDs | Riot's handbook explicitly models events and phases such as Stage 1 Regular Season and Playoffs and their Bo3/Bo5 formats. Store a curated phase ID in the Event Manifest and link it to the Riot page. Do not infer a meta boundary from a tournament name alone. ([2026 League Handbook](https://valorantesports.com/en-US/season/115571062868511862/handbook)) |
| Event rules, series format, and veto/side-selection procedure | Riot Competitive Operations Library and event-specific rulesets | Use the ruleset version applicable on the match date. Rules define the permitted procedure, not necessarily the actual picks/bans performed in a particular series. The library is versioned and contains global and event-specific VCT rulesets. ([Riot Competitive Operations Library](https://competitiveops.riotgames.com/en-US/library?game=val)) |
| Patch and map-version context | Event-specific Riot rules/news first; Riot patch notes second | Record the explicitly announced event patch. Never assign a match's patch merely because its date falls after public patch release: esports can remain on a different patch. Patch notes are authoritative for what changed, not for event adoption. ([official patch-note example](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-13-02/)) |
| Teams and tournament participation | GRID Central Data; Riot handbook as cross-check | GRID's static feed covers tournaments, teams, and series; Riot's handbook lists the Tier 1 participating teams. Preserve GRID IDs and aliases rather than joining by display name. ([GRID platform scope](https://cdn.grid.gg/gridgg/GRID_Open_Data_Platform_Agreement_05.04.2022.pdf), [2026 League Handbook](https://valorantesports.com/en-US/season/115571062868511862/handbook)) |
| Players and rosters | GRID Central Data plus the players actually present in Series State | Use match participants as the authoritative lineup for a played Map Game. Current roster membership and historical effective-date coverage must be tested after access; a present-day team page must not rewrite an old lineup. GRID documents player roles in Central Data and player state in played series. ([GRID player roles](https://grid.helpjuice.com/en_US/client-help/can-i-get-role-information-about-a-player-), [GRID Series State overview](https://grid.helpjuice.com/en_US/cloud9-x-jetbrains-hackathon/what-is-the-series-state-api)) |
| Series, Map Games, rounds, scores, winners, and sides | GRID Central Data + Series State | Central Data discovers scheduled/played series; Series State exposes games/maps and segments/rounds, including team side, score, and player state. GRID's own examples query winners and kills at series, game, and segment levels. ([Open Access quick start](https://grid.helpjuice.com/3673199), [final-state query guide](https://grid.helpjuice.com/en_US/client-help/how-to-get-information-about-the-final-state-of-a-mapgameseries)) |
| Agent compositions | GRID Series State | GRID documents player `character` in game state. Verify that character identity is complete for every required VCT region and historical season before relying on it. ([Series State overview](https://grid.helpjuice.com/en_US/cloud9-x-jetbrains-hackathon/what-is-the-series-state-api)) |
| Actual map picks, bans, and side choices | GRID if the contracted VALORANT schema exposes the actual sequence; otherwise VOD/broadcast evidence plus analyst confirmation | Public GRID material confirms series format, maps, games, and sides, but does not establish an actual VALORANT veto-sequence field. Treat picks/bans as **unproven coverage**, not an assumed API feature. Riot rules supply procedure only. |
| Detailed round events used to align or validate the VOD | GRID Series Events/File Download if licensed; Series State for final aggregates | GRID offers event-by-event historical JSONL and final-state JSON, but event/file access can require a higher access tier. Some event types may be absent, so the VOD remains the tactical evidence source. ([GRID historical-data guide](https://grid.helpjuice.com/en_US/client-help/what-historical-data-does-grid-offer-and-how-far-back-does-it-go), [File Download API guide](https://grid.helpjuice.com/how-do-i-use-the-file-download-api?kb_language=en_US)) |

GRID should seed identity, official outcomes, and validation—not replace VOD analysis. Tactical stages, setup geometry, Pressure Signals, pivots, reactions, tells, and counterplay remain VOD-derived observations/inferences unless GRID's licensed payload supplies a directly observed fact.

## Access, rate, history, and reliability constraints

### GRID

- Access is application-based. GRID currently advertises a free professional-team tier with premium features, a free but limited non-commercial tier, and custom paid access for other uses. The VALORANT portal asks applicants to request access and wait for GRID to define the entitlement. ([VALORANT Data Portal access page](https://grid.gg/get-valorant/), [GRID access plans](https://grid.gg/get-access/))
- Public Open Access is not proof of full VCT entitlement. GRID says limited access omits features such as Series Events, File Download, and Stats Feed; the exact title/series scope depends on the account. ([Open Access quick start](https://grid.helpjuice.com/3673199))
- Current published rate limits are: closed-platform Series State 1,200 requests/minute overall and 75/series; Central Data 40/minute; Stats 10/minute; File Download 20/minute; and three Series Events connections/series. Open Access is 180 Series State requests/minute overall, six/series, and 20 Central Data requests/minute. ([GRID rate limits](https://grid.helpjuice.com/rate-limits-for-products))
- GRID says every supported title has at least two years of historical data, but title-specific completeness varies. That is insufficient to promise all historical VCT seasons without a coverage query. ([GRID historical-data guide](https://grid.helpjuice.com/en_US/client-help/what-historical-data-does-grid-offer-and-how-far-back-does-it-go))
- The API is keyed. Keep the key outside the repository and OS-portable configuration; for this local release, use the macOS Keychain or an untracked environment secret. A cached dossier must remain usable without a live key, subject to the license's retention terms.
- IDs are source identities, not immutable domain truth. Preserve aliases and supersession records, and never destructively merge two people or teams only because their names match.

### Riot publications and assets

- The League Handbook, event news, rulebooks, and patch notes are first-party human publications, not a supported bulk data API. Curate the few required facts; do not automate against undocumented `valorantesports.com` endpoints.
- Save source URL, title, publication/version date, retrieval time, and a content hash. Store extracted factual fields and citations. Do not redistribute copied articles or rulebooks.
- Use the Public Content Catalog only under Riot's stated free-use allowance and keep its release identifier. Expect it to lag patches. ([Riot Public Content Catalog](https://developer.riotgames.com/docs/valorant#assets))

## Licensing and caching gate

The exact current GRID terms are not public on the access pages. A public 2022 early-access agreement is useful only as a warning, not as the contract to design against: it made rights purpose-specific and dependent on GRID's rights-holder license, allowed only limited use/copying for the approved purpose, treated data and documentation as confidential, and allowed services or title coverage to change. ([archived public GRID early-access agreement](https://cdn.grid.gg/gridgg/GRID_Open_Data_Platform_Agreement_05.04.2022.pdf))

Before implementation depends on GRID, obtain written answers for:

1. Eligibility and price for an independent local tool versus a VCT team's use.
2. Included competitions, regions, seasons, scrims, endpoints, and historical depth.
3. Whether raw payloads, event JSONL, normalized facts, backups, derived features, model-training examples, and analyst corrections may be stored locally, and for how long.
4. Whether generated dossiers, aggregate statistics, clips/timestamps, and model outputs may be shown to team staff or paying customers.
5. Required attribution, confidentiality controls, data residency, deletion on termination, and treatment of derived data after termination.
6. Whether a later cloud worker changes the approved purpose, security terms, or license tier.

Do not guess a cache TTL. Once the contract is known, cache the minimum data needed for repeatable analysis and offline report use; enforce any deletion/retention term centrally.

## Provenance contract

Every imported or curated fact should carry, at minimum:

- authority class: `grid_official`, `riot_publication`, `vod_observation`, `analyst_ground_truth`, or `community_unverified`;
- provider object ID and source URL/document ID;
- provider publication/event timestamp, retrieval time, and fact effective interval;
- provider schema/document version and raw-payload/content hash;
- importer/transformation version;
- superseded-by pointer instead of destructive overwrite;
- analyst correction identity/time and the original value.

Raw GRID payload retention is conditional on the license. If retention is forbidden, keep the permitted normalized provenance and hashes only. Riot phase/patch/rule facts should cite the exact source document, not a search result or a community summary.

## Sources not accepted as authority

- **VLR.gg, rib.gg, THESPIKE, community wikis, HenrikDev, and other unofficial APIs/scrapers:** potentially useful for discovery or a visible discrepancy warning, but not for ground truth, automatic correction, model labels, or silent fallback. No public evidence reviewed establishes them as Riot's authorized official VCT distributor.
- **Undocumented Riot/VALORANT Esports web APIs:** an official-looking hostname does not create a supported API or license. Do not reverse-engineer or scrape them.
- **Commercial sports-data vendors:** accept only if the vendor contract proves authorized Riot/GRID lineage for the specific VCT fields. Preserve both vendor and original-provider provenance; otherwise classify the data as third-party/unverified.

Community data may be shown to an analyst as `community_unverified` only when it is clearly separated from official and reviewed evidence.

## Required access pilot

The source decision is complete, but feasibility remains conditional. The smallest next task is to apply for VDP/GRID access and test a sample spanning at least two VCT phases and two regions. The pilot must export the account's schema/entitlements and answer, field by field:

- tournament/phase hierarchy and patch/version fields;
- stable team/player IDs, aliases, roster history, and actual participants;
- series format, map order, actual veto sequence, and side choices;
- Map Game and round segmentation, score, winner, agents, economy, kills/trades, spike/objective events, utility, and positions;
- historical depth, corrections after match completion, rate behavior, and bulk-download availability;
- permissible local retention, derivative analysis, analyst sharing, and later cloud processing.

Any absent field falls back to source-linked Riot curation or reviewed VOD evidence—not an unofficial scraper.

## Decision in one line

**GRID/VDP is the sole authoritative machine-data candidate; Riot publications define event/meta/rule context; VOD plus analyst review fills verified gaps; public Riot match APIs and community scrapers are excluded from the authoritative path.**
