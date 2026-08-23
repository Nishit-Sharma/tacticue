# Select authoritative competitive-data sources

Type: research
Status: resolved
Blocked by:

## Question

Which primary or authorized data sources can reliably and lawfully supply VCT event phases, patch context, series formats and veto rules, teams, rosters, players, Map Games, scores, sides, compositions, picks, and bans for a local-first scouting system, and what access, licensing, rate-limit, provenance, and caching constraints would each impose?

## Answer

Use VLR and rib.gg as the first release's practical Riot-derived structured sources for schedules, events, teams, rosters, Map Games, scores, compositions, maps, and veto history. Ingest them independently, preserve each provider and upstream lineage, source URL, retrieval time, and raw value, and surface disagreements or missing fields instead of silently choosing one.

Their Riot API lineage makes them preferred operational feeds, but provider transformations and manual corrections still mean Broadcast VOD Observations and reviewed analyst corrections decide conflicts. Riot publications remain the preferred source for patch, event-format, and rule context when available. GRID/VALORANT Data Portal may replace or supplement these feeds later, but access to it does not block the local first release.

Public lineage evidence: [VLR staff confirms Riot API access](https://www.vlr.gg/401/live-vlr-gg-scorebot) and [the rib.gg team identifies Riot API as its data source](https://www.reddit.com/r/ValorantCompetitive/comments/v0gz7n).

Full primary-source findings: [Authoritative competitive-data sources](../research/competitive-data-sources.md).
