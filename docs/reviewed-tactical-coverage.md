# Reviewed tactical interval coverage

A reviewed companion may include `tactical_coverage`, an array of human assertions for a single source. Absence or an empty array means coverage is unknown. Each record requires:

- `series_key`, `ordinal`, `round_number`: canonical round identity.
- `kind`: an exact kind supported by tactical aggregation; `team_role`: `target_team` or `opponent`.
- `start_ms`, `end_ms`: a half-open source interval contained in continuous canonical live-observer footage for that round, not a whole-round completeness claim.
- `observation_ids`: every reviewed companion observation in that scope and interval. An empty list is an explicit reviewed zero, not missing coverage.
- `review_references`: nonempty companion-supplied review references. These are not resolved video artifacts or independently verified links.
- `reviewed: true` and `status: "complete"`: the reviewer's assertion about that interval and kind.

Records for the same round, kind, and role must not overlap. Validation checks the references to companion observations and canonical live windows; it cannot establish that the reviewer found every event. The workflow returns the assertions as `source_manifest_tactical_coverage` and retains the original source-bound companion artifact. The read-time `tactical_coverage_revision` compares the source assertion basis (revision 0) with the latest correction ID for any map from that source. `effective_tactical_coverage` is populated only when the assertion is current; any correction makes all source assertions stale, including assertions on other maps. A revised manifest cannot reset that watermark. Legacy assertions without a basis and missing coverage are unknown. Stale and unknown are not reviewed zeros. The revision is a read-time snapshot and must be checked again by any future consumer. Assertions cannot yet be revalidated against corrected state. This does not enable rates or counterplay: partial intervals do not establish full-round coverage, and no independently reviewed completeness is implied. Existing companions without this field continue to represent unknown coverage.
