# Validate reviewed companions before persistence

Type: implementation
Status: resolved
Ticket: WF-020
GitHub: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/22
Source plan: `plans/003-validate-reviewed-companions.md`
Blocked by: 18

## Goal

Parse and cross-check the entire reviewed companion, canonical Game State, media
bounds, observations, and veto input before any reviewed manifest or canonical
truth row is committed.

## Acceptance

- Duplicate/empty IDs, invalid shapes, missing Rounds, non-live observations,
  media overruns, invalid vetoes, and conflicting reviewed facts fail before
  reviewed Map Game/Round/StateInterval/stage persistence.
- The valid acquired Source/artifact may remain immutable and deduplicated.
- Reviewed analysis has a small prepare-then-commit seam; automatic unreviewed
  Map Game indexing remains progressive and cannot create official Rounds.
- Reviewed rerun/correction behavior and the full release gate remain green.
