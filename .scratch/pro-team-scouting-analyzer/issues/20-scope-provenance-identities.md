# Make observation and correction identities scope-safe

Type: implementation
Status: resolved
Ticket: WF-021
GitHub: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/23
Source plan: `plans/004-scope-provenance-identities.md`
Blocked by: 19

## Goal

Namespace companion-local Observation IDs by canonical source/Map Game identity
and constrain immutable correction supersession so independent or partial
reviewed facts cannot erase one another.

## Acceptance

- Two sources may reuse a local Observation ID without collision; reruns produce
  the same canonical ID.
- Exact repeated canonical observations collapse instead of double-counting;
  conflicting repeats fail closed.
- Correction supersession is same-kind, same-Map Game, same-review-item, and
  active-leaf only; partial revisions merge over their predecessor chain.
- Review resolution, selective recompute, evidence linkage, and unrelated Map
  Games remain correct through sequential corrections and reruns.
