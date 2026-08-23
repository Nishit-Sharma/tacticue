# Bound automatic broadcast indexing and reject false slates

Type: implementation
Status: resolved
Ticket: WF-022
GitHub: https://github.com/Nishit-Sharma/valorant-vod-analyzer/issues/24
Source plan: `plans/005-bound-automatic-indexing.md`
Blocked by: none

## Goal

Keep the nine-hour coarse index bounded by streaming decoded frames, gating OCR
behind cheap conservative features, and preventing structural layout guesses or
transient HUD loss from creating a terminal Map Game end.

## Acceptance

- Generated colorful gameplay, desk, replay, highlight, and transient HUD-loss
  negatives cannot create PRE_MAP/MAP_END or official Round truth.
- MAP_END requires explicit repeated terminal evidence; structural layout alone
  can request OCR but cannot end a Map Game.
- Most negative frames invoke no OCR and candidate frames have an executable
  bounded call budget.
- Automatic indexing does not retain an entire raw decode chunk; existing public
  decode results, nonzero VideoToolbox seek, stats, and progressive callbacks stay
  compatible.
- Synthetic checks never satisfy the real M5 benchmark; full verify passes and
  the no-corpus benchmark remains gated.
