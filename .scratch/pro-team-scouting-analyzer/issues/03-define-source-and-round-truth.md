# Define source, Map Game, and Round truth

Type: grilling
Status: resolved
Blocked by:

## Question

What observable truth and confidence states define Broadcast VOD content, Series and Map Game boundaries, official Round setup/start/end, tactical-stage transitions, replays, wipes, pauses, timeouts, desk footage, truncated sources, and analyzer stop conditions—and which ambiguities must block a dossier until reviewed?

## Answer

Maintain two synchronized but independent timelines:

1. **Broadcast State** classifies source intervals as pre-map, live observer feed, replay, transition/wipe, pause/timeout, desk/intermission, post-map, or unrelated footage.
2. **Game State** records the canonical Series, Map Game, Round, score, side, clock, spike, winner, and tactical-stage timeline reconstructed from corroborated Observations and Ground Truth.

A real Round shown during a replay belongs only to Broadcast State and must never advance Game State or duplicate evidence. Every boundary carries its supporting signals, conflicts, and one of four confidence states: corroborated, observed, inferred, or unresolved. Reviewed Ground Truth supersedes detector output without deleting the original evidence.

A Map Game source interval begins with the earliest confirmed material belonging to that game, including agent select or a pre-map slate when available. Competitive Game State begins with Round 1 Setup. Map identity and participating teams require corroborating VOD or metadata signals; VLR and rib.gg are supporting sources, not silent overrides. A Map Game completes only after a confirmed final Round outcome and terminal score/post-map state. EOF alone never proves completion.

Each Round owns its Setup, live play, and official resolution:

- **Setup starts** when the new-round/buy state and expected score/side are established.
- **Live play starts** at barrier drop or the corresponding round-clock transition.
- **The Round ends** when outcome evidence such as the winner state, score increment, elimination, defuse, explosion, or time expiry is corroborated.
- Replays and broadcast transitions are excluded. A following Round's Setup never belongs to the previous Round.

Setup is an official boundary state. Opening, Mid-round, Commitment, Resolution, Reaction, and Pivot are evidence-backed tactical Inferences. A Commitment may be abandoned and return to Mid-round through a Pivot; Resolution begins only with a terminal objective or outcome state.

Tactical and technical pauses remain attached to the Map Game but are separate intervals from active play. A pause that interrupts a Round preserves that Round's identity while wall-clock duration is excluded from tactical timing. Desk and intermission footage sits outside Map Game play.

The deep analyzer stops at the confirmed Map Game end. If the source begins late, ends early, or loses official state without a terminal outcome, it stops at the last corroborated game interval and marks the Map Game or Round truncated; it never stretches the last Round to video EOF. A long-broadcast indexer may then continue searching for later Series.

A **Critical Ambiguity** blocks only the affected Map Game or Round from becoming ready when it concerns team identity, Official Map/revision, side, Round number/order, Round ownership, live-versus-replay classification, or boundaries needed to assign evidence safely. Uncertain tactical-stage timing or non-critical events suppress or qualify affected claims but do not block unrelated reports.
