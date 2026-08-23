# Define the Ground Truth corpus and quality gates

Type: grilling
Status: resolved
Blocked by: 03, 05, 10, 11, 12

## Question

What minimum set of broadcasts, Map Games, maps, edge cases, annotations, review rules, detector metrics, segmentation tolerances, claim-level evaluations, veto calibration, and counterplay checks must become Ground Truth before the specification can call the analyzer trustworthy?

## Answer

Build a layered reviewed corpus: short detector fixtures, full Rounds, complete Map Games, and long multi-Series broadcasts. It must cover every Official Map version used by the release plus replays, transitions, pauses, overtime, side swaps, missing starts/ends, score corrections, HUD variants, and Target Team appearances in different broadcast positions.

Two-pass human review certifies Map Game/Round boundaries, Broadcast State, identity, side, score, and key tactical labels. Release gates measure boundary tolerances, live-versus-replay precision/recall, identity and score accuracy, event metrics, claim evidence correctness, tell false-positive rate, veto calibration, counterplay traceability, and end-to-end dossier review. Critical truth errors block release; tactical uncertainty may ship only when it is accurately surfaced.
