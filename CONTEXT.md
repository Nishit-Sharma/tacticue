# Valorant Scouting

The domain language for turning broadcast footage into evidence-backed scouting reports about a professional Valorant team.

## Language

**Target Team**:
The team a scouting report is intended to explain and prepare against.
_Avoid_: Enemy, Ally

**Opponent**:
The team playing against the Target Team in a particular Map Game.
_Avoid_: Enemy, Ally

**Broadcast VOD**:
An untrusted source recording that may contain one Map Game or many Series, along with replays, transitions, pauses, desk segments, and other non-game footage.
_Avoid_: Match, Map

**Series**:
A competitive contest between two teams consisting of one or more Map Games.
_Avoid_: Match

**Map Game**:
One played Valorant map within a Series, containing its official Rounds.
_Avoid_: Map, Match

**Round**:
One official scored round within a Map Game, including its pre-round setup and live-play period but excluding broadcast replays and transitions.

**Broadcast State**:
The classification of what the source recording is presenting, independently of whether the footage belongs to the current official game timeline.

**Game State**:
The canonical competitive timeline of a Series, Map Game, Round, score, side, clock, objective, and outcome reconstructed from corroborated Observations and Ground Truth.

**Truncated Map Game**:
A Map Game whose source begins after official play started, ends before a confirmed final outcome, or contains an unresolved loss of official game state.

**Critical Ambiguity**:
Unresolved uncertainty about identity, ordering, live-versus-replay classification, or boundaries that could assign evidence to the wrong Map Game or Round.

## Round Stages

**Setup**:
The pre-round period in which teams buy and establish their initial positions, ending at barrier drop.

**Opening**:
The first live contest after barrier drop, before teams begin adapting from their initial plan.

**Mid-round**:
The live period in which teams probe, gather information, rotate, and adapt before a decisive commitment.

**Commitment**:
The point at which a team decisively executes, contests, stacks, retakes, or otherwise commits resources to a plan.

**Resolution**:
The closing state of a Round, including post-plant, retake, save, elimination, defuse, or time expiry.

**Reaction**:
An observed change in a team's behavior following an opponent action or newly available information.
_Avoid_: Round Stage

**Pivot**:
A meaningful change from a team's prior direction or plan during a Round.
_Avoid_: Rotation

**Pressure Signal**:
The observable tactical footprint created by revealed or running players, utility, gunfire, footsteps, location, duration, and timing; it excludes commentary and crowd volume.
_Avoid_: Noise, Loudness

**Candidate Tell**:
A repeated behavioral pattern supported by at least two Observations but not yet enough Reviewed Rounds on independent Map Games to treat as stable. A pattern found in Machine-read Rounds stays one until a person has confirmed enough of the Rounds that show it.

**Confirmed Tell**:
A behavioral pattern observed in at least three Reviewed Rounds across at least two Map Games, and not denied by the other Reviewed Rounds.

## Competitive Context

**Official Map**:
A Riot-published standard Valorant map, whether current, historical, or newly released.
_Avoid_: Map Game

**Patch Window**:
A period governed by the same materially relevant Riot game balance and map changes.

**Competition Phase**:
An event segment treated as one competitive context; regional groups and playoffs are separate, while each Masters or Champions event spans groups and playoffs.

**Meta Window**:
The intersection of a Patch Window and Competition Phase within which tactical evidence is considered comparable.

**Veto Forecast**:
A probability-ranked forecast of an upcoming Series' map bans and picks, conditioned on both teams and the applicable competitive context and veto rules.
_Avoid_: Veto Prediction

## Validation

**Ground Truth**:
A human-reviewed correction or annotation accepted as the reference answer for evaluating later analyzer changes.

**Reviewed Round**:
A Round whose winner, side and kills a person confirmed: in a reviewed file, or in the report by saying that the Round is right and no kill is missing. Correcting one value, or agreeing with the official record, does not make a Round reviewed.
_Avoid_: Checked Round, Verified Round

**Machine-read Round**:
A Round the app read from the scoreboard and killfeed itself. A report lists it apart from the Rounds of a reviewed file, also after a person confirmed it, and counts rounds won, first kills and findings from it in that same part. Each value comes from its best source: a person, then the official record, then the app. A side that none of them gives is the one of the other Rounds of its half, when those leave no doubt. No claim or count of a reviewed file uses it.
_Avoid_: Ground Truth, Reviewed Round

**Observation**:
A fact directly supported by source evidence and linked to its Broadcast VOD timestamp or clip.

**Ability State**:
The broadcast-HUD-reported availability or remaining charges of each named player's abilities at a timestamp during live play.

**Ability Use**:
An observed change in a player's Ability State that records an activation or spent charge, supported by a stable player/agent HUD identity across time.

**Inference**:
A conclusion derived from one or more Observations and reported with confidence and sample size.

**Recommendation**:
Proposed counterplay derived from Observations and Inferences, never presented as directly observed fact.
_Avoid_: Observation, Inference
