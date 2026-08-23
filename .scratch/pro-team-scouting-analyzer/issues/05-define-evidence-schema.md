# Define the observation and evidence schema

Type: grilling
Status: resolved
Blocked by: 03, 04

## Question

What canonical records and provenance links must distinguish raw samples, detector outputs, Observations, Ground Truth, Inferences, Recommendations, identities, sides, positions, movement, utility, combat, spike state, economy, Pressure Signals, source timestamps, corrections, and analyzer/model versions without conflating detection confidence with scouting confidence?

## Answer

Use two linked record chains: `Source -> Segment -> Series -> MapGame -> Round -> StateInterval` for timeline truth, and `RawSample -> Detection -> Observation -> Inference -> Recommendation` for evidence. Identity, side, position, movement, utility, combat, spike, economy, and Pressure Signal records attach to the smallest valid timeline interval and retain their source timestamps.

Every derived record stores its input identifiers, analyzer/model version, creation time, and supersession state. Detection confidence measures extractor certainty; scouting confidence measures support for an Inference or Recommendation and is calculated separately from sample size, independence, contradictions, and Ground Truth. Corrections append reviewed Ground Truth and invalidate only affected downstream records without deleting original evidence.
