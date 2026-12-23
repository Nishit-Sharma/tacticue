# What an evidence clip covers

An evidence clip covers the time its decoded pictures are on screen: from the first frame's time until the recording replaces the last one. For the recording's own last picture, that is the end of its stored duration. The stored source binding states that span and never more, so it can be a few frames shorter than the interval that was requested. An event outside the span is refused when a correction is saved.

A clip holds the source frames that start inside the requested interval, on the same rounded millisecond clock the extractors use. When an interval begins while an earlier frame is still on screen, that frame is left out and the span starts at the next frame. The earlier picture may belong to a replay or another Round, so it is not used as evidence for this one. A clip is refused when more than 250 ms has no new picture, or when the request runs more than 50 ms past the last picture.

A clip is registered, bound to its source and kept for reuse only after both the clip file and the source recording pass their hash checks.

## Reviewed Rounds of an incomplete map

A truncated Map Game can expose its corrected, evidence-linked reviewed Rounds in a partial dossier when correction stages are current and there are no critical review blockers. Truncation does not make the map ready or authorize tactical frequency and counterplay claims.
