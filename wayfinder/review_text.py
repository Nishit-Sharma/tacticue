"""Plain words for what the Review page shows. The saved reasons, messages and codes stay as they are."""

from __future__ import annotations

import re
from typing import Any, Mapping

from .extraction.contract import CoverageState
from .extraction.vision import KILLFEED_UNREADABLE

UPDATES_THE_REPORT = "Updates this map and its report."
NOT_COUNTED = "Not counted in the report."
UNKNOWN_STRETCH = "Treated as unknown. It does not mean nothing happened."
CHECK_FIRST = "Check this moment in the recording before you choose."

_SAVED_TEXTS = {
    # Effects, labels and hints saved with what is open about a Round or map.
    "Recomputes only this Map Game and its downstream dossier.": UPDATES_THE_REPORT,
    "Official Rounds remain blocked until corroborated boundary evidence exists.":
        "Holds this map back until its rounds are confirmed.",
    "Candidate boundary in source footage": "Moment in the recording",
    "Verify this frame before selecting the candidate fact.": CHECK_FIRST,
    "Use the reviewed candidate boundary": "Use this moment",
    "Unresolved Map Game boundary": "Unclear moment in the recording",
    # What is open.
    "A corroborated outcome has no corroborated Setup or live start.": "This round's end is confirmed, but not its start.",
    "The source begins after this Round's Setup boundary.": "The recording starts after this round had begun.",
    "Live start is not corroborated.": "The moment this round went live is not confirmed.",
    "Official Round resolution is not corroborated.": "The end of this round is not confirmed.",
    "The corroborated scores do not advance by one official Round.": "The score did not go up by one in this round.",
    "No reviewed or independently corroborated Round boundary evidence is available.":
        "No round start or end is confirmed on this map.",
    "Observed sides did not swap at the required boundary.": "The teams did not swap sides when they should have.",
}
_SAVED_PATTERNS = (
    (re.compile(r"(\w+) interrupts official live-play evidence\."), "The live game was off screen during this round ({})."),
    (re.compile(r"Official boundary evidence conflicts: (.+)\."), "The evidence for this round does not agree ({})."),
    (re.compile(r"(\w+) has only one independent evidence source\."), "Only one source shows this, so it is not confirmed ({})."),
    (re.compile(r"Round order jumps from (\d+ to \d+)\."), "The round numbers jump from {}."),
)

# What a lane reads, and what may be missing where it was not read.
_LANES = {
    "killfeed": ("the killfeed", "kills"),
    "objective": ("the spike", "plants and defuses"),
    "side_rail": ("the abilities", "abilities"),
}
_WHY_NOT_READ = {
    KILLFEED_UNREADABLE: "The app could not read {lane} here",
    "one or more localized killfeed rows could not be resolved": "The app could not read every row of {lane} here",
    "roster OCR unavailable": "The app had no text reader for {lane} here",
    "no unique reviewed layout match": "The app does not know this broadcast layout, so it did not read {lane} here",
    "no canonical live Round owner": "No round was live here, so the app did not read {lane}",
    "canonical reviewed live Round ownership is unavailable":
        "No confirmed round covers this, so the app did not read {lane} here",
}
_MAP_NOT_FINISHED = "The app could not finish reading this map, so kills, plants, defuses and abilities may be missing"
_RUN_AGAIN = " Run it again. If it says the same, check that the video plays to the end, or get it again."
_FAILURES = {
    "reviewed layout or map revision is unavailable: ": "The app could not prepare this map, so it did not read {lane}",
    "Round ownership review decode failed closed: ": _MAP_NOT_FINISHED,
    "selective vision decode failed closed: ": _MAP_NOT_FINISHED,
}
_WHY_BY_COVERAGE = {
    CoverageState.HIDDEN.value: "{lane} was not on screen here",
    CoverageState.REPLAY.value: "A replay was on screen here, so the app did not read {lane}",
    CoverageState.NON_LIVE.value: "No round was live here, so the app did not read {lane}",
    CoverageState.UNKNOWN_LAYOUT.value: _WHY_NOT_READ["no unique reviewed layout match"],
}


def plain(saved: str) -> str:
    """The plain words for a saved text, or the text itself when none are known."""
    if saved in _SAVED_TEXTS:
        return _SAVED_TEXTS[saved]
    for pattern, words in _SAVED_PATTERNS:
        if found := pattern.fullmatch(saved):
            return words.format(found.group(1).replace("_", " "))
    return saved


def plain_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: plain(value) if key in {"label", "observation", "evidence"} and isinstance(value, str) else value
            for key, value in row.items()}


def map_not_finished(row: Mapping[str, Any]) -> bool:
    """Whether this says that the whole map was not read. It is saved once for every lane."""
    reason = row.get("reason")
    return isinstance(reason, str) and any(
        reason.strip().startswith(prefix) for prefix, why in _FAILURES.items() if why == _MAP_NOT_FINISHED)


def coverage_text(row: Mapping[str, Any]) -> str:
    """Say why a stretch was not read and what may be missing there."""
    if row.get("review_candidate"):
        return "Picture saved so that a person can check which round it belongs to."
    lane, missing = _LANES.get(str(row.get("lane")), ("the picture", None))
    reason, coverage = row.get("reason"), str(row.get("coverage"))
    reason = reason.strip() if isinstance(reason, str) else ""
    why, detail = _WHY_NOT_READ.get(reason), ""
    if why is None:
        prefix = next((value for value in _FAILURES if reason.startswith(value)), None)
        why = _FAILURES[prefix] if prefix else _WHY_BY_COVERAGE.get(coverage, "The app could not read {lane} here")
        if why == _MAP_NOT_FINISHED:
            return f"{_MAP_NOT_FINISHED}.{_RUN_AGAIN} Saved reason: {reason.removeprefix(prefix)}"
        # A reason nobody has put in plain words yet is shown as it is. "Sampled" says only that the app looked.
        if reason and not reason.endswith(" sampled"):
            detail += f" Saved reason: {reason.removeprefix(prefix or '')}"
    text = why.format(lane=lane)
    text = text[0].upper() + text[1:]
    # Nothing is missing outside a live round.
    may_miss = f", so {missing} may be missing" if missing and coverage != CoverageState.NON_LIVE.value else ""
    if may_miss and ", so " in text:
        may_miss = f" and {missing} may be missing"
    return f"{text}{may_miss}.{detail}"
