from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Optional, Tuple


@dataclass(frozen=True)
class TimeWindow:
    id: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("window boundaries must include a timezone")
        if self.end <= self.start:
            raise ValueError("window end must be after its start")

    @classmethod
    def from_iso(cls, id: str, start: str, end: str) -> "TimeWindow":
        return cls(id=id, start=_parse_iso(start), end=_parse_iso(end))


@dataclass(frozen=True)
class RosterWindow:
    team_id: str
    revision: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        TimeWindow(self.revision, self.start, self.end)


@dataclass(frozen=True)
class MetaWindow:
    patch_window_id: str
    competition_phase_id: str
    start: datetime
    end: datetime
    roster_revisions: Tuple[Tuple[str, str], ...]

    @property
    def id(self) -> str:
        rosters = ",".join(f"{team}:{revision}" for team, revision in self.roster_revisions)
        return f"{self.patch_window_id}&{self.competition_phase_id}@{self.start.isoformat()}:{rosters}"


def build_meta_windows(
    patch_windows: Iterable[TimeWindow],
    competition_phases: Iterable[TimeWindow],
    roster_windows: Iterable[RosterWindow] = (),
) -> Tuple[MetaWindow, ...]:
    rosters = tuple(roster_windows)
    results = []
    for patch in patch_windows:
        for phase in competition_phases:
            start = max(patch.start, phase.start)
            end = min(patch.end, phase.end)
            if start >= end:
                continue

            boundaries = {start, end}
            for roster in rosters:
                if roster.start < end and roster.end > start:
                    boundaries.add(max(start, roster.start))
                    boundaries.add(min(end, roster.end))

            ordered = sorted(boundaries)
            for slice_start, slice_end in zip(ordered, ordered[1:]):
                active = tuple(
                    sorted(
                        (roster.team_id, roster.revision)
                        for roster in rosters
                        if roster.start <= slice_start and roster.end >= slice_end
                    )
                )
                results.append(
                    MetaWindow(
                        patch_window_id=patch.id,
                        competition_phase_id=phase.id,
                        start=slice_start,
                        end=slice_end,
                        roster_revisions=active,
                    )
                )
    return tuple(
        sorted(
            results,
            key=lambda item: (
                item.start,
                item.end,
                item.patch_window_id,
                item.competition_phase_id,
            ),
        )
    )


def intersect_windows(left: TimeWindow, right: TimeWindow) -> Optional[TimeWindow]:
    start = max(left.start, right.start)
    end = min(left.end, right.end)
    if start >= end:
        return None
    return TimeWindow(f"{left.id}&{right.id}", start, end)


def _parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("ISO timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)
