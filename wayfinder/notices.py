"""What a notice in a report is about.

A notice names its kind where it is made, so a report can group notices without reading their words. A new kind of notice
is one line in NoticeKind, with the words that stand for it under "What may be missing on <map>".
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from .rounds import ROUND_RESTARTED


class NoticeKind(Enum):
    """Its saved code, what is not known about a round, and what that means for the round's kills."""

    def __new__(cls, code: str, fact: str = "", kills: str = "", only_if: str = "") -> "NoticeKind":
        member = object.__new__(cls)
        member._value_ = code
        member.fact, member.kills = fact, kills
        # The words of a notice that is about kills, where not every notice of its kind is.
        member.only_if = only_if
        return member

    # About a whole map, so it is never grouped by rounds.
    MAP = "whole_map"

    # From the scoreboard. These are the codes of the gaps in a Round.
    ROUND_NOT_SHOWN = "round_not_shown", "The scoreboard never shows the round", "its kills were not read"
    ROUND_RESTARTED = ROUND_RESTARTED, "The round was restarted", "kills before its last start are not counted"
    START_UNKNOWN = ("live_start_not_shown", "Start of the round unknown",
                     "kills before play was first seen were not counted", "were not counted")
    PLAY_NOT_SHOWN = "live_play_not_shown", "The scoreboard never shows the round being played", "its kills were not read"
    END_UNKNOWN = "round_end_not_shown", "End of the round unknown", "kills may be missing", "may be missing"
    AFTER_END = "after_end_not_shown", "Scoreboard gone right after the round", "a late kill may be missing"
    WINNER_UNKNOWN = "winner_not_shown", "Winner unknown"
    SIDE_UNKNOWN = "side_not_shown", "Side unknown"
    VIEW_INTERRUPTED = "view_interrupted", "Scoreboard gone during the round", "kills may be missing"
    SCORE_WITHOUT_TEAMS = "score_without_teams", "The score was read, but not which team has which number"

    # From the killfeed.
    TEXT_FAILED = "killfeed_text_failed", "Text recognition failed on part of the killfeed, kills may be missing"
    ROW_UNREAD = "killfeed_row_unread", "A kill line could not be read"
    ROW_LEFT_OUT = "killfeed_row_left_out", "A kill line was left out, the round says why"
    TEAMMATES_IN_ROW = "killfeed_teammates_in_row", "A kill line shows two teammates", "a kill may be missing"
    MAY_HAVE_COME_BACK = "killed_player_may_have_come_back", "A killed player may have come back", "one kill may be too many"
    KILL_TIME_LATE = "kill_time_late", "The time of a kill can be some seconds late"
    WITHOUT_CLIP = "left_out_without_clip", "A kill or another event was left out, because it has no clip"

    # From the clip of the end of a round, which shows who won it.
    ROUND_WITHOUT_CLIP = "round_without_clip", "The end of the round has no clip"

    # From the pictures of the Spike.
    SPIKE_DISAGREES = "spike_disagrees", "Two places on screen disagree about the plant or how the round ended"

    # From the comparison with the official record.
    PLAY_HIDDEN = "play_hidden", "Part of the play is hidden, kills are missing"
    OFFICIAL_WINNER = "winner_from_official_record", "The winner is from the official record"
    OFFICIAL_SIDE = "side_from_official_record", "The side is from the official record"
    OFFICIAL_SCORE = "score_from_official_record", "The score, or a part of it, is from the official record"

    # From the other rounds of the map.
    SIDE_OF_HALF = "side_from_its_half", "The side is from the other rounds of its half"


def line_of(code: str | None, text: str = "", *, killfeed_read: bool = True) -> str | None:
    """The words for all notices like this one, or None when only the notice itself can say what it is about."""

    kind = next((kind for kind in NoticeKind if kind.value == code), None)
    if kind is None or not kind.fact:
        return None
    # Where no killfeed was read at all, "may be missing" would sound as if the rest was.
    return f"{kind.fact}, {kind.kills}" if kind.kills and killfeed_read and kind.only_if in text else kind.fact


class Notice(str):
    """One notice, in plain words. It reads as its whole text: the map, the Round if it is about one, and what is unknown.

    It holds from since_ms up to until_ms in the recording. For a notice about kills, a missing or doubtful kill happened in
    that time. A notice about a whole map has neither.
    """

    kind: NoticeKind
    official_map: str
    round_number: int | None
    body: str
    since_ms: int | None
    until_ms: int | None

    def __new__(cls, kind: NoticeKind, official_map: str, body: str, round_number: int | None = None,
                since_ms: int | None = None, until_ms: int | None = None) -> "Notice":
        about = official_map if round_number is None else f"{official_map} round {round_number}"
        notice = super().__new__(cls, f"{about}: {body}")
        notice.kind, notice.official_map, notice.body, notice.round_number = NoticeKind(kind), official_map, body, round_number
        notice.since_ms, notice.until_ms = since_ms, until_ms
        return notice

    def __getnewargs__(self) -> tuple[NoticeKind, str, str, int | None, int | None, int | None]:
        return self.kind, self.official_map, self.body, self.round_number, self.since_ms, self.until_ms

    def at(self, place: str) -> "Notice":
        """The same notice where another map has this map's name."""

        return Notice(self.kind, f"{self.official_map} {place}", self.body, self.round_number, self.since_ms, self.until_ms)

    def saved(self, game_id: int, place: str) -> dict[str, Any]:
        """What an analysis saves about this notice beside its text. Older ones have no times."""

        times = {} if self.since_ms is None else {"since_ms": self.since_ms, "until_ms": self.until_ms}
        return {"map_game_id": str(game_id), "place": place, "kind": self.kind.value, "round_number": self.round_number,
                "body": self.body, **times}
