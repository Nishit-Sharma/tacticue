"""What a run says when it could not read every map of a recording, or saved no rounds at all.

An analysis that lacks something has "stopped": the ids of the maps that were read to their end, the maps that are missing
and one plain text. Without it, every map was read, and older analyses never have it.
"""
from __future__ import annotations

import errno
import re
import subprocess
from collections import Counter
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.killfeed import TextRecognitionUnavailable
from wayfinder.notices import NoticeKind

KEPT = "The result of the earlier run was kept, because it has more of this recording."
# How the text of a stopped analysis ends.
_ADVICE = re.compile(r" ?(?:Free some disk space and run|Run) the recording again\b.*$")
# A map with its place, as such a text names it.
_PART = re.compile(r"(?:^The kills of |^|, | and )(.+?) \([^)]*\)")
VIDEO = "the video could not be read"
DISK = "the disk is full"
FAILED = "the app failed while reading"
_FAILS_AGAIN = "If it fails at the same map again, the window where the app was started shows the error."


# How an analysis says that a map which the recording shows is not in its result. First the reasons of a map that belongs to
# another event. Any other reason after these words is from before maps without a match were read.
_ELSEWHERE = re.compile(r"The map from [\d:]+ to [\d:]+ is not in this report: (?:This map is from |The match that a person chose for "
                        "this map, |The official match that fits (?:belongs to another event|was played on ))")
_UNREAD = re.compile(r"The map from [\d:]+ to [\d:]+ is not in this report: |"
                     r"The scoreboard was read from [\d:]+ to [\d:]+, but (?:the app does not know (?:which match|whether) |"
                     r".* is the only team name that could be read there)|"
                     r"(?:.+?: )?Another map starts in this recording, from |(?:.+?: )?This recording shows \d+ maps: .* The app cannot tell ")
_PLACE = re.compile(r"\d+:\d\d:\d\d to \d+:\d\d:\d\d")


class MapPart(NamedTuple):
    game_id: int
    official_map: str
    place: str
    # The rounds of this map are in the result, and only its kills are missing.
    rounds_shown: bool = False
    # Why it was not read.
    reason: str = VIDEO


def reason_of(error: BaseException) -> str:
    """Why a map could not be read, in words that follow "because"."""

    seen: BaseException | None = error
    clip_failed = False
    while seen is not None:
        # SQLite gives no number, only its own words.
        if getattr(seen, "errno", None) in (errno.ENOSPC, errno.EDQUOT) or "database or disk is full" in str(seen):
            return DISK
        clip_failed = clip_failed or isinstance(seen, subprocess.SubprocessError)
        seen = seen.__cause__ or seen.__context__
    if isinstance(error, TextRecognitionUnavailable):
        return "text recognition stopped"
    if clip_failed:
        return "a clip could not be made"
    return VIDEO if isinstance(error, ContractError) else FAILED


def stops_every_map(error: BaseException) -> bool:
    return isinstance(error, TextRecognitionUnavailable) or reason_of(error) == DISK


def stopped(read: Sequence[MapPart], missing: Sequence[MapPart]) -> dict[str, Any]:
    """What an analysis saves about the maps it lacks."""

    names = Counter(row.official_map for row in (*read, *missing))
    done = _listed([f"{row.official_map} {row.place}" if names[row.official_map] > 1 else row.official_map for row in read])
    killless = [f"{row.official_map} ({row.place})" for row in missing if row.rounds_shown]
    unread: dict[str, list[str]] = {}
    for row in missing:
        if not row.rounds_shown:
            unread.setdefault(row.reason, []).append(f"{row.official_map} ({row.place})")
    texts = [f"{done} was read to its end." if len(read) == 1 else f"{done} were read to their end."] if read else []
    if killless:
        texts.append(f"The kills of {_listed(killless)} were not read, because {VIDEO}.")
    texts += [f"{_listed(maps)} {'was' if len(maps) == 1 else 'were'} not read, because {reason}." for reason, maps in unread.items()]
    again = "Free some disk space and run the recording again" if DISK in unread else "Run the recording again"
    texts.append(f"{again}; {done} {'is' if len(read) == 1 else 'are'} not read a second time." if read else f"{again}.")
    if FAILED in unread:
        texts.append(_FAILS_AGAIN)
    return {"read": [row.game_id for row in read], "text": " ".join(texts),
            "missing": [{"map_game_id": row.game_id, "official_map": row.official_map, "place": row.place,
                         "rounds_shown": row.rounds_shown} for row in missing]}


def maps_read(analysis: Mapping[str, Any]) -> set[int]:
    """The Map Games that this analysis has, without those that it says it lacks something of."""

    lacking = {row["map_game_id"] for row in (analysis.get("stopped") or {}).get("missing", ())}
    return {int(game_id) for game_id in analysis.get("baselines") or ()} - lacking


def now(stopped: Mapping[str, Any], published: Mapping[str, Any], *, later: bool) -> dict[str, Any]:
    """What an analysis says about the maps it lacks, once the published one of the same report has all of them."""

    if not maps_read(published).issuperset(row["map_game_id"] for row in stopped["missing"]):
        return dict(stopped)
    return {**stopped, "text": f"{_ADVICE.sub('', stopped['text'])} {'A later' if later else 'Another'} run of this recording "
                               "read the rest, and the report has it."}


def kept(error: str, published: Mapping[str, Any], without_kills: Iterable[int] = (), *, older: bool = False) -> str:
    """The error of a run that stopped while the report kept an earlier result, in words that fit that report.

    published is the result in the report now, and without_kills are its maps whose kills are still to be read. older means
    that an older version of the app read some of it."""

    texts = _ADVICE.sub("", error.removesuffix(KEPT).rstrip()).split(". ")
    said, stopped_at = [], []
    for text in texts:
        maps, was_not_read, reason = text.rstrip(".").partition(" not read, because ")
        if not was_not_read:
            continue  # What this run read is in the report in any case.
        maps = maps.removesuffix(" was").removesuffix(" were")
        stopped_at += _PART.findall(maps)
        said.append(f"This run did not read {maps[0].lower()}{maps[1:]}, because {reason}." if maps.startswith("The kills of ")
                    else f"This run stopped at {maps}, because {reason}.")
    text = " ".join(["The report kept the earlier result, because it has more of this recording.", *said])
    if not published:
        return text
    rounds = [row["context"] for row in published.get("machine_read_rounds") or ()]
    kills = {int(game_id) for game_id in without_kills}
    fails_again = f" {_FAILS_AGAIN}" if FAILED in error else ""
    lacking = [f"{'the kills of ' if row['rounds_shown'] else ''}{row['official_map']} ({row['place']})"
               for row in (published.get("stopped") or {}).get("missing", ())]
    lacking += dict.fromkeys(f"the kills of {row['official_map']}" for row in rounds if int(row["map_game_id"]) in kills)
    if lacking:
        again = "Free some disk space and run" if DISK in error else "Run"
        them = "them" if len(lacking) > 1 or lacking[0].startswith("the kills of ") else "it"
        return f"{text} The report still lacks {_listed(lacking)}. {again} the recording again to read {them}.{fails_again}"
    names = list(dict.fromkeys(stopped_at))
    if not names or not {row["official_map"] for row in rounds}.issuperset(names):
        return f"{text} Run the recording again.{fails_again}"
    again = " Run the recording again only to have this newer version of the app read it." if older else ""
    return f"{text} Nothing is left to do, because the report has {_listed(names)}.{again}"


def has_less(new: Mapping[str, Any], earlier: Mapping[str, Any]) -> bool:
    """Whether the earlier analysis has more of any map than the new one."""

    now = _amounts(new)
    return any(amount > now.get(game_id, 0) for game_id, amount in _amounts(earlier).items())


def left_out(analyses: Iterable[Mapping[str, Any] | None]) -> set[int]:
    """The Map Games that these analyses name as not read at all."""

    return {row["map_game_id"] for analysis in analyses for row in ((analysis or {}).get("stopped") or {}).get("missing", ())
            if not row["rounds_shown"]}


def results_missing(names: Sequence[str]) -> str:
    """What to say about recordings whose saved results are not where the app keeps them."""

    return f"The saved results of {_listed(names)} are missing from the app's data folder. They show again once the missing files are back."


def not_in_report(analysis: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """What an analysis says about maps that its recording shows and that it does not have, besides those of a stopped run:
    first the maps that were not read, then those that belong to another event. A map of two other teams is neither."""

    texts = [text for text in analysis.get("unknowns") or () if isinstance(text, str)]
    elsewhere = [text for text in texts if _ELSEWHERE.match(text)]
    return [text for text in texts if _UNREAD.match(text) and text not in elsewhere], elsewhere


def still_missing(texts: Iterable[str], published: Mapping[str, Any]) -> list[str]:
    """Those of these texts whose part of the recording the published analysis lacks as well."""

    places = {place for rows in not_in_report(published) for text in rows for place in _PLACE.findall(text)}
    return [text for text in texts if not places.isdisjoint(_PLACE.findall(text))]


def why_no_rounds(analysis: Mapping[str, Any]) -> str | None:
    """Why this finished analysis has no round at all, or None when it has one."""

    if analysis.get("rounds") or analysis.get("machine_read_rounds"):
        return None
    texts = [text for text in analysis.get("unknowns") or () if isinstance(text, str) and "no rounds" in text.casefold()]
    # An older version can have saved no reason. Any other notice is about something else.
    return next(iter([*texts, *(text for rows in not_in_report(analysis) for text in rows)]),
                "The app saved no reason for this. Run the recording again to get one.")


def _amounts(analysis: Mapping[str, Any]) -> dict[int, int]:
    """How much an analysis has of each map: 2 with its kills, 1 without."""

    amounts = {int(game_id): 1 for game_id in analysis.get("baselines") or ()}
    amounts.update({int(row["context"]["map_game_id"]): 2 for name in ("rounds", "machine_read_rounds")
                    for row in analysis.get(name) or () if row.get("observations")})
    amounts.update(dict.fromkeys((analysis.get("stopped") or {}).get("read", ()), 2))
    return amounts


def _listed(names: Sequence[str]) -> str:
    return " and ".join(filter(None, [", ".join(names[:-1]), *names[-1:]]))


def text_recognition_failed(notices: Iterable[Any]) -> bool:
    return any(row.kind is NoticeKind.TEXT_FAILED for row in notices)
