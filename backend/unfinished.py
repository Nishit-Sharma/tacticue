"""What a run says when it could not read every map of a recording, or saved no rounds at all.

An analysis that lacks something has "stopped": the ids of the maps that were read to their end, the maps that are missing
and one plain text. Without it, every map was read, and older analyses never have it.
"""
from __future__ import annotations

import errno
import re
import subprocess
from collections import Counter
from typing import Any, Collection, Iterable, Mapping, NamedTuple, Sequence

from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.killfeed import TextRecognitionUnavailable
from wayfinder.extraction.vision import NO_KILLS
from wayfinder.notices import NoticeKind

KEPT = "The result of the earlier run was kept, because it has more of this recording."
# How the text of a stopped analysis ends.
_ADVICE = re.compile(r" ?(?:Free some disk space and run|Run) the recording again\b.*$")
# A map with its place, as such a text names it.
_PART = re.compile(r"(?:^The kills of |^|, | and ).+? \(from ([\d:]+) to ([\d:]+)\)")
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


class PublishedMap(NamedTuple):
    official_map: str
    # Where its rounds are in the recording, in whole seconds as a text names them.
    start_s: int
    end_s: int
    kills: bool
    # Without kills: only because of something that another run can get past, or because the app looked and found none.
    read_again: bool
    none_found: bool


class Published(NamedTuple):
    """What these texts need of the result that a report has from one recording."""

    maps: Mapping[int, PublishedMap]
    # The maps that it does not say it lacks something of.
    read: frozenset[int]
    missing: Sequence[Mapping[str, Any]]
    not_in_report: Sequence[str]
    # An older version of the app read some of it.
    older: bool


def published(analysis: Mapping[str, Any], said: Iterable[tuple[int | None, str]], *, older: bool = False) -> Published:
    """said are the notices of the analysis, each with the map it is about."""

    why = {game_id: text for game_id, text in said if NO_KILLS in text}
    missing = (analysis.get("stopped") or {}).get("missing", ())
    rounds: dict[int, list[Mapping[str, Any]]] = {}
    for row in analysis.get("machine_read_rounds") or ():
        rounds.setdefault(int(row["context"]["map_game_id"]), []).append(row)
    has_kill = lambda row: any(fact.get("attributes", {}).get("vision_kind") == "kill" for fact in row.get("observations") or ())
    return Published(
        {game_id: PublishedMap(rows[0]["context"]["official_map"], rows[0]["start_ms"] // 1_000, rows[-1]["end_ms"] // 1_000,
                               any(map(has_kill, rows)), " Run it again." in why.get(game_id, ""),
                               "although the app looked at it" in why.get(game_id, "")) for game_id, rows in rounds.items()},
        frozenset({int(game_id) for game_id in analysis.get("baselines") or ()} - {row["map_game_id"] for row in missing}),
        tuple(missing), tuple(text for texts in not_in_report(analysis) for text in texts), older)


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


def now(stopped: Mapping[str, Any], report: Published, kills_to_read: Collection[int] = (), *, later: bool) -> dict[str, Any]:
    """What an analysis says about the maps it lacks, once the published one of the same report has read all of them.

    kills_to_read are the maps of the report whose kills wait for the next run."""

    missing = {row["map_game_id"]: row for row in stopped["missing"]}
    found = {game_id: report.maps.get(game_id) for game_id in missing}
    without = [game_id for game_id, row in found.items() if row is None or not row.kills]
    if not report.read.issuperset(missing) or any(
            game_id in kills_to_read or found[game_id] and found[game_id].read_again for game_id in without):
        return dict(stopped)
    run = "A later run" if later else "Another run"
    if without:
        names = _listed([_name(report, found[game_id]) if found[game_id] else missing[game_id]["official_map"] for game_id in without])
        what = "the video" if len(without) == len(missing) and all(row["rounds_shown"] for row in missing.values()) else "the rest"
        said = (f"{run} read {what}, but found no kills of {names}." if all(found[game_id] and found[game_id].none_found for game_id in without)
                else f"{run} read {what}, but the app read no kills of {names}. Another run may not find them either.")
    else:
        said = f"{run} of this recording read the rest, and the report has it."
    return {**stopped, "text": f"{_ADVICE.sub('', stopped['text'])} {said}"}


def kept(error: str, report: Published | None, kills_to_read: Collection[int] = (), *, lost: str = "") -> str:
    """The error of a run that stopped while the report kept an earlier result, in words that fit that report.

    report is the result in it now, or None when nobody knows which one that is. kills_to_read are its maps whose kills wait
    for the next run. lost says why the app cannot open that result."""

    texts = _ADVICE.sub("", error.removesuffix(KEPT).rstrip()).split(". ")
    said, stopped_at = [], []
    for text in texts:
        maps, was_not_read, reason = text.rstrip(".").partition(" not read, because ")
        if not was_not_read:
            continue  # What this run read is in the report in any case.
        maps = maps.removesuffix(" was").removesuffix(" were")
        stopped_at += [tuple(map(_seconds, place)) for place in _PART.findall(maps)]
        said.append(f"This run did not read {maps[0].lower()}{maps[1:]}, because {reason}." if maps.startswith("The kills of ")
                    else f"This run stopped at {maps}, because {reason}.")
    if lost:
        return " ".join([*said, lost])
    text = " ".join(["The report kept the earlier result, because it has more of this recording.", *said])
    if report is None:
        return text
    name = lambda row: _name(report, row)
    fails_again = f" {_FAILS_AGAIN}" if FAILED in error else ""
    named = {row["map_game_id"] for row in report.missing}
    lacking = [f"{'the kills of ' if row['rounds_shown'] else ''}{row['official_map']} ({row['place']})" for row in report.missing]
    lacking += [f"the kills of {name(row)}" for game_id, row in report.maps.items() if game_id not in named
                and (game_id in kills_to_read or not row.kills and row.read_again)]
    if lacking:
        again = "Free some disk space and run" if DISK in error else "Run"
        them = "them" if len(lacking) > 1 or lacking[0].startswith("the kills of ") else "it"
        return f"{text} The report still lacks {_listed(lacking)}. {again} the recording again to read {them}.{fails_again}"
    # A map is known by its part of the recording. Its name can have changed since, and two maps can have the same one.
    found = [next((row for row in report.maps.values() if row.start_s < until and since < row.end_s), None)
             for since, until in stopped_at]
    if not found or None in found:
        return f"{text} Run the recording again.{fails_again}"
    has = f"he report has {_listed(list(dict.fromkeys(map(name, found))))}"
    again = " Run the recording again only to have this newer version of the app read it." if report.older else ""
    if without := [name(row) for row in report.maps.values() if not row.kills]:
        return f"{text} T{has}, but the app read no kills of {_listed(without)}. Another run may not find them either.{again}"
    return f"{text} Nothing is left to do, because t{has}.{again}"


def _name(report: Published, shown: PublishedMap) -> str:
    """The name of a map in the report, with its place where another one there has the same name."""

    alone = sum(row.official_map == shown.official_map for row in report.maps.values()) == 1
    return shown.official_map if alone else f"{shown.official_map} (from {_clock(shown.start_s)} to {_clock(shown.end_s)})"


def _seconds(clock: str) -> int:
    hours, minutes, seconds = map(int, clock.split(":"))
    return 3_600 * hours + 60 * minutes + seconds


def _clock(seconds: int) -> str:
    return f"{seconds // 3_600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def has_less(new: Mapping[str, Any], earlier: Mapping[str, Any]) -> bool:
    """Whether the earlier analysis has more of any map than the new one."""

    now = _amounts(new)
    return any(amount > now.get(game_id, 0) for game_id, amount in _amounts(earlier).items())


def left_out(analyses: Iterable[Mapping[str, Any] | None]) -> set[int]:
    """The Map Games that these analyses name as not read at all."""

    return {row["map_game_id"] for analysis in analyses for row in ((analysis or {}).get("stopped") or {}).get("missing", ())
            if not row["rounds_shown"]}


_COPY = " Until then, the report shows an earlier saved copy."


def results_missing(names: Sequence[str], *, copy_shown: bool = False, can_run: bool = False) -> str:
    """What to say about recordings whose saved results are not where the app keeps them. can_run: all of them can be read again."""

    return (f"The saved results of {_listed(names)} are missing from the app's data folder. They show again once the missing files are back."
            + f" Running {'the recording' if len(names) == 1 else 'these recordings'} again can also bring them back." * can_run
            + _COPY * copy_shown)


# What a run says when the facts that a recording was first saved with are gone and are not the ones it has now.
FACTS_GONE = ("The facts that this recording was first saved with are missing from the app's data folder, and the app cannot make "
              "them again. Put the missing files back, or the reviewed file as it was when the recording was first added. "
              "Nothing was changed.")


# The same when a person's corrections need files that did not come out the same, such as clips from another version of ffmpeg.
CORRECTED_GONE = ("Files that the corrections of this recording were made on are missing from the app's data folder, and this run "
                  "could not make the same ones again. The corrections are still saved. Put the missing files back.")


def result_damaged(name: str, *, copy_shown: bool = False) -> str:
    """The same of a recording whose saved result is there, but was changed since."""

    return f"The saved result of {name} is damaged. Run the recording again." + _COPY * copy_shown


def report_not_made(*, copy_shown: bool) -> str:
    """What a report says when something went wrong while it was put together, whatever it was."""

    return "The app could not make this report from its recordings, " + (
        "so this is an earlier saved copy." if copy_shown else "and it has no earlier saved copy that it can show.")


def not_in_the_copy(official_maps: Sequence[str] = ()) -> str:
    """The same about a recording that is not in that copy, or about these maps of one that is."""

    names = list(dict.fromkeys(official_maps))
    return (f"{_listed(names)} {'is' if len(names) == 1 else 'are'} not" if names else "Not") + (
        " in the report now, because the app could not make the report from its recordings.")


# At the end of what a run says, when the report does not have what the app kept or read since.
LEFT_OUT = "This recording is left out of the report, so nothing there counts it."
HELD_BACK = "The report cannot show {maps} now. It says why under Recordings."


def without_the_report(stopped: Mapping[str, Any], why: str) -> dict[str, Any]:
    """What now() says, when the report does not show the maps that another run read."""

    text = stopped["text"].replace(" read the rest, and the report has it.", " read the rest.")
    return {**stopped, "text": f"{text} {why}"}


# In place of the first sentence of kept(), when the report cannot show the result that it kept.
GONE = ("The earlier result, which has more of this recording, is missing from the app's data folder. It shows again once the "
        "missing files are back.")
UNREADABLE = "The earlier result has more of this recording, but its file is damaged."


def only_starts(text: str) -> bool:
    """Whether a notice is about a map that only starts in its recording. Another recording can have that map."""

    return "Another map starts in this recording, from " in text


def not_in_report(analysis: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """What an analysis says about maps that its recording shows and that it does not have, besides those of a stopped run:
    first the maps that were not read, then those that belong to another event. A map of two other teams is neither."""

    texts = [text for text in analysis.get("unknowns") or () if isinstance(text, str)]
    elsewhere = [text for text in texts if _ELSEWHERE.match(text)]
    return [text for text in texts if _UNREAD.match(text) and text not in elsewhere], elsewhere


def still_missing(texts: Iterable[str], report: Published) -> list[str]:
    """What the published result says now about the parts of the recording that these texts are about, if it says anything."""

    places = {place for text in texts for place in _PLACE.findall(text)}
    return [text for text in report.not_in_report if not places.isdisjoint(_PLACE.findall(text))]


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
