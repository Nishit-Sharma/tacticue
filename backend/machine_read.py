"""The part of a report that lists the Rounds the app read itself and nobody has reviewed.

It is made from each recording's published result every time a report is opened, so a report rebuilt after a
correction has it too, and no saved copy of it can go out of date.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Callable, Iterable, Mapping, Sequence

from sqlalchemy import select

from wayfinder.corrections import effective_replacement
from wayfinder.domain import Artifact, GroundTruthCorrection, MapGame, Source, SourceEvidence, SourcePublication
from wayfinder.extraction.vision import NO_KILLS, NOT_LOOKED_AT, clock_text
from wayfinder.recorded_context import RecordedContext
from wayfinder.review import _published_analysis, report_scope_games
from wayfinder.reviewed_manifest import NO_COMPANION
from wayfinder.scoreboard_rounds import KILLS_MISSING

_ROLES = ("target_team", "opponent")
Score = Mapping[str, int] | None


def machine_read_report(
    session: Any,
    context: RecordedContext,
    *,
    target_team: str,
    meta_window_id: str,
    reviewed_game_ids: Iterable[int],
    intact: Callable[[set[str]], set[str]],
    recording_name: Callable[[Any], str],
) -> tuple[dict[str, list[Any]], set[str]]:
    """Return the part itself, and the reasons it took over from the report's own list.

    intact is asked for the clips that still match their recorded hash.
    """
    games = {game.id: game for game in report_scope_games(session, target_team, meta_window_id)}
    reviewed_ids = set(reviewed_game_ids)
    reviewed_maps = {key for game_id in reviewed_ids if (key := _map_key(session.get(MapGame, game_id)))}
    rounds: list[dict[str, Any]] = []
    unknowns: list[str] = []
    recordings: list[str] = []
    same_name: Counter[str] = Counter()
    official: list[dict[str, Any]] = []
    compared = False
    moved: set[str] = set()
    for publication in session.scalars(select(SourcePublication).where(
            SourcePublication.target_team == target_team.casefold(),
            SourcePublication.meta_window_id == meta_window_id).order_by(SourcePublication.id)):
        analysis = _published_analysis(session, publication)
        if analysis is None or not isinstance(analysis.get("machine_read_rounds"), list):
            continue
        reasons = [text for text in analysis.get("unknowns", []) if text != NO_COMPANION]
        moved.update(reasons)
        compared = compared or bool(analysis.get("official_record"))
        records = {str(row["map_game_id"]): row for row in analysis.get("official_record", ())}
        earlier = len(rounds)
        by_game: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for row in analysis["machine_read_rounds"]:
            by_game[int(row["context"]["map_game_id"])].append(row)
        names = Counter(rows[0]["context"]["official_map"] for rows in by_game.values())
        teams_of = {game_id: _teams(session, context, game, target_team) for game_id in by_game
                    if (game := games.get(game_id)) and game.series.segment.source_id == publication.source_id}
        shown_names = Counter(teams["official_map"] for teams in teams_of.values())
        for game_id, teams in teams_of.items():
            game, rows = games[game_id], by_game[game_id]
            read_map, shown_map = rows[0]["context"]["official_map"], teams["official_map"]
            recording = recording_name(game.series.segment.source)
            # A reason names its map in words, and with its place where the recording shows two maps with that name.
            name = read_map if names[read_map] == 1 else f"{read_map} {map_place(rows)}"
            own = [text for text in reasons if text.startswith((f"{name} ", f"{name}: "))]
            reasons = [text for text in reasons if text not in own]
            own = [read_map + text.removeprefix(name) for text in own]
            label = shown_map if shown_names[shown_map] == 1 else f"{shown_map} in {recording} {map_place(rows)}"
            if game_id in reviewed_ids or _map_key(game) in reviewed_maps:
                unknowns.append(f"{shown_map}: the app also read this map from {recording}. Those rounds are not shown, "
                                "because a person has reviewed this map.")
                continue
            if teams["changed"]:
                unknowns.append(f"{shown_map}: the rounds the app read are not shown, because a person changed which "
                                "teams play on this map.")
                continue
            if record := records.get(str(game_id)):
                if teams["corrected"]:
                    unknowns.append(f"{shown_map}: the comparison with the official record is not shown, because a person "
                                    "corrected this map.")
                else:
                    official.append({
                        "map_game_id": str(game_id), "official_map": record["official_map"], "recording": recording,
                        "teams": record["teams"], "event": record["event"], "date": record["date"],
                        "complete": len(record["agreed"]) == record["rounds"], "text": _agreement(record),
                    })
            shown, gaps = _map_rounds(session, game, rows, own, teams, label, recording, intact)
            rounds.extend(shown)
            unknowns.extend(gaps)
        unknowns.extend(reasons)
        new = unknowns[len(recordings):]
        recordings.extend([recording_name(session.get(Source, publication.source_id))] * len(new))
        read = dict.fromkeys((row["map_game_id"], row["official_map"]) for row in rounds[earlier:])
        same_name.update(name for _game, name in read)
        same_name.update({name for text in new if (name := _without_kills(text))} - {name for _game, name in read})
    # Maps with one name need the recording, so that no map takes the reason of another.
    unknowns = [text.replace(":", f" in {recording}:", 1) if same_name[_without_kills(text)] > 1 else text
                for text, recording in zip(unknowns, recordings)]
    part: dict[str, Any] = {"rounds": rounds, "unknowns": list(dict.fromkeys(unknowns))}
    if compared:
        part["official_record"] = official
    return part, moved


def map_place(rows: Sequence[Mapping[str, Any]]) -> str:
    """Where the Rounds of one map are in the recording. It tells maps with one name apart."""
    return f"from {clock_text(rows[0]['start_ms'])} to {clock_text(rows[-1]['end_ms'])}"


def _without_kills(text: str) -> str:
    """The map that this text gives as one without any kills, or nothing."""
    name, found, _cause = text.partition(f": {NO_KILLS}")
    return name if found else ""


def _agreement(record: Mapping[str, Any]) -> str:
    """How well the app's readings of one map match its official record, in plain words."""

    parts = [f"{len(record['agreed'])} of {record['rounds']} rounds match the official record."]
    if record["differ"]:
        parts.append(f"{_rounds(record['differ'])} {'differs' if len(record['differ']) == 1 else 'differ'}.")
    if record["filled"]:
        parts.append(f"{_rounds(record['filled'])}: the recording does not show the winner, so it is from the official record.")
    if record["partly_read"]:
        parts.append(f"{_rounds(record['partly_read'])}: part of the play is hidden, so not every kill was read.")
    if record["not_read"]:
        parts.append(f"{_rounds(record['not_read'])}: not read from this recording.")
    if not record["kills_compared"]:
        parts.append("Kills were not compared.")
    if record["chosen_by"] == "person":
        parts.append("A person chose this match.")
    return " ".join(parts)


def _rounds(numbers: Sequence[int]) -> str:
    runs: list[list[int]] = []
    for number in numbers:
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    parts = [text for run in runs for text in (map(str, run) if len(run) < 3 else [f"{run[0]} to {run[-1]}"])]
    if len(numbers) == 1:
        return f"Round {parts[0]}"
    return "Rounds " + " and ".join(filter(None, [", ".join(parts[:-1]), parts[-1]]))


def name_scores(rows: Sequence[Mapping[str, Any]], target_key: str) -> list[tuple[Score, Score]]:
    """Say which team has which number in each Round's saved scores, or None when that is not proven.

    Scores are saved in the scoreboard's order, left then right. The winner's number goes up by one, so a Round with
    both scores and a winner proves the order. Another Round takes it over only when every proof on the map agrees.
    """
    proofs = [_target_place(row, target_key) for row in rows]
    agreed = {place for place in proofs if place is not None}
    result = []
    for row, proof in zip(rows, proofs):
        place = proof if proof is not None else next(iter(agreed)) if len(agreed) == 1 else None
        result.append((_named(row["score_before"], place), _named(row["score_after"], place)))
    return result


def _target_place(row: Mapping[str, Any], target_key: str) -> int | None:
    before, after, winner = row["score_before"], row["score_after"], row["winner"]
    if before is None or after is None or winner is None:
        return None
    step = (after[0] - before[0], after[1] - before[1])
    if step not in ((1, 0), (0, 1)):
        return None
    winner_place = step.index(1)
    return winner_place if winner.casefold() == target_key.casefold() else 1 - winner_place


def _named(score: Sequence[int] | None, target_place: int | None) -> Score:
    if score is None or (target_place is None and score[0] != score[1]):
        return None
    place = target_place or 0
    return {"target_team": score[place], "opponent": score[1 - place]}


def _map_key(game: MapGame | None) -> tuple[str, int] | None:
    """The same map in any recording of its series."""
    return (game.series.external_id, game.ordinal) if game is not None and game.series.external_id else None


def opponent_name(context: RecordedContext, game: MapGame, target_key: str) -> str:
    """The other team's full name when the match is known, or else what was read."""

    recorded = next((row.teams for row in context.metadata.series if row.key == game.series.external_id), ())
    others = [team for team in recorded if team.casefold() != target_key]
    return context.team_name(others[0]) if len(recorded) == 2 and len(others) == 1 else game.series.opponent


def _teams(session: Any, context: RecordedContext, game: MapGame, target_team: str) -> dict[str, Any]:
    corrected = effective_replacement(
        session.scalars(select(GroundTruthCorrection).where(GroundTruthCorrection.map_game_id == game.id)),
        target_type="map_games", target_id=game.id)
    key = lambda name: (context.metadata.resolve_team(name) or name).casefold()
    target_key = key(target_team)
    recorded = next((row.teams for row in context.metadata.series if row.key == game.series.external_id), ())
    return {
        "key": target_key,
        "target_team": context.team_name(target_key) if target_key in recorded else target_team,
        "opponent": corrected.get("opponent", opponent_name(context, game, target_key)),
        "official_map": corrected.get("official_map", game.official_map),
        # With the target team itself named as the opponent, nothing says whose rounds and kills these are.
        "corrected": not corrected.keys().isdisjoint({"opponent", "official_map"}),
        "changed": "opponent" in corrected and key(corrected["opponent"]) == target_key,
    }


def _map_rounds(
    session: Any, game: MapGame, rows: list[Mapping[str, Any]], reasons: list[str], teams: Mapping[str, Any],
    label: str, recording: str, intact: Callable[[set[str]], set[str]],
) -> tuple[list[dict[str, Any]], list[str]]:
    kills = [_kills(row) for row in rows]
    clips = {sha for found in kills for kill in found for sha in kill["evidence_ids"]}
    unchanged = intact(clips)
    bounds: dict[str, list[tuple[int, int]]] = defaultdict(list)
    source = game.series.segment.source
    for sha, start_ms, end_ms in session.execute(
            select(Artifact.sha256, SourceEvidence.start_ms, SourceEvidence.end_ms)
            .join(SourceEvidence, SourceEvidence.artifact_id == Artifact.id)
            .where(SourceEvidence.source_id == source.id, SourceEvidence.source_sha256 == source.content_sha256)):
        bounds[sha].append((start_ms, end_ms))
    read_map, shown_map = rows[0]["context"]["official_map"], teams["official_map"]
    shown, unknowns = [], []
    # When the killfeed of the whole map was not looked at, a round that says "may be missing" sounds as if the rest was.
    unread = any(text.startswith(f"{read_map}: {NOT_LOOKED_AT}") for text in reasons)
    for row, found, (before, after) in zip(rows, kills, name_scores(rows, teams["key"])):
        number = row["number"]
        prefix = f"{read_map} round {number}: "
        official = None if teams["corrected"] else row.get("official")
        filled = official and official["winner"]
        messages = [gap["message"] for gap in row["critical_ambiguities"]]
        messages += [text.removeprefix(prefix) for text in reasons if text.startswith(prefix)]
        if filled:
            answered = {gap["message"] for gap in row["critical_ambiguities"] if gap["code"] == "winner_not_shown"}
            messages = [text for text in messages if text not in answered]
        if unread:
            messages = [text.replace(f" {KILLS_MISSING}", "") for text in messages]
        reasons = [text for text in reasons if not text.startswith(prefix)]
        for kill in found:
            covering = [span for sha in kill["evidence_ids"] if sha in unchanged for span in bounds[sha]
                        if span[0] <= kill["timestamp_ms"] < span[1]]
            kill["clip_start_ms"] = max(covering)[0] if covering else None
        if any(kill["clip_start_ms"] is None or not unchanged.issuperset(kill["evidence_ids"]) for kill in found):
            unknowns.append(f"{label} round {number} is not shown, because the clip of a kill in it is missing or "
                            "was changed after it was saved.")
            continue
        unnamed = [f"{score[0]}:{score[1]}" for score, name in (
            (row["score_before"], before), (row["score_after"], after)) if score is not None and name is None]
        if unnamed:
            messages.append(f"The app read the score {' and then '.join(unnamed)} for this round, but not which team "
                            "has which number.")
        winner = row["winner"]
        if filled:
            winner = filled
            messages.append("The recording does not show who won this round. The winner is from the official record.")
        if official and official["unread"]:
            messages.append(f"Not read, because the recording hides part of this round: {', '.join(official['unread'])} in the "
                            "official record.")
        if official and (official["score_before"] or official["score_after"]):
            before = before or _official_score(official["score_before"], teams["key"])
            after = after or _official_score(official["score_after"], teams["key"])
            messages.append("The recording does not show the whole score of this round. What is missing is from the official "
                            "record.")
        shown.append({
            "map_game_id": str(game.id),
            "official_map": shown_map,
            "recording": recording,
            "target_team": teams["target_team"],
            "opponent": teams["opponent"],
            "round_number": number,
            "side": row["side"] if row["side"] in ("attack", "defense") else None,
            "winner": None if winner is None else _ROLES[winner.casefold() != teams["key"]],
            "score_before": before,
            "score_after": after,
            "start_ms": row["start_ms"],
            "live_start_ms": row["live_start_ms"],
            "resolution_ms": row["resolution_ms"],
            "end_ms": row["end_ms"],
            "reviewed": False,
            "kills": found,
            "unknowns": list(dict.fromkeys(messages)),
            "official": official and {
                "differences": official["differences"],
                "used_for": [name for name in ("winner", "score_before", "score_after") if official[name]],
            },
        })
    # What is left is about the whole map, whose name a person may have corrected since.
    return shown, [*unknowns, *(label + text.removeprefix(read_map) for text in reasons)]


def _official_score(score: Mapping[str, int] | None, target_key: str) -> Score:
    return score and {_ROLES[key.casefold() != target_key]: number for key, number in score.items()}


def _kills(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The kills of one Round in order. The killfeed gives other observations too, such as trades, which are not kills."""
    kills = []
    for observation in sorted(row["observations"], key=lambda item: (item["timestamp_ms"], item["id"])):
        if observation["attributes"].get("vision_kind") != "kill":
            continue
        value = observation["attributes"]["vision_value"]
        kills.append({
            "id": observation["id"],
            "timestamp_ms": observation["timestamp_ms"],
            "killer": value.get("killer"),
            "victim": value.get("victim"),
            "killer_team": role if (role := value.get("killer_role")) in _ROLES else None,
            "victim_team": role if (role := value.get("victim_role")) in _ROLES else None,
            "evidence_ids": list(observation["evidence_ids"]),
        })
    return kills
