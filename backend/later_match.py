"""Maps that were saved without a match move along: to the match once it is known, or to another report of the same run.

Their rounds are renamed where they are saved, so a report always has them, and the next analysis reads the maps again. Only
a map whose name or team a person corrected keeps its rounds as they are.
"""
from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Iterable, Mapping

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert

from backend.machine_read import has_other_corrections
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import Artifact, GroundTruthCorrection, MapGame, SourcePublication
from wayfinder.indexer import SourceBinding
from wayfinder.official_match import same_part
from wayfinder.recorded_context import RecordedContext
from wayfinder.review import _published_analysis
from wayfinder.round_corrections import change_teams, changes_for
from wayfinder.round_facts import SIDES
from wayfinder.unknown_match import NOT_READ_YET, is_unknown, still_unknown

KEPT_WITHOUT_MATCH = ("a person corrected this map before the app knew its match, so it keeps the rounds that the corrections "
                      "were made on. Its kills were not read, and it is not compared with the official record.")
_MARK = "match_came_later"


def came_later(game: MapGame) -> bool:
    return bool(game.metadata_json.get(_MARK))


def maps_to_move(context: RecordedContext, games: Iterable[MapGame], source_sha256: str,
                 window_id: str) -> tuple[list[MapGame], list[MapGame]]:
    """The maps without a match that go along to the match now known or to this report, and those that stay as they are."""

    moving, staying = [], []
    parts, official = still_unknown(context.several_official(source_sha256)), context.is_official(source_sha256)
    for game in games:
        if not is_unknown(game.series.external_id):
            continue
        binding = _binding(context, source_sha256, game)
        if binding is not None:
            moving += [game] if _other_team(context, binding, game) else []
        elif not official or any(same_part(game.series.segment, row["start_ms"], row["end_ms"]) for row in parts):
            (staying if game.metadata_json.get("meta_window_id") == window_id else moving).append(game)
    return moving, staying


def give_match(session: Any, artifacts: ArtifactStore, context: RecordedContext, games: Iterable[MapGame],
               source_sha256: str, window_id: str) -> list[SourcePublication]:
    """Rename these maps where they are saved. Returns what publishes them in the report of this event."""

    by_report: dict[tuple[str, str], list[MapGame]] = {}
    for game in games:
        by_report.setdefault((game.series.target_team.casefold(), game.metadata_json["meta_window_id"]), []).append(game)
    published = []
    for (team, old_window), own in by_report.items():
        publication = session.scalar(select(SourcePublication).where(
            SourcePublication.source_id == own[0].series.segment.source_id, SourcePublication.target_team == team,
            SourcePublication.meta_window_id == old_window))
        analysis = publication and _published_analysis(session, publication)
        if not analysis and session.scalar(select(GroundTruthCorrection.id).where(
                GroundTruthCorrection.map_game_id.in_([game.id for game in own])).limit(1)):
            raise ValueError("the saved result of a corrected map cannot be read, so its match was not changed")
        turned = {str(game.id) for game in own if analysis and analysis.get("team_questions")
                  and _was_the_wrong_team(session, context, game, analysis, source_sha256)}
        renamed = {str(game.id): _rename(session, context, game, _binding(context, source_sha256, game), window_id, str(game.id) in turned)
                   for game in own}
        # An answer about the scouted team can be wrong or just changed. The match knows better, so its analysis comes first.
        answered = analysis and analysis.get("team_questions") and any(row["matched"] for row in renamed.values())
        if not analysis or answered and not any(map(came_later, own)):
            continue
        payload = {"source_id": publication.source_id, "meta_window_id": window_id,
                   "analysis": _analysis(analysis, renamed, only_these=old_window != window_id)}
        saved = artifacts.put_bytes(json.dumps(payload, sort_keys=True).encode(), "application/json")
        session.execute(insert(Artifact).values(
            sha256=saved.sha256, relative_path=saved.relative_path, size_bytes=saved.size_bytes, media_type=saved.media_type,
        ).on_conflict_do_nothing(index_elements=["sha256"]))
        published.append(SourcePublication(
            source_id=publication.source_id, target_team=team, meta_window_id=window_id, status="complete",
            result_artifact_id=session.scalar(select(Artifact.id).where(Artifact.sha256 == saved.sha256)),
            artifact_root=str(artifacts.root)))
    return published


def _was_the_wrong_team(session: Any, context: RecordedContext, game: MapGame, analysis: Mapping[str, Any], source_sha256: str) -> bool:
    """Whether a person had chosen the wrong team, by who won the official rounds. Then what people corrected turns around."""

    binding = _binding(context, source_sha256, game)
    if binding is None:
        return False
    record = context.official_record(source_sha256, binding.series_key, binding.map_ordinal) or {"team_keys": (), "rounds": ()}
    target = game.series.target_team.casefold()
    won = [record["team_keys"][row["winner"]].casefold() == target for row in record["rounds"]]
    agrees = [(row["winner"].casefold() == target) == won[row["number"] - 1] for row in analysis["machine_read_rounds"]
              if row["context"]["map_game_id"] == str(game.id) and row["winner"] and row["number"] <= len(won)]
    wrong = 2 * sum(agrees) < len(agrees)
    renamed = [row.replacement_json for row in session.scalars(select(GroundTruthCorrection).where(
        GroundTruthCorrection.map_game_id == game.id, GroundTruthCorrection.target_type == "map_games"))]
    if 2 * sum(agrees) == len(agrees) and (renamed or changes_for(session, game.id)) or wrong and any("opponent" in row for row in renamed):
        raise ValueError("The match was not changed, because a person corrected this map and nothing shows for sure which of its teams "
                         "that was about")
    if wrong:
        change_teams(session, game.id)
    return wrong


def _binding(context: RecordedContext, source_sha256: str, game: MapGame) -> SourceBinding | None:
    return context.source_binding(source_sha256) or next((
        row for row in context.source_segments(source_sha256)
        if same_part(game.series.segment, row.start_ms, row.end_ms)), None)


def _other_team(context: RecordedContext, binding: SourceBinding, game: MapGame) -> str | None:
    """The key of the other team in the match, or None when the scouted team does not play in it."""

    teams = next(row.teams for row in context.metadata.series if row.key == binding.series_key)
    others = [team for team in teams if team.casefold() != game.series.target_team.casefold()]
    return others[0] if len(others) == 1 else None


def _rename(session: Any, context: RecordedContext, game: MapGame, binding: SourceBinding | None, window_id: str,
            turned: bool) -> dict[str, Any]:
    """Give one map its report and, with a match, its official names. Returns them, with the team that had no name yet."""

    series, before = game.series, game.series.opponent
    if binding is not None:
        # The saved rounds have the new answer already when it was changed and not published yet.
        rows_turned = turned != bool(game.metadata_json.get("teams_changed"))
        facts, other = context.map_game_context(binding.series_key, binding.map_ordinal), _other_team(context, binding, game)
        series.external_id, series.opponent = binding.series_key, other
        game.ordinal, game.official_map = binding.map_ordinal, facts["official_map"]
        game.metadata_json = {**game.metadata_json, "competitive_context": facts, "identity_evidence": list(binding.evidence), NOT_READ_YET: True,
                              # What people corrected is about the published answer, and the match has settled the team now.
                              "teams_changed": False,
                              **({_MARK: True} if has_other_corrections(session, game.id) else {})}
        for row in game.rounds:
            row.winner = _winner(row.winner, before, other, series.target_team, rows_turned)
            row.metadata_json = {**row.metadata_json, "winner": row.winner, "side": _side(row.metadata_json.get("side"), rows_turned)}
    game.metadata_json = {**game.metadata_json, "meta_window_id": window_id}
    return {"map": game.official_map, "team": series.target_team, "opponent": series.opponent, "before": before, "window": window_id,
            "matched": binding is not None, "turned": turned}


def _winner(winner: str | None, before: str, opponent: str, team: str, turned: bool) -> str | None:
    if not winner:
        return winner
    return opponent if (winner.casefold() == before.casefold()) != turned else team if turned else winner


def _side(side: str | None, turned: bool) -> str | None:
    return next(other for other in SIDES if other != side) if turned and side else side


def _analysis(saved: Mapping[str, Any], renamed: Mapping[str, Mapping[str, Any]], *, only_these: bool) -> dict[str, Any]:
    """The saved analysis with the new names. What it says about a map that has its match now used the old ones, and goes."""

    analysis = deepcopy(dict(saved))
    kept = lambda game_id: not only_these or str(game_id) in renamed
    for row in analysis["machine_read_rounds"]:
        if new := renamed.get(row["context"]["map_game_id"]):
            row["context"].update(meta_window_id=new["window"], official_map=new["map"], opponent=new["opponent"])
            row["winner"] = _winner(row["winner"], new["before"], new["opponent"], new["team"], new["turned"])
            row["side"] = _side(row["side"], new["turned"])
    gone = {text for text, about in analysis["notices"].items() if renamed.get(str(about.get("map_game_id")), {}).get("matched")
            or not kept(about.get("map_game_id"))}
    if all(new["matched"] for new in renamed.values()):  # Why there was no match then is not true any more.
        gone |= {text for text in analysis["unknowns"] if text.startswith("The app did not compare ")}
    return {**{name: value for name, value in analysis.items() if name != "team_questions"},
            "baselines": {game_id: stages for game_id, stages in analysis["baselines"].items() if kept(game_id)},
            "official_record": [row for row in analysis["official_record"] if kept(row["map_game_id"])],
            "machine_read_rounds": [row for row in analysis["machine_read_rounds"] if kept(row["context"]["map_game_id"])],
            "notices": {text: about for text, about in analysis["notices"].items() if text not in gone},
            "unknowns": [text for text in analysis["unknowns"] if text not in gone]}
