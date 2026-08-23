from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from .analysis.aggregate import AnalysisObservation, RoundContext
from .analysis.veto import VetoForecast, VetoRules, forecast_veto
from .competitive import TeamMapProfile
from .extraction.broadcast_signals import BroadcastSample
from .extraction.contract import ContractError
from .extraction.hud import HUDSignal
from .indexer import IndexSample, MetadataCatalog, SeriesMetadata
from .rounds import RoundSignal


MANIFEST_VERSION = "1.0"
MAX_MANIFEST_BYTES = 10 * 1024 * 1024


def companion_path(source: str | Path) -> Path:
    return Path(f"{Path(source).expanduser().resolve()}.wayfinder.json")


def load_companion(source: str | Path, source_sha256: str) -> dict[str, Any] | None:
    path = companion_path(source)
    if not path.is_file():
        return None
    if path.stat().st_size > MAX_MANIFEST_BYTES:
        raise ContractError("reviewed companion manifest is larger than 10 MiB")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError("reviewed companion manifest is not valid JSON") from error
    if not isinstance(payload, dict):
        raise ContractError("reviewed companion manifest must be an object")
    if payload.get("contract_version") != MANIFEST_VERSION:
        raise ContractError("unsupported reviewed companion manifest contract")
    if payload.get("review_status") != "reviewed":
        raise ContractError("companion signals must be explicitly human reviewed")
    if payload.get("source_sha256") != source_sha256:
        raise ContractError("companion manifest does not match the ingested source")
    end_ms = payload.get("end_ms")
    if isinstance(end_ms, bool) or not isinstance(end_ms, int) or end_ms < 1:
        raise ContractError("companion end_ms must be a positive integer")
    samples = payload.get("index_samples", [])
    signals = payload.get("round_signals", [])
    observations = payload.get("observations", [])
    if not all(isinstance(rows, list) for rows in (samples, signals, observations)):
        raise ContractError("companion signal collections must be arrays")
    if len(samples) > 100_000 or len(signals) > 100_000 or len(observations) > 100_000:
        raise ContractError("companion signal collection is too large")
    # Parse every trust-boundary record now, before any stage can persist it.
    metadata_catalog(payload, str(payload.get("target_team", "")))
    index_samples(payload)
    round_signals(payload)
    return payload


def unavailable_manifest(*, source_sha256: str, reason: str) -> dict[str, Any]:
    return {
        "contract_version": MANIFEST_VERSION,
        "review_status": "unavailable",
        "source_sha256": source_sha256,
        "end_ms": 1,
        "index_samples": [],
        "round_signals": [],
        "observations": [],
        "unknowns": [reason],
    }


def metadata_catalog(payload: Mapping[str, Any], target_team: str) -> MetadataCatalog:
    metadata = payload.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise ContractError("companion metadata must be an object")
    raw_aliases = metadata.get("aliases", {})
    raw_series = metadata.get("series", [])
    if not isinstance(raw_aliases, Mapping) or not isinstance(raw_series, list):
        raise ContractError("companion metadata aliases/series have invalid types")
    aliases: dict[str, tuple[str, ...]] = {}
    for alias, values in raw_aliases.items():
        if not isinstance(alias, str) or not isinstance(values, list):
            raise ContractError("companion aliases must map strings to arrays")
        rows = tuple(str(value).strip() for value in values)
        if not alias.strip() or not rows or any(not row for row in rows):
            raise ContractError("companion aliases cannot be empty")
        aliases[_identity(alias)] = rows
    target = target_team.strip()
    if target:
        target_key = _identity(target)
        aliases.setdefault(target_key, (target_key,))
    series = []
    for row in raw_series:
        if not isinstance(row, Mapping):
            raise ContractError("companion series rows must be objects")
        teams = row.get("teams")
        maps = row.get("maps")
        if not isinstance(teams, list) or not isinstance(maps, list):
            raise ContractError("companion series teams/maps must be arrays")
        series.append(
            SeriesMetadata(
                key=str(row.get("key", "")).strip(),
                teams=tuple(str(value).strip() for value in teams),
                maps=tuple(str(value).strip() for value in maps),
            )
        )
    if any(not row.key or any(not value for value in row.teams + row.maps) for row in series):
        raise ContractError("companion series identity cannot be empty")
    return MetadataCatalog(aliases=aliases, series=tuple(series))


def index_samples(payload: Mapping[str, Any]) -> tuple[IndexSample, ...]:
    rows = []
    for value in payload.get("index_samples", []):
        if not isinstance(value, Mapping):
            raise ContractError("companion index samples must be objects")
        timestamp_ms = value.get("timestamp_ms")
        hud_value = value.get("hud")
        if not isinstance(hud_value, Mapping):
            hud_value = {}
        hud = HUDSignal(
            timestamp_ms=timestamp_ms,
            overlay_present=hud_value.get("overlay_present"),
            overlay_layout=hud_value.get("overlay_layout"),
            left_score=hud_value.get("left_score"),
            right_score=hud_value.get("right_score"),
            timer_seconds=hud_value.get("timer_seconds"),
            timer_mode=hud_value.get("timer_mode"),
            left_team_name=hud_value.get("left_team_name"),
            right_team_name=hud_value.get("right_team_name"),
            left_team_color=hud_value.get("left_team_color"),
            right_team_color=hud_value.get("right_team_color"),
            slate=hud_value.get("slate"),
            confidence=float(hud_value.get("confidence", value.get("confidence", 0.0))),
            evidence=_strings(hud_value.get("evidence", []), "HUD evidence"),
            conflicts=_strings(hud_value.get("conflicts", []), "HUD conflicts"),
        )
        broadcast = BroadcastSample(
            timestamp_ms=timestamp_ms,
            hud=hud,
            observer_feed=value.get("observer_feed"),
            replay_bug=value.get("replay_bug"),
            wipe_transition=value.get("wipe_transition"),
            pause_slate=value.get("pause_slate"),
            desk_layout=value.get("desk_layout"),
            halftime_slate=value.get("halftime_slate"),
            post_map_slate=value.get("post_map_slate"),
            map_or_agent_select_slate=value.get("map_or_agent_select_slate"),
            confidence=float(value.get("confidence", 0.0)),
            evidence=_strings(value.get("evidence", []), "broadcast evidence"),
            conflicts=_strings(value.get("conflicts", []), "broadcast conflicts"),
        )
        rows.append(
            IndexSample(
                broadcast,
                official_map=_optional_text(value.get("official_map")),
                identity_confidence=(
                    float(value["identity_confidence"])
                    if value.get("identity_confidence") is not None
                    else None
                ),
            )
        )
    timestamps = [row.timestamp_ms for row in rows]
    if timestamps != sorted(timestamps) or len(timestamps) != len(set(timestamps)):
        raise ContractError("companion index samples must be uniquely timestamped and ordered")
    return tuple(rows)


def round_signals(payload: Mapping[str, Any]) -> tuple[RoundSignal, ...]:
    rows = []
    for value in payload.get("round_signals", []):
        if not isinstance(value, Mapping):
            raise ContractError("companion round signals must be objects")
        if value.get("reviewed") is not True:
            raise ContractError("companion Round signals must be explicitly reviewed")
        score = value.get("score")
        rows.append(
            RoundSignal(
                timestamp_ms=value.get("timestamp_ms"),
                kind=value.get("kind"),
                source_id=str(value.get("source_id", "")).strip(),
                round_number=value.get("round_number"),
                score=tuple(score) if isinstance(score, list) else score,
                side=value.get("side"),
                winner=_optional_text(value.get("winner")),
                spike_state=value.get("spike_state"),
                confidence=float(value.get("confidence", 1.0)),
                reviewed=True,
                evidence=_strings(value.get("evidence", []), "Round signal evidence"),
                conflicts=_strings(value.get("conflicts", []), "Round signal conflicts"),
            )
        )
    return tuple(rows)


def reviewed_observations(
    payload: Mapping[str, Any], contexts: Mapping[tuple[str, int, int], RoundContext]
) -> tuple[AnalysisObservation, ...]:
    rows = []
    for value in payload.get("observations", []):
        if not isinstance(value, Mapping) or value.get("reviewed") is not True:
            raise ContractError("companion observations must be explicitly reviewed objects")
        key = (
            str(value.get("series_key", "")),
            int(value.get("ordinal", 0)),
            int(value.get("round_number", 0)),
        )
        context = contexts.get(key)
        if context is None:
            raise ContractError("companion observation does not match canonical Round truth")
        timestamp_ms = value.get("timestamp_ms")
        evidence = _strings(value.get("evidence_ids", []), "Observation evidence")
        if not evidence:
            raise ContractError("companion observations require evidence identifiers")
        rows.append(
            AnalysisObservation(
                id=str(value.get("id", "")).strip(),
                context=context,
                timestamp_ms=timestamp_ms,
                kind=str(value.get("kind", "")).strip(),
                value=str(value.get("value", "")).strip(),
                evidence_ids=evidence,
                location=_optional_text(value.get("location")),
                player=_optional_text(value.get("player")),
                team_role=str(value.get("team_role", "target_team")),
                attributes=(
                    dict(value.get("attributes", {}))
                    if isinstance(value.get("attributes", {}), Mapping)
                    else {}
                ),
                reviewed=True,
            )
        )
    return tuple(rows)


def validate_observation_windows(
    payload: Mapping[str, Any],
    windows: Mapping[tuple[str, int, int], tuple[tuple[int, int], ...]],
) -> None:
    seen = set()
    for value in payload.get("observations", []):
        if not isinstance(value, Mapping) or value.get("reviewed") is not True:
            raise ContractError("companion observations must be explicitly reviewed objects")
        try:
            key = (
                str(value.get("series_key", "")),
                int(value.get("ordinal", 0)),
                int(value.get("round_number", 0)),
            )
        except (TypeError, ValueError) as error:
            raise ContractError("companion observation Round identity is invalid") from error
        observation_id = str(value.get("id", "")).strip()
        timestamp_ms = value.get("timestamp_ms")
        if not observation_id or observation_id in seen:
            raise ContractError("companion observation identities must be unique and non-empty")
        if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int):
            raise ContractError("companion observation timestamp must be an integer")
        if not any(start <= timestamp_ms < end for start, end in windows.get(key, ())):
            raise ContractError(
                "companion observation is outside live canonical Round evidence"
            )
        seen.add(observation_id)


def reviewed_veto(
    payloads: list[Mapping[str, Any]], *, meta_window_id: str, target_team: str
) -> VetoForecast | None:
    values = [payload.get("veto") for payload in payloads if payload.get("veto")]
    if not values:
        return None
    value = values[0]
    if not isinstance(value, Mapping):
        raise ContractError("companion veto input must be an object")
    if any(other != value for other in values[1:]):
        raise ContractError("companion veto inputs disagree within the batch")
    if value.get("reviewed") is not True:
        raise ContractError("companion veto input must be explicitly reviewed")
    team_a = str(value.get("team_a", "")).strip()
    team_b = str(value.get("team_b", "")).strip()
    if _identity(target_team) not in {_identity(team_a), _identity(team_b)}:
        raise ContractError("companion veto input does not include the Target Team")
    profiles = value.get("profiles", [])
    if not isinstance(profiles, list):
        raise ContractError("companion veto profiles must be an array")
    rows = tuple(
        TeamMapProfile.from_dict({**row, "meta_window_id": meta_window_id})
        for row in profiles
        if isinstance(row, Mapping)
    )
    rules_value = value.get("rules")
    rules = VetoRules.from_dict(rules_value) if isinstance(rules_value, Mapping) else None
    return forecast_veto(
        team_a=team_a,
        team_b=team_b,
        meta_window_id=meta_window_id,
        profiles=rows,
        rules=rules,
        best_of=(None if rules else int(value.get("best_of", 0))),
        map_pool=(() if rules else tuple(value.get("map_pool", []))),
        max_sequences=20,
    )


def manifest_digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _strings(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ContractError(f"{label} must be an array of non-empty strings")
    return tuple(value)


def _optional_text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _identity(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())
