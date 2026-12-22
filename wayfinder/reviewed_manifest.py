from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple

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


@dataclass(frozen=True)
class PreparedObservation:
    local_id: str
    round_key: tuple[str, int, int]
    timestamp_ms: int
    kind: str
    value: str
    evidence_ids: tuple[str, ...]
    location: str | None
    player: str | None
    team_role: str
    attributes: Mapping[str, Any]


class ReviewedKill(NamedTuple):
    series_key: str
    ordinal: Any
    round_number: Any
    timestamp_ms: Any
    killer: str | None
    victim: str | None


def reviewed_kill(row: Mapping[str, Any]) -> ReviewedKill | None:
    """Read one ordinary kill from any form a companion may use, or None for other rows.

    The loader checks trimmed values but returns the original row, so comparisons must
    normalize here. A player that is missing, or named differently in two places, is None.
    """

    attributes = row.get("attributes")
    attributes = attributes if isinstance(attributes, Mapping) else {}
    nested = attributes.get("vision_value")
    nested = nested if isinstance(nested, Mapping) else {}
    kind = _name(row.get("kind"))
    if kind != "kill" and (kind != "combat" or _name(attributes.get("vision_kind")) != "kill"):
        return None
    if (_name(attributes.get("cause", nested.get("cause"))) == "spike_detonation"
            and attributes.get("ordinary_kill", nested.get("ordinary_kill")) is False):
        return None

    def player(field: str) -> str | None:
        names = {_name(source[field]) for source in (attributes, nested) if field in source}
        return next(iter(names)) if len(names) == 1 else None

    return ReviewedKill(str(row.get("series_key", "")).strip(), row.get("ordinal"), row.get("round_number"),
                        row.get("timestamp_ms"), player("killer"), player("victim"))


def companion_path(source: str | Path) -> Path:
    return Path(f"{Path(source).expanduser().resolve()}.wayfinder.json")


def load_companion(source: str | Path, source_sha256: str) -> dict[str, Any] | None:
    path = companion_path(source)
    if not path.is_file():
        return None
    return load_companion_file(path, source_sha256)


def load_companion_file(path: str | Path, source_sha256: str) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ContractError("reviewed companion manifest is unavailable")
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
    sampling_interval_ms = payload.get("observation_sampling_interval_ms", 1_000)
    if (
        isinstance(sampling_interval_ms, bool)
        or not isinstance(sampling_interval_ms, int)
        or sampling_interval_ms < 1
    ):
        raise ContractError("companion observation sampling interval must be positive")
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
    observations = prepare_observations(payload)
    reviewed_tactical_coverage(payload, observations)
    _strings(payload.get("unknowns", []), "Companion unknowns")
    return payload


NO_COMPANION = "No reviewed override is available; named agents, utility, and official Rounds remain gated"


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
        timestamp_ms = _non_negative_integer(
            value.get("timestamp_ms"), "Index sample timestamp"
        )
        hud_value = value.get("hud", {})
        if not isinstance(hud_value, Mapping):
            raise ContractError("companion index sample HUD must be an object")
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
        timestamp_ms = _non_negative_integer(
            value.get("timestamp_ms"), "Round signal timestamp"
        )
        score = value.get("score")
        rows.append(
            RoundSignal(
                timestamp_ms=timestamp_ms,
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


def prepare_observations(
    payload: Mapping[str, Any],
) -> tuple[PreparedObservation, ...]:
    rows = []
    seen = set()
    for value in payload.get("observations", []):
        if not isinstance(value, Mapping) or value.get("reviewed") is not True:
            raise ContractError("companion observations must be explicitly reviewed objects")
        observation_id = _required_text(value.get("id"), "Observation id")
        if observation_id in seen:
            raise ContractError("companion observation identities must be unique and non-empty")
        ordinal = _positive_integer(value.get("ordinal"), "Observation ordinal")
        round_number = _positive_integer(
            value.get("round_number"), "Observation round_number"
        )
        timestamp_ms = _non_negative_integer(
            value.get("timestamp_ms"), "Observation timestamp"
        )
        team_role = value.get("team_role", "target_team")
        if team_role not in {"target_team", "opponent"}:
            raise ContractError("Observation team_role must be target_team or opponent")
        attributes = value.get("attributes", {})
        if not isinstance(attributes, Mapping):
            raise ContractError("Observation attributes must be an object")
        evidence_ids = _strings(value.get("evidence_ids", []), "Observation evidence")
        if not evidence_ids:
            raise ContractError("companion observations require evidence identifiers")
        rows.append(
            PreparedObservation(
                local_id=observation_id,
                round_key=(
                    _required_text(value.get("series_key"), "Observation series_key"),
                    ordinal,
                    round_number,
                ),
                timestamp_ms=timestamp_ms,
                kind=_required_text(value.get("kind"), "Observation kind"),
                value=_required_text(value.get("value"), "Observation value"),
                evidence_ids=evidence_ids,
                location=_optional_reviewed_text(value.get("location"), "Observation location"),
                player=_optional_reviewed_text(value.get("player"), "Observation player"),
                team_role=team_role,
                attributes=dict(attributes),
            )
        )
        seen.add(observation_id)
    return tuple(rows)


def reviewed_tactical_coverage(payload, observations, windows=None):
    """Validate human-reviewed interval coverage; absence means unknown."""
    records = payload.get("tactical_coverage", [])
    if not isinstance(records, list) or len(records) > 100_000:
        raise ContractError("tactical_coverage must be a bounded array")
    observations_by_scope = {}
    for observation in observations:
        scope = (*observation.round_key, observation.kind, observation.team_role)
        observations_by_scope.setdefault(scope, []).append((observation.timestamp_ms, observation.local_id))
    for rows in observations_by_scope.values():
        rows.sort()
    live_windows = {}
    for key, spans in (windows or {}).items():
        merged = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        live_windows[key] = (tuple(start for start, _ in merged), merged)
    result = []
    intervals = {}
    observation_checks = []
    for record in records:
        if not isinstance(record, Mapping) or record.get("reviewed") is not True or record.get("status") != "complete":
            raise ContractError("tactical coverage must be explicitly reviewed and complete")
        key = (_required_text(record.get("series_key"), "Coverage series_key"),
               _positive_integer(record.get("ordinal"), "Coverage ordinal"),
               _positive_integer(record.get("round_number"), "Coverage round_number"))
        kind = _required_text(record.get("kind"), "Coverage kind")
        if record.get("series_key") != key[0] or record.get("kind") != kind:
            raise ContractError("Coverage series_key and kind must not have surrounding whitespace")
        if kind not in {"ability_use", "commitment", "direction_change", "execute", "mid_round", "objective",
                        "opening", "player_centered_pattern", "pivot", "pressure", "pressure_commitment",
                        "reaction", "resolution", "setup", "setup_position", "spike_plant", "utility"}:
            raise ContractError("Coverage kind is not supported by tactical aggregation")
        role = record.get("team_role")
        if role not in ("target_team", "opponent"):
            raise ContractError("Coverage team_role must be target_team or opponent")
        start = _non_negative_integer(record.get("start_ms"), "Coverage start_ms")
        end = _non_negative_integer(record.get("end_ms"), "Coverage end_ms")
        if end <= start or end > payload["end_ms"]:
            raise ContractError("Coverage interval must be within the companion")
        ids = _strings(record.get("observation_ids"), "Coverage observation_ids")
        references = _strings(record.get("review_references"), "Coverage review_references")
        if not references or len(ids) != len(set(ids)):
            raise ContractError("Coverage requires review references and unique observation IDs")
        scope = (*key, kind, role)
        intervals.setdefault(scope, []).append((start, end))
        observation_checks.append((scope, start, end, ids))
        if windows is not None:
            starts, spans = live_windows.get(key, ((), ()))
            index = bisect_right(starts, start) - 1
            if index < 0 or end > spans[index][1]:
                raise ContractError("Coverage interval must be within continuous live canonical Round footage")
        result.append(dict(record))
    for spans in intervals.values():
        spans.sort()
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            raise ContractError("Coverage intervals for the same scope cannot overlap")
    for scope, start, end, ids in observation_checks:
        rows = observations_by_scope.get(scope, [])
        expected = {item[1] for item in rows[bisect_left(rows, (start, "")):bisect_left(rows, (end, ""))]}
        if set(ids) != expected:
            raise ContractError("Coverage observation IDs must match the reviewed observations in scope")
    return result


def reviewed_observations(
    prepared: Iterable[PreparedObservation],
    contexts: Mapping[tuple[str, int, int], RoundContext],
    *,
    source_sha256: str,
    evidence_by_id: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[AnalysisObservation, ...]:
    rows = []
    for value in prepared:
        context = contexts.get(value.round_key)
        if context is None:
            raise ContractError("companion observation does not match canonical Round truth")
        evidence = (
            value.evidence_ids
            if evidence_by_id is None
            else evidence_by_id[value.local_id]
        )
        rows.append(
            AnalysisObservation(
                id=_canonical_observation_id(
                    source_sha256, context.map_game_id, value.local_id
                ),
                context=context,
                timestamp_ms=value.timestamp_ms,
                kind=value.kind,
                value=value.value,
                evidence_ids=evidence,
                location=value.location,
                player=value.player,
                team_role=value.team_role,
                attributes=value.attributes,
                reviewed=True,
                local_id=value.local_id,
            )
        )
    return tuple(rows)


def collapse_repeated_observations(
    observations: Iterable[AnalysisObservation],
) -> tuple[AnalysisObservation, ...]:
    """Collapse exact canonical repeats and reject conflicting reviewed facts."""

    unique: dict[str, AnalysisObservation] = {}
    for row in observations:
        previous = unique.get(row.id)
        if previous is None:
            unique[row.id] = row
        elif previous != row:
            raise ContractError(
                f"conflicting reviewed observations share canonical id {row.id}"
            )
    return tuple(unique.values())


def _canonical_observation_id(
    source_sha256: str, map_game_id: str, local_id: str
) -> str:
    encoded = json.dumps(
        [source_sha256, str(map_game_id), local_id],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    return f"obs-v1:{hashlib.sha256(encoded).hexdigest()}"


def validate_observation_windows(
    prepared: Iterable[PreparedObservation],
    windows: Mapping[tuple[str, int, int], tuple[tuple[int, int], ...]],
) -> None:
    for value in prepared:
        if not any(
            start <= value.timestamp_ms < end
            for start, end in windows.get(value.round_key, ())
        ):
            raise ContractError(
                "companion observation is outside live canonical Round evidence"
            )


def validate_media_bounds(
    payload: Mapping[str, Any],
    *,
    duration_ms: int,
    samples: Iterable[IndexSample],
    signals: Iterable[RoundSignal],
    observations: Iterable[PreparedObservation],
) -> None:
    end_ms = int(payload["end_ms"])
    if end_ms > duration_ms:
        raise ContractError("companion end_ms exceeds the probed source duration")
    timestamps = (
        [("index sample", row.timestamp_ms) for row in samples]
        + [("Round signal", row.timestamp_ms) for row in signals]
        + [("observation", row.timestamp_ms) for row in observations]
    )
    for label, timestamp_ms in timestamps:
        if timestamp_ms >= end_ms:
            raise ContractError(f"companion {label} timestamp exceeds companion end_ms")


def reviewed_veto(
    payloads: list[Mapping[str, Any]], *, meta_window_id: str, target_team: str,
    resolve: Callable[[str], str] = str,
) -> VetoForecast | None:
    values = [payload.get("veto") for payload in payloads if payload.get("veto") is not None]
    if not values:
        return None
    value = values[0]
    if not isinstance(value, Mapping):
        raise ContractError("companion veto input must be an object")
    if any(other != value for other in values[1:]):
        raise ContractError("companion veto inputs disagree within the batch")
    if value.get("reviewed") is not True:
        raise ContractError("companion veto input must be explicitly reviewed")
    team_a = _required_text(value.get("team_a"), "Veto team_a")
    team_b = _required_text(value.get("team_b"), "Veto team_b")
    if _identity(team_a) == _identity(team_b):
        raise ContractError("companion veto input needs two distinct teams")
    if _identity(resolve(target_team)) not in {_identity(resolve(team_a)), _identity(resolve(team_b))}:
        raise ContractError("companion veto input does not include the Target Team")
    profiles = value.get("profiles", [])
    if not isinstance(profiles, list):
        raise ContractError("companion veto profiles must be an array")
    if any(not isinstance(row, Mapping) for row in profiles):
        raise ContractError("companion veto profiles must contain objects")
    rules_value = value.get("rules")
    if rules_value is not None and not isinstance(rules_value, Mapping):
        raise ContractError("companion veto rules must be an object")
    if rules_value is None:
        best_of = value.get("best_of")
        map_pool = value.get("map_pool")
        if isinstance(best_of, bool) or not isinstance(best_of, int):
            raise ContractError("companion veto best_of must be an integer")
        if not isinstance(map_pool, list) or any(
            not isinstance(item, str) or not item.strip() for item in map_pool
        ):
            raise ContractError("companion veto map_pool must be an array of Official Maps")
    try:
        rows = tuple(
            TeamMapProfile.from_dict({**row, "meta_window_id": meta_window_id})
            for row in profiles
        )
        rules = VetoRules.from_dict(rules_value) if rules_value is not None else None
        return forecast_veto(
            team_a=team_a,
            team_b=team_b,
            meta_window_id=meta_window_id,
            profiles=rows,
            rules=rules,
            best_of=(None if rules else best_of),
            map_pool=(() if rules else tuple(map_pool)),
            max_sequences=20,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError(f"invalid companion veto input: {error}") from error


def manifest_digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _strings(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ContractError(f"{label} must be an array of non-empty strings")
    return tuple(value)


def _name(value: Any) -> str | None:
    text = _optional_text(value)
    return text.casefold() if text else None


def _optional_text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{label} must be a non-empty string")
    return value.strip()


def _optional_reviewed_text(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _required_text(value, label)


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ContractError(f"{label} must be a positive integer")
    return value


def _non_negative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{label} must be a non-negative integer")
    return value


def _identity(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())
