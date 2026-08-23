from __future__ import annotations

from typing import Any, Dict, Iterable, List


def serialize_detection(detection: Any) -> Dict[str, Any]:
    return {
        "id": detection.id,
        "label": detection.label,
        "output": detection.output_json,
        "detector_confidence": detection.detector_confidence,
    }


def serialize_inference(inference: Any) -> Dict[str, Any]:
    return {
        "id": inference.id,
        "kind": inference.kind,
        "summary": inference.summary,
        "claim_confidence": inference.claim_confidence,
        "sample_size": inference.sample_size,
        "contradictions": inference.contradictions_json,
        "unknowns": inference.unknowns_json,
    }


def serialize_event(event: Any) -> Dict[str, Any]:
    return {
        "timestamp_ms": event.timestamp_ms,
        "event_type": event.event_type,
        "confidence": event.confidence,
        "detection_method": event.detection_method,
        "details": event.details,
    }


def serialize_round(round_obj: Any) -> Dict[str, Any]:
    return {
        "number": round_obj.number,
        "start_ts": round_obj.start_ts,
        "end_ts": round_obj.end_ts,
        "winner": round_obj.winner,
        "spike_plant_site": round_obj.spike_plant_site,
        "details": round_obj.details,
    }


def serialize_conclusion(conclusion: Any) -> Dict[str, Any]:
    return {
        "text": conclusion.text,
        "team": conclusion.team,
        "side": conclusion.side,
        "location": conclusion.location,
        "destination": conclusion.destination,
    }


def build_analysis_response(
    analysis: Any,
    events: Iterable[Any],
    rounds: Iterable[Any],
    conclusions: Iterable[Any],
) -> Dict[str, Any]:
    return {
        "id": analysis.id,
        "ext_id": analysis.ext_id,
        "map": analysis.map,
        "created_ms": analysis.created_ms,
        "events": [serialize_event(e) for e in events],
        "rounds": [serialize_round(r) for r in rounds],
        "conclusions": [serialize_conclusion(c) for c in conclusions],
    }


def extract_round_summaries(rounds_payload: Iterable[Dict[str, Any]]) -> List[str]:
    summaries: List[str] = []
    for r in rounds_payload:
        details = r.get("details") if isinstance(r.get("details"), dict) else {}
        text = details.get("summary")
        if isinstance(text, str) and text.strip():
            summaries.append(text.strip())
    return summaries

