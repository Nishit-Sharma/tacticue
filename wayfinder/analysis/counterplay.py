from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Tuple

from .aggregate import Claim, RoundRef


@dataclass(frozen=True)
class Recommendation:
    id: str
    inference_id: str
    meta_window_id: str
    trigger: str
    response: str
    expected_tradeoff: str
    rank_score: float
    confidence: float
    experimental: bool
    requires_review: bool
    sample_size: int
    numerator: int
    denominator: int
    supporting_observation_ids: Tuple[str, ...]
    evidence_ids: Tuple[str, ...]
    supporting_rounds: Tuple[RoundRef, ...]
    contradictory_observation_ids: Tuple[str, ...]
    contradictory_evidence_ids: Tuple[str, ...]
    contradictory_rounds: Tuple[RoundRef, ...]
    unknowns: Tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            not self.inference_id
            or not self.supporting_observation_ids
            or not self.evidence_ids
        ):
            raise ValueError(
                "a Recommendation requires a linked evidence-backed Inference"
            )
        if not 0 <= self.rank_score <= 1 or not 0 <= self.confidence <= 1:
            raise ValueError("recommendation scores must be in [0, 1]")

    def to_dict(self) -> dict[str, object]:
        return {
            "record_type": "recommendation",
            "id": self.id,
            "inference_id": self.inference_id,
            "meta_window_id": self.meta_window_id,
            "trigger": self.trigger,
            "proposed_response": self.response,
            "expected_tradeoff": self.expected_tradeoff,
            "rank_score": self.rank_score,
            "confidence": self.confidence,
            "experimental": self.experimental,
            "requires_review": self.requires_review,
            "sample_size": self.sample_size,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "supporting_observation_ids": list(self.supporting_observation_ids),
            "evidence_ids": list(self.evidence_ids),
            "supporting_rounds": [row.to_dict() for row in self.supporting_rounds],
            "contradictory_observation_ids": list(self.contradictory_observation_ids),
            "contradictory_evidence_ids": list(self.contradictory_evidence_ids),
            "contradictory_rounds": [
                row.to_dict() for row in self.contradictory_rounds
            ],
            "unknowns": list(self.unknowns),
        }


def rank_counterplay(
    claims: Iterable[Claim],
    *,
    analyst_feedback: Mapping[str, float] = {},
    feasibility: Mapping[str, float] = {},
) -> tuple[Recommendation, ...]:
    """Rank rule-based responses to repeated observable patterns."""

    recommendations = []
    for claim in claims:
        if claim.claim_type != "tell" or claim.status not in {
            "candidate_tell",
            "confirmed_tell",
        }:
            continue
        feedback = analyst_feedback.get(claim.id, 0.0)
        feasible = feasibility.get(claim.id, 0.75)
        if not -1 <= feedback <= 1 or not 0 <= feasible <= 1:
            raise ValueError("analyst feedback must be [-1, 1] and feasibility [0, 1]")
        trigger, response, tradeoff = _counterplay_text(claim)
        contradiction_penalty = 1 - min(1.0, claim.contradiction_rate)
        independence = min(
            1.0, len({row.map_game_id for row in claim.supporting_rounds}) / 2
        )
        score = (
            0.45 * claim.confidence
            + 0.2 * independence
            + 0.15 * claim.recency_weight
            + 0.1 * feasible
            + 0.1 * ((feedback + 1) / 2)
        ) * contradiction_penalty
        confidence = claim.confidence * contradiction_penalty
        experimental = claim.status == "candidate_tell"
        unknowns = list(claim.unknowns)
        if experimental:
            unknowns.append("Candidate Tell; counterplay is experimental")
        recommendations.append(
            Recommendation(
                id=f"counterplay:{claim.id}",
                inference_id=claim.id,
                meta_window_id=claim.meta_window_id,
                trigger=trigger,
                response=response,
                expected_tradeoff=tradeoff,
                rank_score=round(max(0.0, min(1.0, score)), 6),
                confidence=round(max(0.0, min(1.0, confidence)), 6),
                experimental=experimental,
                requires_review=experimental or confidence < 0.65,
                sample_size=len(claim.supporting_observation_ids),
                numerator=claim.numerator,
                denominator=claim.denominator,
                supporting_observation_ids=claim.supporting_observation_ids,
                evidence_ids=claim.evidence_ids,
                supporting_rounds=claim.supporting_rounds,
                contradictory_observation_ids=claim.contradictory_observation_ids,
                contradictory_evidence_ids=claim.contradictory_evidence_ids,
                contradictory_rounds=claim.contradictory_rounds,
                unknowns=tuple(unknowns),
            )
        )
    return tuple(sorted(recommendations, key=lambda row: (-row.rank_score, row.id)))


def _counterplay_text(claim: Claim) -> tuple[str, str, str]:
    pressure = claim.details.get("pressure_location")
    commitment = claim.details.get("commitment_location")
    pivots = tuple(claim.details.get("pivot_locations", ()))
    if pressure == "A Main" and commitment == "B Site":
        return (
            "Target Team shows A Main pressure before a B-side split/commitment",
            "Weight the defensive setup toward mid and B while preserving an A anchor",
            "Earlier mid/B help improves coverage of the observed finish but gives up A-side resources if the pressure becomes an A finish",
        )
    if pressure and commitment:
        route = ", ".join(str(item) for item in pivots) or str(commitment)
        return (
            f"Target Team pressure at {pressure} precedes commitment at {commitment}",
            f"Shift flexible coverage toward the observed route ({route}) when that pressure appears",
            f"The shift covers the repeated {commitment} finish but reduces resources elsewhere",
        )
    return (
        claim.label,
        "Prepare a flexible response to the repeated observable sequence",
        "The response may misallocate resources when contradictory cases occur",
    )
