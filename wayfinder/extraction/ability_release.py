"""Load the model that reads the ability icons, only when its release is complete and every file has the right hash.

No such model is approved yet. The app loads one when WAYFINDER_VISION_RUNTIME_MANIFEST names it.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from ..artifacts import is_sha256, is_unique_text_list, resolve_hashed_cache_file
from .ability_corpus import AnnotationReviewStatus, DatasetSplit, load_annotations


FIXED_ROI_ABILITY_TASK = "fixed_roi_ability_slot_classifier"


def split_lineage(rows) -> dict[str, dict[str, list[str]]]:
    return {
        split.value: {
            "broadcast_ids": sorted(
                {row.broadcast_id for row in rows if row.split == split}
            ),
            "series_ids": sorted({row.series_id for row in rows if row.split == split}),
            "package_ids": sorted(
                {row.package_id for row in rows if row.split == split}
            ),
        }
        for split in DatasetSplit
    }


def validate_ability_runtime_contract(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != {
        "task",
        "region",
        "package_ids",
        "input",
        "output",
        "classes",
        "min_confidence",
    }:
        raise ValueError("ability classifier runtime contract fields are invalid")
    input_value = value["input"]
    output = value["output"]
    classes = value["classes"]
    package_ids = value["package_ids"]
    confidence = value["min_confidence"]
    if (
        value["task"] != FIXED_ROI_ABILITY_TASK
        or value["region"] != "side_rail"
        or not package_ids
        or not is_unique_text_list(package_ids)
        or not isinstance(input_value, Mapping)
        or set(input_value)
        != {
            "name",
            "shape",
            "dtype",
            "channel_order",
            "resize_rule",
            "mean",
            "std",
        }
        or input_value.get("name") != "images"
        or input_value.get("dtype") != "float32"
        or input_value.get("channel_order") != "RGB"
        or input_value.get("resize_rule") != "stretch_bilinear"
        or not _shape(input_value.get("shape"))
        or not _normalization(input_value.get("mean"), positive=False)
        or not _normalization(input_value.get("std"), positive=True)
        or not isinstance(output, Mapping)
        or set(output) != {"name"}
        or output.get("name") != "logits"
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
        or not isinstance(classes, Sequence)
        or isinstance(classes, (str, bytes))
        or len(classes) < 2
    ):
        raise ValueError("ability classifier runtime contract is invalid")
    checked_classes = tuple(_ability_class(row) for row in classes)
    if len({json.dumps(row, sort_keys=True) for row in checked_classes}) != len(
        checked_classes
    ):
        raise ValueError("ability classifier classes must be unique")
    return {
        **dict(value),
        "package_ids": list(package_ids),
        "input": dict(input_value),
        "output": dict(output),
        "classes": list(checked_classes),
        "min_confidence": float(confidence),
    }


def ability_runtime_contract_sha256(value: object) -> str:
    runtime = validate_ability_runtime_contract(value)
    encoded = json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_ability_parity_evidence(
    value: object,
    *,
    checkpoint_sha256: str | None = None,
    coreml_artifact_sha256: str | None = None,
    model_id: str | None = None,
    model_version: str | None = None,
    runtime_contract: object | None = None,
) -> dict[str, object]:
    required = {
        "status",
        "cpu_fp32",
        "coreml_fp16",
        "onnx_runtime",
        "nvidia",
        "review_status",
        "model_id",
        "model_version",
        "checkpoint_sha256",
        "cpu_artifact_sha256",
        "coreml_artifact_sha256",
        "runtime_contract_sha256",
    }
    if not isinstance(value, Mapping) or not required.issubset(value):
        raise ValueError("ability classifier parity evidence is incomplete")
    checked = dict(value)
    if (
        checked["status"] != "passed"
        or checked["cpu_fp32"] != "passed"
        or checked["coreml_fp16"] != "passed"
        or checked["review_status"] != "reviewed"
        or checked["onnx_runtime"] not in {"passed", "failed", "unavailable"}
        or checked["nvidia"] not in {"passed", "failed", "unavailable"}
        or not all(
            isinstance(checked[name], str) and checked[name].strip()
            for name in ("model_id", "model_version")
        )
        or not all(
            is_sha256(checked[name])
            for name in (
                "checkpoint_sha256",
                "cpu_artifact_sha256",
                "coreml_artifact_sha256",
                "runtime_contract_sha256",
            )
        )
        or checked["cpu_artifact_sha256"] != checked["checkpoint_sha256"]
    ):
        raise ValueError("ability classifier parity evidence did not pass")
    expected = {
        "checkpoint_sha256": checkpoint_sha256,
        "coreml_artifact_sha256": coreml_artifact_sha256,
        "model_id": model_id,
        "model_version": model_version,
        "runtime_contract_sha256": (
            ability_runtime_contract_sha256(runtime_contract)
            if runtime_contract is not None
            else None
        ),
    }
    if any(
        expected_value is not None and checked[name] != expected_value
        for name, expected_value in expected.items()
    ):
        raise ValueError("ability classifier parity lineage does not match")
    return checked


def load_promoted_ability_release(
    cache: Path, asset: Mapping[str, object]
) -> tuple[Path, dict[str, object]]:
    required = {
        "kind",
        "name",
        "relative_path",
        "sha256",
        "promotion_record_path",
        "promotion_record_sha256",
        "model_card_path",
        "model_card_sha256",
        "gate_report_path",
        "gate_report_sha256",
        "parity_report_path",
        "parity_report_sha256",
        "corpus_path",
        "corpus_sha256",
        "prediction_path",
        "prediction_sha256",
        "rollback_path",
        "rollback_sha256",
    }
    if (
        set(asset) != required
        or asset.get("kind") != "ability_classifier"
        or not isinstance(asset.get("name"), str)
        or not asset["name"].strip()
    ):
        raise ValueError("ability-classifier runtime release fields are invalid")
    checkpoint = resolve_hashed_cache_file(
        cache,
        asset.get("relative_path"),
        asset.get("sha256"),
        label="ability classifier checkpoint",
    )
    promotion_path = resolve_hashed_cache_file(
        cache,
        asset.get("promotion_record_path"),
        asset.get("promotion_record_sha256"),
        label="ability classifier promotion record",
    )
    card_path = resolve_hashed_cache_file(
        cache,
        asset.get("model_card_path"),
        asset.get("model_card_sha256"),
        label="ability classifier model card",
    )
    gate_path = resolve_hashed_cache_file(
        cache,
        asset.get("gate_report_path"),
        asset.get("gate_report_sha256"),
        label="ability classifier gate report",
    )
    parity_path = resolve_hashed_cache_file(
        cache,
        asset.get("parity_report_path"),
        asset.get("parity_report_sha256"),
        label="ability classifier parity report",
    )
    corpus_path = resolve_hashed_cache_file(
        cache,
        asset.get("corpus_path"),
        asset.get("corpus_sha256"),
        label="ability classifier corpus",
    )
    resolve_hashed_cache_file(
        cache,
        asset.get("prediction_path"),
        asset.get("prediction_sha256"),
        label="ability classifier prediction",
    )
    resolve_hashed_cache_file(
        cache,
        asset.get("rollback_path"),
        asset.get("rollback_sha256"),
        label="ability classifier rollback checkpoint",
    )

    promotion = _json_object(promotion_path, "promotion record")
    card = _json_object(card_path, "model card")
    gate = _json_object(gate_path, "gate report")
    parity = _json_object(parity_path, "parity report")
    runtime = validate_ability_runtime_contract(card.get("runtime_contract"))
    if not is_sha256(card.get("coreml_artifact_sha256")):
        raise ValueError("ability classifier Core ML artifact hash is invalid")
    rows = load_annotations(corpus_path)
    lineage = split_lineage(rows)

    promotion_fields = {
        "schema_version": "1.0",
        "status": "promoted",
        "model_id": card.get("model_id"),
        "model_version": card.get("model_version"),
        "architecture": card.get("architecture"),
        "capability": "ability_state",
        "checkpoint_sha256": asset["sha256"],
        "corpus_sha256": asset["corpus_sha256"],
        "prediction_sha256": asset["prediction_sha256"],
        "gate_report_sha256": asset["gate_report_sha256"],
        "parity_report_sha256": asset["parity_report_sha256"],
        "coreml_artifact_sha256": card.get("coreml_artifact_sha256"),
        "model_card_sha256": asset["model_card_sha256"],
        "rollback_model_id": card.get("rollback_model_id"),
        "rollback_checkpoint_sha256": asset["rollback_sha256"],
        "split_lineage": lineage,
    }
    if any(promotion.get(name) != expected for name, expected in promotion_fields.items()):
        raise ValueError("ability classifier promotion lineage does not match")
    capability_flags = promotion.get("capability_flags")
    if (
        not isinstance(capability_flags, Mapping)
        or capability_flags.get("full_core_vision") is not False
    ):
        raise ValueError("one promoted lane cannot enable full core vision")
    card_fields = {
        "schema_version": "1.0",
        "capability": "ability_state",
        "checkpoint_sha256": asset["sha256"],
        "corpus_sha256": asset["corpus_sha256"],
        "prediction_sha256": asset["prediction_sha256"],
        "gate_report_sha256": asset["gate_report_sha256"],
        "parity_report_sha256": asset["parity_report_sha256"],
        "coreml_artifact_sha256": card.get("coreml_artifact_sha256"),
        "rollback_checkpoint_sha256": asset["rollback_sha256"],
        "split_lineage": lineage,
        "cpu_oracle": "fp32",
        "coreml_parity": "passed",
    }
    if any(card.get(name) != expected for name, expected in card_fields.items()):
        raise ValueError("ability classifier model-card lineage does not match")
    validate_ability_parity_evidence(
        parity,
        checkpoint_sha256=asset["sha256"],
        coreml_artifact_sha256=card.get("coreml_artifact_sha256"),
        model_id=card.get("model_id"),
        model_version=card.get("model_version"),
        runtime_contract=runtime,
    )
    if not rows or any(
        row.review_status != AnnotationReviewStatus.REVIEWED for row in rows
    ):
        raise ValueError("ability classifier corpus must contain reviewed truth")
    gate_lineage = {
        "checkpoint_sha256": asset["sha256"],
        "corpus_sha256": asset["corpus_sha256"],
        "prediction_sha256": asset["prediction_sha256"],
    }
    if any(gate.get(name) != digest for name, digest in gate_lineage.items()):
        raise ValueError("ability classifier evaluation artifact lineage does not match")
    capabilities = gate.get("capabilities")
    timing = gate.get("timing")
    burden = gate.get("review_burden")
    critical = gate.get("critical_errors")
    if (
        parity.get("cpu_fp32") != "passed"
        or parity.get("coreml_fp16") != "passed"
        or gate.get("status") != "passed"
        or gate.get("split") != "test"
        or not isinstance(capabilities, Mapping)
        or not isinstance(capabilities.get("ability_state"), Mapping)
        or capabilities["ability_state"].get("status") != "passed"
        or not isinstance(timing, Mapping)
        or timing.get("status") != "passed"
        or not isinstance(burden, Mapping)
        or burden.get("status") != "passed"
        or not isinstance(critical, Mapping)
        or set(critical)
        != {
            "replay_leakage",
            "cross_round_duplicates",
            "wrong_player_critical_events",
        }
        or any(type(value) is not int or value != 0 for value in critical.values())
        or gate.get("parity") != parity
    ):
        raise ValueError("ability classifier quality or parity evidence did not pass")
    runtime_agents = {row["agent"] for row in runtime["classes"]}
    runtime_abilities = {
        ability["ability"]
        for row in runtime["classes"]
        for ability in row["abilities"]
    }
    supported_agents = card.get("supported_agents")
    supported_abilities = card.get("supported_abilities")
    if (
        not is_unique_text_list(supported_agents)
        or not is_unique_text_list(supported_abilities)
        or set(supported_agents) != runtime_agents
        or set(supported_abilities) != runtime_abilities
    ):
        raise ValueError("ability classifier declared support does not match its classes")
    return checkpoint, runtime


def _json_object(path, label):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"ability classifier {label} is unreadable") from error
    if not isinstance(value, Mapping):
        raise ValueError(f"ability classifier {label} must be an object")
    return value


def _shape(value):
    return (
        isinstance(value, list)
        and len(value) == 4
        and value[:2] == [1, 3]
        and all(
            not isinstance(item, bool) and isinstance(item, int) and item > 0
            for item in value
        )
    )


def _normalization(value, *, positive):
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(
            not isinstance(item, bool)
            and isinstance(item, (int, float))
            and math.isfinite(item)
            and (not positive or item > 0)
            for item in value
        )
    )


def _ability_class(value):
    if not isinstance(value, Mapping) or set(value) != {
        "agent",
        "life_state",
        "abilities",
    }:
        raise ValueError("ability classifier class fields are invalid")
    agent = value["agent"]
    life = value["life_state"]
    abilities = value["abilities"]
    if (
        not isinstance(agent, str)
        or not agent.strip()
        or life not in {"alive", "dead"}
        or not isinstance(abilities, list)
        or (life == "alive") != bool(abilities)
    ):
        raise ValueError("ability classifier class semantics are invalid")
    checked = []
    for ability in abilities:
        if not isinstance(ability, Mapping) or set(ability) != {
            "ability",
            "state",
            "available",
            "charges",
        }:
            raise ValueError("ability classifier ability fields are invalid")
        if (
            not isinstance(ability["ability"], str)
            or not ability["ability"].strip()
            or (
                ability["state"] is not None
                and (
                    not isinstance(ability["state"], str)
                    or not ability["state"].strip()
                )
            )
            or (
                ability["available"] is not None
                and not isinstance(ability["available"], bool)
            )
            or (
                ability["charges"] is not None
                and (
                    isinstance(ability["charges"], bool)
                    or not isinstance(ability["charges"], int)
                    or ability["charges"] < 0
                )
            )
            or all(ability[name] is None for name in ("state", "available", "charges"))
        ):
            raise ValueError("ability classifier ability semantics are invalid")
        checked.append(dict(ability))
    names = [row["ability"].casefold() for row in checked]
    if len(names) != len(set(names)):
        raise ValueError("ability classifier ability names must be unique")
    return {**dict(value), "abilities": checked}
