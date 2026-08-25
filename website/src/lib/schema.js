export function isEvent(obj) {
  if (!obj || typeof obj !== "object") return false;
  if (typeof obj.timestamp_ms !== "number") return false;
  if (typeof obj.event_type !== "string") return false;
  if (obj.details && typeof obj.details !== "object") return false;
  return true;
}

export function isEventArray(arr) {
  return Array.isArray(arr) && arr.every(isEvent);
}

export function isMaskJson(obj) {
  if (!obj || typeof obj !== "object") return false;
  for (const k of Object.keys(obj)) {
    const poly = obj[k];
    if (!Array.isArray(poly)) return false;
    for (const pt of poly) {
      if (!Array.isArray(pt) || pt.length < 2) return false;
      if (typeof pt[0] !== "number" || typeof pt[1] !== "number") return false;
    }
  }
  return true;
}

function isRecord(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

export function isWorkflowBatch(value) {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    typeof value.status === "string" &&
    typeof value.progress === "number" &&
    typeof value.target_team === "string" &&
    typeof value.meta_window_id === "string" &&
    typeof value.partial === "boolean" &&
    Array.isArray(value.sources) &&
    Array.isArray(value.map_games)
  );
}

export function isReviewQueue(value) {
  return (
    isRecord(value) &&
    typeof value.critical_count === "number" &&
    Array.isArray(value.items) &&
    value.items.every((item) => (
      isRecord(item) &&
      typeof item.key === "string" &&
      (!item.source_evidence || (
        Array.isArray(item.source_evidence) &&
        item.source_evidence.every((row) => (
          isRecord(row) &&
          (!row.clip_url || Boolean(safeEvidenceHref(row.clip_url))) &&
          (!row.frame_url || Boolean(safeEvidenceHref(row.frame_url)))
        ))
      )) &&
      (!item.competing_facts || (
        Array.isArray(item.competing_facts) &&
        item.competing_facts.every((row) => (
          isRecord(row) &&
          (row.confidence === undefined || (Number.isFinite(row.confidence) && row.confidence >= 0 && row.confidence <= 1))
        ))
      ))
    ))
  );
}

export function safeEvidenceHref(value) {
  if (typeof value !== "string") return null;
  if (value.startsWith("/") && !value.startsWith("//")) return value;
  try {
    const url = new URL(value);
    return url.protocol === "http:" || url.protocol === "https:" ? value : null;
  } catch {
    return null;
  }
}

export function evidenceArtifactHref(value) {
  return typeof value === "string" && /^[0-9a-f]{64}$/.test(value)
    ? `/api/workflow/evidence/${value}`
    : null;
}

export function isDossier(value) {
  if (!(
    isRecord(value) &&
    typeof value.target_team === "string" &&
    typeof value.meta_window_id === "string" &&
    typeof value.partial === "boolean" &&
    isRecord(value.emergency_brief) &&
    Array.isArray(value.map_playbooks) &&
    isRecord(value.pattern_library) &&
    isRecord(value.round_explorer) &&
    Array.isArray(value.veto_trends) &&
    Array.isArray(value.unknowns)
  )) return false;
  const claims = [
    value.emergency_brief.strengths,
    value.emergency_brief.weaknesses,
    value.emergency_brief.tells,
    value.pattern_library.claims,
    ...value.map_playbooks.map((playbook) => playbook?.claims),
  ];
  const recommendations = [
    value.emergency_brief.ranked_counterplay,
    ...value.map_playbooks.map((playbook) => playbook?.ranked_counterplay),
  ];
  return (
    claims.every((rows) => Array.isArray(rows) && rows.every((row) => isEvidenceRecord(row, "inference"))) &&
    recommendations.every((rows) => Array.isArray(rows) && rows.every((row) => isEvidenceRecord(row, "recommendation"))) &&
    value.map_playbooks.every((playbook) => (
      isRecord(playbook) &&
      ["map_games", "setups", "mid_round_pivots", "utility_usage", "site_pressure", "reactions", "unknowns"].every((key) => Array.isArray(playbook[key])) &&
      isRecord(playbook.combat_summary) &&
      ["teams", "players", "ordinary_kills", "spike_detonation_deaths"].every((key) => Array.isArray(playbook.combat_summary[key]))
    )) &&
    Array.isArray(value.emergency_brief.unknowns) &&
    Array.isArray(value.pattern_library.unknowns) &&
    Array.isArray(value.round_explorer.rounds) &&
    Array.isArray(value.round_explorer.unknowns)
  );
}

function isEvidenceRecord(value, recordType) {
  if (!isRecord(value) || value.record_type !== recordType) return false;
  if (typeof value.id !== "string" || !value.id) return false;
  if (!Number.isFinite(value.confidence) || value.confidence < 0 || value.confidence > 1) return false;
  if (!Number.isInteger(value.sample_size) || value.sample_size < 1) return false;
  if (!Number.isInteger(value.denominator) || value.denominator < 1) return false;
  for (const key of ["supporting_observation_ids", "evidence_ids", "supporting_rounds", "contradictory_evidence_ids", "unknowns"]) {
    if (!Array.isArray(value[key])) return false;
  }
  if (!value.supporting_observation_ids.length || !value.evidence_ids.length) return false;
  if (recordType === "inference") return typeof value.label === "string" && Boolean(value.label);
  return ["inference_id", "trigger", "proposed_response", "expected_tradeoff"].every(
    (key) => typeof value[key] === "string" && Boolean(value[key]),
  );
}
