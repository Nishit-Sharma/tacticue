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
    value.sources.every((row) => row?.official_match == null || isOfficialMatch(row.official_match)) &&
    Array.isArray(value.map_games)
  );
}

function isOfficialMatch(value) {
  const isMatch = (row) => (
    isRecord(row) &&
    ["series_id", "official_map", "date", "event"].every((key) => isText(row[key])) &&
    Number.isInteger(row.ordinal) &&
    isPair(row.teams, isText) &&
    isPair(row.score, Number.isInteger)
  );
  return isRecord(value) && orNull(isText)(value.reason) && Array.isArray(value.closest) && value.closest.every(isMatch) &&
    (value.match == null || (isMatch(value.match) && ["app", "person"].includes(value.match.chosen_by)));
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
    Array.isArray(value.round_explorer.unknowns) &&
    (value.machine_read_rounds === undefined || isMachineReadPart(value.machine_read_rounds))
  );
}

const orNull = (check) => (value) => value === null || check(value);
const isText = (value) => typeof value === "string";
const isPair = (value, check) => Array.isArray(value) && value.length === 2 && value.every(check);
const isTeamRole = orNull((value) => value === "target_team" || value === "opponent");
const isScore = orNull((value) => isRecord(value) && Number.isInteger(value.target_team) && Number.isInteger(value.opponent));

function isOfficialRecord(value) {
  return (
    isRecord(value) &&
    ["map_game_id", "text", "event", "date"].every((key) => isText(value[key])) &&
    typeof value.complete === "boolean" &&
    isPair(value.teams, isText)
  );
}

function isMachineReadPart(value) {
  return isRecord(value) && Array.isArray(value.unknowns) &&
    (value.official_record === undefined || (Array.isArray(value.official_record) && value.official_record.every(isOfficialRecord))) && Array.isArray(value.rounds) && value.rounds.every((round) => (
    isRecord(round) &&
    round.reviewed === false &&
    ["map_game_id", "official_map", "recording", "target_team", "opponent"].every((key) => isText(round[key])) &&
    Number.isInteger(round.round_number) &&
    orNull((side) => side === "attack" || side === "defense")(round.side) &&
    isTeamRole(round.winner) &&
    isScore(round.score_before) &&
    isScore(round.score_after) &&
    Number.isFinite(round.start_ms) &&
    Number.isFinite(round.end_ms) &&
    orNull(Number.isFinite)(round.live_start_ms) &&
    orNull(Number.isFinite)(round.resolution_ms) &&
    Array.isArray(round.unknowns) &&
    (round.official == null || (isRecord(round.official) && Array.isArray(round.official.differences) && round.official.differences.every(isText))) &&
    Array.isArray(round.kills) &&
    round.kills.every(isMachineReadKill)
  ));
}

function isMachineReadKill(value) {
  return (
    isRecord(value) &&
    isText(value.id) &&
    Number.isFinite(value.timestamp_ms) &&
    Number.isFinite(value.clip_start_ms) &&
    orNull(isText)(value.killer) &&
    orNull(isText)(value.victim) &&
    isTeamRole(value.killer_team) &&
    isTeamRole(value.victim_team) &&
    Array.isArray(value.evidence_ids) &&
    Boolean(evidenceArtifactHref(value.evidence_ids[0]))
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
