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

export function isBatchList(value) {
  return isRecord(value) && isCount(value.total) && Array.isArray(value.items) && value.items.every((row) => (
    isRecord(row) && isText(row.id) && orNull(Number.isFinite)(row.started_at_ms) && (row.readable === false || (
      row.readable === true &&
      ["status", "target_team", "target_team_name", "meta_window_id", "meta_window_name"].every((key) => isText(row[key])) &&
      isRecord(row.recordings) && ["total", "done", "failed"].every((key) => isCount(row.recordings[key])) &&
      typeof row.has_dossier === "boolean" && (row.notes === undefined || (Array.isArray(row.notes) && row.notes.every(isText)))
    ))
  ));
}

function isOfficialMatch(value) {
  const isMatch = (row) => (
    isRecord(row) &&
    ["series_id", "official_map", "date", "event"].every((key) => isText(row[key])) &&
    Number.isInteger(row.ordinal) &&
    isPair(row.teams, isText) &&
    isPair(row.score, Number.isInteger)
  );
  const isPart = (row) => (
    isRecord(row) && orNull(isText)(row.reason) && Array.isArray(row.closest) && row.closest.every(isMatch) &&
    (row.match == null || (isMatch(row.match) && ["app", "person"].includes(row.match.chosen_by)))
  );
  return isPart(value) && (value.refused == null || isText(value.refused)) && (value.maps == null || (
    Array.isArray(value.maps) &&
    value.maps.every((row) => isPart(row) && Number.isInteger(row.start_ms) && Number.isInteger(row.end_ms))
  ));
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
const orAbsent = (check) => (value) => value === undefined || check(value);
const isText = (value) => typeof value === "string";
const isFilled = (value) => isText(value) && value.trim() !== "";
const isCount = (value) => Number.isInteger(value) && value >= 0;
const isClip = (value) => Boolean(evidenceArtifactHref(value));
const isSide = (value) => value === null || value === "attack" || value === "defense";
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

// The lines above a map's rounds must not lose a notice that the round itself has.
function hasEveryNotice(round) {
  return typeof round.partly_read === "boolean" && Array.isArray(round.notices) &&
    round.notices.length === round.unknowns.length &&
    round.notices.every((notice, index) => isRecord(notice) && notice.text === round.unknowns[index] &&
      orNull(isText)(notice.kind) && orNull(isText)(notice.line));
}

// Reports from before corrections have no key, and nobody reviewed their rounds.
function hasCorrectionState(round) {
  if (round.key === undefined) return round.reviewed === false;
  return (
    isFilled(round.key) && isFilled(round.state) && typeof round.reviewed === "boolean" && typeof round.corrected === "boolean" &&
    isRecord(round.read) && orAbsent(isTeamRole)(round.read.winner) && orAbsent(isSide)(round.read.side) &&
    Array.isArray(round.rejected_kills) && round.rejected_kills.every((kill) => (
      isRecord(kill) && isFilled(kill.key) && Number.isFinite(kill.time_ms) && orNull(isText)(kill.killer) && orNull(isText)(kill.victim)
    )) &&
    Array.isArray(round.kills) && round.kills.every((kill) => (
      isRecord(kill) && isFilled(kill.key) && typeof kill.corrected === "boolean" && (!kill.corrected || (
        isRecord(kill.read) && ["killer", "victim"].every((name) => orAbsent(orNull(isText))(kill.read[name])) &&
        ["killer_role", "victim_role"].every((name) => orAbsent(orNull(isText))(kill.read[name]))
      ))
    ))
  );
}

const isRoundRef = (value) => (
  isRecord(value) && isText(value.map_game_id) && isText(value.official_map) && Number.isInteger(value.round_number) &&
  orNull(isClip)(value.clip)
);
// Only a round that a coach can look at is counted.
const isCountedRound = (value) => isRoundRef(value) && value.clip !== null;

function isClaim(value) {
  return (
    isRecord(value) &&
    ["rounds_won", "first_kills"].includes(value.kind) &&
    (value.kind === "rounds_won" ? value.player === null : orNull(isFilled)(value.player)) &&
    orNull(isFilled)(value.official_map) && isSide(value.side) && value.side !== null && isFilled(value.text) &&
    ["maps", "count", "out_of"].every((name) => isCount(value[name])) &&
    Array.isArray(value.rounds) && value.rounds.every(isCountedRound) &&
    Array.isArray(value.against) && value.against.every(isCountedRound) &&
    value.count === value.rounds.length && value.out_of === value.rounds.length + value.against.length &&
    Array.isArray(value.left_out) && value.left_out.every((row) => isRoundRef(row) && isFilled(row.reason))
  );
}

function isCorrectionToCheck(value) {
  return isRecord(value) && ["map_game_id", "map_label", "key", "text", "state"].every((name) => isFilled(value[name]));
}

function isFindings(value) {
  if (!isRecord(value) || !Array.isArray(value.rounds) || !value.rounds.every((row) => (
    isRoundRef(row) && typeof row.reviewed === "boolean" && orNull((agrees) => typeof agrees === "boolean")(row.agrees)
  ))) return false;
  const areRounds = (list, usable = () => true) => Array.isArray(list) &&
    list.every((index) => isCount(index) && index < value.rounds.length && usable(value.rounds[index]));
  const hasClip = (row) => row.clip !== null;
  const isFinding = (row) => (
    isRecord(row) && isFilled(row.id) && isFilled(row.sentence) && isFilled(row.sureness) &&
    ["comparison", "checked", "label"].every((name) => isText(row[name])) &&
    ["suggestion", "official_map", "player"].every((name) => orNull(isText)(row[name])) && isSide(row.side) &&
    ["rounds", "deaths"].includes(row.unit) &&
    ["count", "out_of", "maps", "reviewed", "agrees"].every((name) => isCount(row[name])) && row.count <= row.out_of &&
    areRounds(row.rounds, hasClip) && areRounds(row.against, hasClip) && areRounds(row.to_confirm) &&
    (row.unit === "deaths" || (row.count === row.rounds.length && row.out_of === row.rounds.length + row.against.length)) &&
    [row.reviewed, row.agrees].every((number) => number <= new Set([...row.rounds, ...row.against]).size) &&
    Array.isArray(row.left_out) && row.left_out.every((left) => isRecord(left) && isFilled(left.reason) && areRounds(left.rounds))
  );
  return (
    ["highlights", "others"].every((name) => Array.isArray(value[name]) && value[name].every(isFinding)) &&
    // A highlight says what a person checked. The page has no words of its own for that.
    value.highlights.every((row) => isFilled(row.checked) && isFilled(row.label)) &&
    new Set([...value.highlights, ...value.others].map((row) => row.id)).size === value.highlights.length + value.others.length &&
    (value.highlights.length > 0 || isFilled(value.why_none)) && isText(value.rule)
  );
}

function isMachineReadPart(value) {
  return isRecord(value) && Array.isArray(value.unknowns) &&
    (value.claims === undefined || (Array.isArray(value.claims) && value.claims.every(isClaim))) &&
    (value.corrections_to_check === undefined || (Array.isArray(value.corrections_to_check) && value.corrections_to_check.every(isCorrectionToCheck))) &&
    (value.findings === undefined || isFindings(value.findings)) &&
    (value.official_record === undefined || (Array.isArray(value.official_record) && value.official_record.every(isOfficialRecord))) && Array.isArray(value.rounds) && value.rounds.every((round) => (
    isRecord(round) &&
    hasCorrectionState(round) &&
    ["map_game_id", "official_map", "map_label", "recording", "target_team", "opponent"].every((key) => isText(round[key])) &&
    Number.isInteger(round.round_number) &&
    isSide(round.side) &&
    isTeamRole(round.winner) &&
    isScore(round.score_before) &&
    isScore(round.score_after) &&
    Number.isFinite(round.start_ms) &&
    Number.isFinite(round.end_ms) &&
    orNull(Number.isFinite)(round.live_start_ms) &&
    orNull(Number.isFinite)(round.resolution_ms) &&
    Array.isArray(round.unknowns) &&
    (round.notices === undefined || hasEveryNotice(round)) &&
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
