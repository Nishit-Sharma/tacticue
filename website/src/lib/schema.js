import { isRecordingList } from "./recordings-state.js";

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
    value.sources.every((row) => row?.team_questions == null || (Array.isArray(row.team_questions) && row.team_questions.every(isTeamQuestion))) &&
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
    (value.machine_read_rounds === undefined || isMachineReadPart(value.machine_read_rounds)) &&
    isRecordingList(value.recordings)
  );
}

function isTeamQuestion(value) {
  return isRecord(value) && isPair(value.names, isFilled) && (value.chosen === null || value.names.includes(value.chosen));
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

const roundId = (value) => `${value.map_game_id}:${value.round_number}`;
const areDifferent = (ids) => new Set(ids).size === ids.length;

function isClaim(value) {
  if (!isRecord(value) || !isFilled(value.kind)) return false;
  // A newer app can count more. The page leaves that out and says so.
  if (!["rounds_won", "first_kills"].includes(value.kind)) return true;
  return (
    (value.kind === "rounds_won" ? value.player === null : orNull(isFilled)(value.player)) &&
    orNull(isFilled)(value.official_map) && isSide(value.side) && value.side !== null && isFilled(value.text) &&
    ["maps", "count", "out_of"].every((name) => isCount(value[name])) &&
    Array.isArray(value.rounds) && value.rounds.every(isCountedRound) &&
    Array.isArray(value.against) && value.against.every(isCountedRound) &&
    value.count === value.rounds.length && value.out_of === value.rounds.length + value.against.length &&
    Array.isArray(value.left_out) && value.left_out.every((row) => isRoundRef(row) && isFilled(row.reason)) &&
    // A round is won or lost or left out, never two of these.
    areDifferent([...value.rounds, ...value.against, ...value.left_out].map(roundId)) &&
    saysItsNumbers(value)
  );
}

function saysItsNumbers({ text, count, out_of }) {
  const said = text.match(/\b(\d+) of (\d+) rounds\b/);
  return !said || (Number(said[1]) === count && Number(said[2]) === out_of);
}

/** Every round that a count or finding names is in the list, or a notice says why it is not shown. */
function namesShownRounds(part) {
  const shown = new Set(part.rounds.map(roundId));
  const known = (row) => shown.has(roundId(row)) || (row.clip === null &&
    part.unknowns.some((text) => isText(text) && text.includes(` round ${row.round_number} is not shown`)));
  return [...(part.claims ?? []), ...(part.unknown_match?.claims ?? [])].every((claim) => !Array.isArray(claim.rounds) || [claim.rounds, claim.against, claim.left_out].every(
    (list) => !Array.isArray(list) || list.every((row) => isRecord(row) && known(row)))) && (part.findings?.rounds ?? []).every(known);
}

function isCorrectionToCheck(value) {
  return isRecord(value) && ["map_game_id", "map_label", "key", "text", "state"].every((name) => isFilled(value[name]));
}

function isFindings(value) {
  if (!isRecord(value) || !Array.isArray(value.rounds) || !value.rounds.every((row) => (
    isRoundRef(row) && typeof row.reviewed === "boolean" && orNull((agrees) => typeof agrees === "boolean")(row.agrees)
  ))) return false;
  if (!areDifferent(value.rounds.map(roundId))) return false;
  const areRounds = (list, usable = () => true) => Array.isArray(list) && areDifferent(list) &&
    list.every((index) => isCount(index) && index < value.rounds.length && usable(value.rounds[index]));
  const isLeftOut = (list) => Array.isArray(list) && list.every((row) => isRecord(row) && isFilled(row.reason) && areRounds(row.rounds));
  const hasClip = (row) => row.clip !== null;
  const isKnown = (row) => ["rounds", "deaths"].includes(row.unit);
  const isFinding = (row) => isRecord(row) && isFilled(row.unit) && (
    // A newer app can count in other units. The page leaves that out and says so.
    !isKnown(row) || isKnownFinding(row));
  const isKnownFinding = (row) => (
    isFilled(row.id) && isFilled(row.sentence) && isFilled(row.sureness) &&
    ["comparison", "checked", "label"].every((name) => isText(row[name])) &&
    ["suggestion", "official_map", "player"].every((name) => orNull(isText)(row[name])) && isSide(row.side) &&
    ["count", "out_of", "maps", "reviewed", "agrees"].every((name) => isCount(row[name])) && row.count <= row.out_of &&
    areRounds(row.rounds, hasClip) && areRounds(row.against, hasClip) && areRounds(row.to_confirm) &&
    (row.unit === "deaths" || (row.count === row.rounds.length && row.out_of === row.rounds.length + row.against.length &&
      areDifferent([...row.rounds, ...row.against]))) &&
    [row.reviewed, row.agrees].every((number) => number <= new Set([...row.rounds, ...row.against]).size) &&
    isLeftOut(row.left_out)
  );
  return (
    ["highlights", "others"].every((name) => Array.isArray(value[name]) && value[name].every(isFinding)) &&
    // A highlight says what a person checked. The page has no words of its own for that.
    value.highlights.every((row) => !isKnown(row) || isFilled(row.checked)) &&
    (value.unanswered === undefined || (Array.isArray(value.unanswered) && value.unanswered.every((row) => (
      isRecord(row) && isText(row.text) && isLeftOut(row.left_out)
    )))) &&
    areDifferent([...value.highlights, ...value.others].filter(isKnown).map((row) => row.id)) &&
    (value.highlights.length > 0 || isFilled(value.why_none)) && isText(value.rule)
  );
}

/** The maps without an official match. Their rounds are in the list, and no count of the official maps has one of them. */
function isUnknownMatch({ unknown_match: value, claims, rounds }) {
  if (!isRecord(value) || !isFilled(value.text) || !Array.isArray(value.map_game_ids) || !value.map_game_ids.every(isFilled) ||
    !Array.isArray(value.claims) || !value.claims.every(isClaim) || !Array.isArray(rounds)) return false;
  const ids = new Set(value.map_game_ids);
  const areAll = (list, own) => list.every((claim) => [claim.rounds, claim.against, claim.left_out].every(
    (part) => !Array.isArray(part) || part.every((row) => ids.has(row.map_game_id) === own)));
  return areAll(value.claims, true) && areAll(claims ?? [], false);
}

function isMachineReadPart(value) {
  return isRecord(value) && Array.isArray(value.unknowns) &&
    (value.claims === undefined || (Array.isArray(value.claims) && value.claims.every(isClaim))) &&
    (value.unknown_match === undefined || isUnknownMatch(value)) &&
    (value.corrections_to_check === undefined || (Array.isArray(value.corrections_to_check) && value.corrections_to_check.every(isCorrectionToCheck))) &&
    (value.findings === undefined || isFindings(value.findings)) &&
    (value.read_again === undefined || (Array.isArray(value.read_again) && value.read_again.every((row) => (
      isRecord(row) && isFilled(row.map_game_id) && isFilled(row.map_label)
    )))) &&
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
    Number.isFinite(round.end_ms) && round.start_ms <= round.end_ms &&
    orNull(Number.isFinite)(round.live_start_ms) &&
    orNull(Number.isFinite)(round.resolution_ms) &&
    Array.isArray(round.unknowns) &&
    orAbsent(isFilled)(round.side_from) &&
    orAbsent(orNull(isFilled))(round.first_said) &&
    (round.can_be_first === undefined || (Array.isArray(round.can_be_first) && round.can_be_first.every(isFilled))) &&
    orAbsent((asks) => typeof asks === "boolean")(round.asks_first) &&
    (round.clip_starts === undefined || (isRecord(round.clip_starts) && Object.values(round.clip_starts).every(isCount))) &&
    (round.notices === undefined || hasEveryNotice(round)) &&
    (round.official == null || (isRecord(round.official) && Array.isArray(round.official.differences) && round.official.differences.every(isText))) &&
    Array.isArray(round.kills) &&
    round.kills.every(isMachineReadKill) && areDifferent(round.kills.map((kill) => kill.id))
  )) && areDifferent(value.rounds.map(roundId)) && namesShownRounds(value);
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
