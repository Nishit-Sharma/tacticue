import test from "node:test";
import assert from "node:assert/strict";

import { evidenceArtifactHref, isDossier, isReviewQueue, isWorkflowBatch, safeEvidenceHref } from "./schema.js";

test("workflow payload guards reject partial transport data", () => {
  assert.equal(isWorkflowBatch({ id: "batch-1" }), false);
  assert.equal(isWorkflowBatch({
    id: "batch-1",
    status: "processing",
    progress: 50,
    target_team: "Fnatic",
    meta_window_id: "stage-1",
    partial: false,
    sources: [],
    map_games: [],
  }), true);
  assert.equal(isReviewQueue({ critical_count: 1, items: [{ key: "review-1" }] }), true);
  assert.equal(isReviewQueue({ critical_count: 1, items: [{}] }), false);
  assert.equal(isReviewQueue({
    critical_count: 1,
    items: [{
      key: "vision-1",
      map_game_id: 4,
      kind: "vision_observation",
      source_evidence: [{ role: "clip", clip_url: "/api/workflow/evidence/abc" }],
      competing_facts: [{ confidence: 0.92, coverage: "visible", original: { kind: "kill" } }],
    }],
  }), true);
  assert.equal(isReviewQueue({
    critical_count: 1,
    items: [{ key: "vision-1", source_evidence: [{ clip_url: "javascript:alert(1)" }] }],
  }), false);
  assert.equal(isDossier({
    target_team: "Fnatic",
    meta_window_id: "stage-1",
    partial: false,
    emergency_brief: { strengths: [], weaknesses: [], tells: [], ranked_counterplay: [], unknowns: [] },
    map_playbooks: [],
    pattern_library: { claims: [], unknowns: [] },
    round_explorer: { rounds: [], unknowns: [] },
    veto_trends: [],
    unknowns: [],
  }), true);
  assert.equal(isDossier({
    target_team: "NRG",
    meta_window_id: "champions-2025",
    partial: true,
    emergency_brief: { strengths: [], weaknesses: [], tells: [], ranked_counterplay: [], unknowns: [] },
    map_playbooks: [{
      map_games: [1],
      setups: [],
      mid_round_pivots: [],
      utility_usage: [],
      site_pressure: [],
      reactions: [],
      claims: [],
      ranked_counterplay: [],
      combat_summary: { teams: [], players: [], ordinary_kills: [], spike_detonation_deaths: [] },
      unknowns: [],
    }],
    pattern_library: { claims: [], unknowns: [] },
    round_explorer: { rounds: [], unknowns: [] },
    veto_trends: [],
    unknowns: [],
  }), true);
  assert.equal(isDossier({
    target_team: "Fnatic",
    meta_window_id: "stage-1",
    partial: false,
    emergency_brief: {
      strengths: [],
      weaknesses: [],
      tells: [],
      ranked_counterplay: [{ record_type: "inference" }],
      unknowns: [],
    },
    map_playbooks: [],
    pattern_library: { claims: [], unknowns: [] },
    round_explorer: { rounds: [], unknowns: [] },
    veto_trends: [],
    unknowns: [],
  }), false);
  assert.equal(isDossier({
    target_team: "Fnatic",
    meta_window_id: "stage-1",
    emergency_brief: { strengths: [], weaknesses: [], tells: [], ranked_counterplay: [], unknowns: [] },
    map_playbooks: [],
    pattern_library: { claims: [], unknowns: [] },
    round_explorer: { rounds: [], unknowns: [] },
    veto_trends: [],
    unknowns: [],
  }), false);
  assert.equal(isDossier({ target_team: "Fnatic" }), false);
  assert.equal(safeEvidenceHref("/clips/round-1.mp4"), "/clips/round-1.mp4");
  assert.equal(safeEvidenceHref("https://example.com/round-1.mp4"), "https://example.com/round-1.mp4");
  assert.equal(safeEvidenceHref("javascript:alert(1)"), null);
  assert.equal(safeEvidenceHref("//example.com/round-1.mp4"), null);
  const sha256 = "a".repeat(64);
  assert.equal(evidenceArtifactHref(sha256), `/api/workflow/evidence/${sha256}`);
  assert.equal(evidenceArtifactHref("https://example.com/evidence.mp4"), null);
  assert.equal(evidenceArtifactHref("A".repeat(64)), null);
});

test("the rounds the app read are optional, and a damaged one is refused", () => {
  const base = {
    target_team: "Fnatic", meta_window_id: "stage-1", partial: true,
    emergency_brief: { strengths: [], weaknesses: [], tells: [], ranked_counterplay: [], unknowns: [] },
    map_playbooks: [], pattern_library: { claims: [], unknowns: [] }, round_explorer: { rounds: [], unknowns: [] },
    veto_trends: [], unknowns: [],
  };
  const kill = {
    id: "kill-1", timestamp_ms: 8000, killer: "Alfajer", victim: null, killer_team: "target_team", victim_team: null,
    evidence_ids: ["a".repeat(64)], clip_start_ms: 5000,
  };
  const round = {
    map_game_id: "1", official_map: "Ascent", map_label: "Ascent", recording: "map.mp4", target_team: "FNATIC", opponent: "Movistar KOI",
    round_number: 1, side: null, winner: null, score_before: { target_team: 0, opponent: 0 }, score_after: null,
    start_ms: 0, live_start_ms: null, resolution_ms: null, end_ms: 9000, reviewed: false, kills: [kill], unknowns: [],
  };
  const read = (rounds, unknowns = []) => isDossier({ ...base, machine_read_rounds: { rounds, unknowns } });
  assert.equal(isDossier(base), true);
  assert.equal(read([]), true);
  assert.equal(read([round, { ...round, round_number: 2, winner: "opponent", side: "defense", kills: [] }], ["No layout"]), true);
  for (const damage of [
    { map_game_id: 1 }, { round_number: "1" }, { kills: null }, { unknowns: null }, { winner: "Fnatic" }, { side: "left" },
    { score_after: [1, 0] }, { score_after: { target_team: 1 } }, { start_ms: null }, { resolution_ms: "9" },
    { reviewed: true }, { target_team: null },
    { kills: [{ ...kill, clip_start_ms: null }] }, { kills: [{ ...kill, evidence_ids: [] }] },
    { kills: [{ ...kill, evidence_ids: ["javascript:alert(1)"] }] }, { kills: [{ ...kill, killer_team: "FNC" }] },
  ]) assert.equal(read([{ ...round, ...damage }]), false, JSON.stringify(damage));
  // The notices with their kinds are optional, but none may be missing or say something else than its round.
  const row = { kind: "after_end_not_shown", line: "Scoreboard gone right after the round", text: "Gone" };
  const known = { ...round, unknowns: ["Gone", "New"], notices: [row, { kind: null, line: null, text: "New" }], partly_read: true };
  assert.equal(read([known, { ...round, round_number: 2, notices: [], partly_read: false }]), true);
  for (const damage of [
    { map_label: null }, { notices: [row] }, { notices: null }, { notices: [row, { ...row, text: "Other" }] }, { unknowns: ["Gone"] },
    { notices: [row, { kind: 1, line: null, text: "New" }] }, { notices: [row, { kind: null, text: "New" }] }, { partly_read: undefined },
  ]) assert.equal(read([{ ...known, ...damage }]), false, JSON.stringify(damage));
  for (const part of [null, [], { rounds: [] }, { rounds: {}, unknowns: [] }]) {
    assert.equal(isDossier({ ...base, machine_read_rounds: part }), false, JSON.stringify(part));
  }
});

test("the official record is optional, and a damaged one is refused", () => {
  const base = {
    target_team: "Fnatic", meta_window_id: "stage-1", partial: true,
    emergency_brief: { strengths: [], weaknesses: [], tells: [], ranked_counterplay: [], unknowns: [] },
    map_playbooks: [], pattern_library: { claims: [], unknowns: [] }, round_explorer: { rounds: [], unknowns: [] },
    veto_trends: [], unknowns: [],
  };
  const round = {
    map_game_id: "1", official_map: "Ascent", map_label: "Ascent", recording: "map.mp4", target_team: "FNATIC", opponent: "Movistar KOI",
    round_number: 1, side: null, winner: null, score_before: null, score_after: null,
    start_ms: 0, live_start_ms: null, resolution_ms: null, end_ms: 9000, reviewed: false, kills: [], unknowns: [],
  };
  const record = { map_game_id: "1", text: "2 of 20 rounds match the official record.", teams: ["A", "B"], event: "Cup", date: "2031-07-25", complete: false };
  const read = (official, official_record) => isDossier({ ...base, machine_read_rounds: { rounds: [{ ...round, official }], unknowns: [], official_record } });
  assert.equal(read(undefined, undefined), true);
  assert.equal(read(null, []), true);
  assert.equal(read({ differences: ["Another winner"], used_for: [] }, [record]), true);
  for (const damage of [{ differences: null }, { differences: [1] }, "yes"]) assert.equal(read(damage, []), false, JSON.stringify(damage));
  for (const damage of [{ text: null }, { teams: ["A"] }, { complete: 1 }, { date: 5 }]) {
    assert.equal(read(null, [{ ...record, ...damage }]), false, JSON.stringify(damage));
  }
  assert.equal(read(null, {}), false);

  const batch = { id: "1", status: "failed", progress: 0, target_team: "A", meta_window_id: "", partial: false, map_games: [] };
  const closest = { series_id: "9", ordinal: 1, official_map: "Ascent", date: "2031-07-25", event: "Cup", teams: ["A", "B"], score: [13, 7] };
  const source = (official_match) => isWorkflowBatch({ ...batch, sources: [{ index: 0, official_match }] });
  assert.equal(source(undefined), true);
  assert.equal(source(null), true);
  assert.equal(source({ reason: null, closest: [] }), true);
  assert.equal(source({ reason: "Several fit", closest: [closest] }), true);
  for (const damage of [{ teams: "A" }, { score: [13] }, { ordinal: "1" }, { series_id: 9 }]) {
    assert.equal(source({ reason: "Several fit", closest: [{ ...closest, ...damage }] }), false, JSON.stringify(damage));
  }
  assert.equal(source({ reason: "Several fit" }), false);
  const match = { ...closest, chosen_by: "app" };
  assert.equal(source({ reason: null, closest: [closest], match }), true);
  assert.equal(source({ reason: null, closest: [closest], match: null }), true);
  for (const damage of [{ teams: "A" }, { chosen_by: "nobody" }, { chosen_by: undefined }]) {
    assert.equal(source({ reason: null, closest: [closest], match: { ...match, ...damage } }), false, JSON.stringify(damage));
  }
  const asks = (team_questions) => isWorkflowBatch({ ...batch, sources: [{ index: 0, team_questions }] });
  const names = ["AAA", "BBB"];
  assert.deepEqual([null, [{ names, chosen: null }], [{ names, chosen: "BBB" }], [{ names, chosen: "CCC" }], [{ names: ["AAA"], chosen: null }], "AAA"].map(asks), [true, true, true, false, false, false]);
  const map = { start_ms: 0, end_ms: 60_000, reason: null, closest: [closest], match };
  const several = (...maps) => source({ reason: null, closest: [], match: null, maps });
  assert.equal(several(map, { ...map, start_ms: 90_000, reason: "None fits", closest: [], match: null }), true);
  for (const damage of [{ start_ms: null }, { end_ms: "1" }, { reason: 5 }, { closest: null }, { match: { ...match, teams: "A" } }]) {
    assert.equal(several(map, { ...map, ...damage }), false, JSON.stringify(damage));
  }
  assert.equal(source({ reason: null, closest: [], maps: {} }), false);
  assert.equal(source({ reason: null, closest: [], refused: 5 }), false);
});
