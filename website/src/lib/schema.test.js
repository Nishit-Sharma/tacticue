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
    map_game_id: "1", official_map: "Ascent", recording: "map.mp4", target_team: "FNATIC", opponent: "Movistar KOI",
    round_number: 1, side: null, winner: null, score_before: { target_team: 0, opponent: 0 }, score_after: null,
    start_ms: 0, live_start_ms: null, resolution_ms: null, end_ms: 9000, reviewed: false, kills: [kill], unknowns: [],
  };
  const read = (rounds, unknowns = []) => isDossier({ ...base, machine_read_rounds: { rounds, unknowns } });
  assert.equal(isDossier(base), true);
  assert.equal(read([]), true);
  assert.equal(read([round, { ...round, winner: "opponent", side: "defense", kills: [] }], ["No layout"]), true);
  for (const damage of [
    { map_game_id: 1 }, { round_number: "1" }, { kills: null }, { unknowns: null }, { winner: "Fnatic" }, { side: "left" },
    { score_after: [1, 0] }, { score_after: { target_team: 1 } }, { start_ms: null }, { resolution_ms: "9" },
    { reviewed: true }, { target_team: null },
    { kills: [{ ...kill, clip_start_ms: null }] }, { kills: [{ ...kill, evidence_ids: [] }] },
    { kills: [{ ...kill, evidence_ids: ["javascript:alert(1)"] }] }, { kills: [{ ...kill, killer_team: "FNC" }] },
  ]) assert.equal(read([{ ...round, ...damage }]), false, JSON.stringify(damage));
  for (const part of [null, [], { rounds: [] }, { rounds: {}, unknowns: [] }]) {
    assert.equal(isDossier({ ...base, machine_read_rounds: part }), false, JSON.stringify(part));
  }
});
