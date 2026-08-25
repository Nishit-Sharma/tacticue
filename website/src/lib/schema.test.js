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
