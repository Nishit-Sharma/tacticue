import test from "node:test";
import assert from "node:assert/strict";

import { isDossier } from "./schema.js";

test("a damaged count from the rounds is refused, and a report without counts still opens", () => {
  const report = (claims) => ({
    target_team: "Fnatic", meta_window_id: "stage-1", partial: true,
    emergency_brief: { strengths: [], weaknesses: [], tells: [], ranked_counterplay: [], unknowns: [] },
    map_playbooks: [], pattern_library: { claims: [], unknowns: [] }, round_explorer: { rounds: [], unknowns: [] },
    veto_trends: [], unknowns: [], machine_read_rounds: { rounds: [], unknowns: [], ...(claims ? { claims } : {}) },
  });
  const round = { map_game_id: "1", official_map: "Ascent", round_number: 13, clip: "a".repeat(64) };
  const claim = {
    kind: "first_kills", player: "Alfajer", official_map: "Ascent", side: "attack", maps: 1, count: 1, out_of: 1,
    text: "In round 13, Alfajer had the first kill on attack.", rounds: [round], against: [],
    left_out: [{ ...round, round_number: 14, clip: null, reason: "a kill line could not be read" }],
  };
  assert.equal(isDossier(report()), true);
  assert.equal(isDossier(report([claim, { ...claim, kind: "rounds_won", player: null, official_map: null }])), true);
  for (const damage of [
    { count: 2 }, { out_of: 0 }, { text: null }, { side: "left" }, { rounds: [{ ...round, clip: null }] },
    { rounds: [{ ...round, clip: "javascript:alert(1)" }] }, { left_out: [{ ...round, reason: "" }] }, { against: null },
  ]) assert.equal(isDossier(report([{ ...claim, ...damage }])), false, JSON.stringify(damage));
});
