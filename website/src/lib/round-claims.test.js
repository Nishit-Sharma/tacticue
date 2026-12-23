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

const sha = "a".repeat(64);
const reportWith = (part) => ({
  target_team: "Harbor Foxes", meta_window_id: "stage-1", partial: true,
  emergency_brief: { strengths: [], weaknesses: [], tells: [], ranked_counterplay: [], unknowns: [] },
  map_playbooks: [], pattern_library: { claims: [], unknowns: [] }, round_explorer: { rounds: [], unknowns: [] },
  veto_trends: [], unknowns: [], machine_read_rounds: { rounds: [], unknowns: [], ...part },
});

test("a damaged correction, or one to check, is refused", () => {
  const kill = {
    key: "kill:2000:Quill", id: "k", timestamp_ms: 2000, clip_start_ms: 0, killer: "Juno", victim: null, killer_team: "target_team", victim_team: null,
    evidence_ids: [sha], corrected: true, read: { killer: null, victim: null, killer_role: "opponent", victim_role: null },
  };
  const round = {
    key: "round:4500", state: "1f", reviewed: true, corrected: true, read: { winner: null }, rejected_kills: [{ key: "kill:1:", time_ms: 1, killer: null, victim: "Pike" }],
    map_game_id: "1", official_map: "Ascent", map_label: "Ascent", recording: "map.mp4", target_team: "Harbor Foxes", opponent: "River City",
    round_number: 1, side: "attack", winner: "opponent", score_before: null, score_after: null, start_ms: 0, live_start_ms: null, resolution_ms: null,
    end_ms: 9000, kills: [kill], unknowns: [],
  };
  const read = (damage) => isDossier(reportWith({ rounds: [{ ...round, ...damage }] }));
  assert.equal(read({}), true);
  for (const damage of [
    { state: undefined }, { key: "" }, { reviewed: "yes" }, { corrected: null }, { read: null }, { read: { side: "left" } }, { rejected_kills: null },
    { rejected_kills: [{ key: "x", killer: null, victim: null }] }, { kills: [{ ...kill, key: undefined }] }, { kills: [{ ...kill, read: undefined }] },
  ]) assert.equal(read(damage), false, JSON.stringify(damage));
  const check = { map_game_id: "1", map_label: "Ascent", key: "round:4500", text: "Check it again.", state: "3" };
  assert.equal(isDossier(reportWith({ corrections_to_check: [check] })), true);
  for (const name of Object.keys(check)) assert.equal(isDossier(reportWith({ corrections_to_check: [{ ...check, [name]: "" }] })), false, name);
});

test("a damaged finding is refused", () => {
  const round = (round_number, clip = sha) => ({ map_game_id: "1", official_map: "Ascent", round_number, clip, reviewed: false, agrees: null });
  const finding = {
    id: "a", kind: "first_kill", topic: "first_kill", official_map: null, side: "attack", player: null, sentence: "They got it in 1 of 2.", comparison: "",
    sureness: "Small sample.", checked: "A person reviewed 0.", label: "Candidate Tell", suggestion: null, tell: "candidate_tell", stands_out: "often",
    reviewed_only: "nothing", count: 1, out_of: 2, unit: "rounds", maps: 1, reviewed: 0, agrees: 0, rounds: [0], against: [1], to_confirm: [0],
    left_out: [{ reason: "its side is unknown", rounds: [2] }],
  };
  const read = (damage, all = {}) => isDossier(reportWith({ findings: {
    rounds: [round(1), round(2), round(3, null)], highlights: [{ ...finding, ...damage }], others: [], why_none: null, rule: "", counted: 2, maps: 1, compared: 1, ...all } }));
  assert.equal(read({}), true);
  // A death can be in both lists, so their length says nothing about the count.
  assert.equal(read({ unit: "deaths", count: 5, out_of: 9, against: [0, 1] }), true);
  for (const damage of [
    { count: 3 }, { rounds: [7] }, { rounds: [2] }, { rounds: [-1] }, { sureness: "" }, { checked: "" }, { label: "" }, { reviewed: 3 }, { agrees: 3 },
    { to_confirm: null }, { side: "left" }, { unit: "kills" }, { unit: "deaths", count: 10, out_of: 9 }, { left_out: [{ reason: "", rounds: [2] }] },
  ]) assert.equal(read(damage), false, JSON.stringify(damage));
  assert.equal(read({}, { others: [finding] }), false, "the same finding twice");
  assert.equal(read({}, { highlights: [], why_none: null }), false, "no highlight and no reason");
  assert.equal(read({}, { highlights: [], why_none: "Luck could explain them." }), true);
});
