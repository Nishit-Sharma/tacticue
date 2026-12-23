import test from "node:test";
import assert from "node:assert/strict";

import { isDossier } from "./schema.js";

test("a damaged count from the rounds is refused, and a report without counts still opens", () => {
  const report = (claims) => ({
    target_team: "Fnatic", meta_window_id: "stage-1", partial: true,
    emergency_brief: { strengths: [], weaknesses: [], tells: [], ranked_counterplay: [], unknowns: [] },
    map_playbooks: [], pattern_library: { claims: [], unknowns: [] }, round_explorer: { rounds: [], unknowns: [] },
    veto_trends: [], unknowns: [], machine_read_rounds: { rounds: [listed(13), listed(14)], unknowns: [], ...(claims ? { claims } : {}) },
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
const listed = (round_number, more = {}) => ({
  map_game_id: "1", official_map: "Ascent", map_label: "Ascent", recording: "map.mp4", target_team: "Harbor Foxes", opponent: "River City", round_number,
  side: "attack", winner: null, score_before: null, score_after: null, start_ms: 0, live_start_ms: null, resolution_ms: null, end_ms: 9000, reviewed: false,
  kills: [], unknowns: [], ...more,
});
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
  const read = (damage, all = {}) => isDossier(reportWith({ rounds: [listed(1), listed(2), listed(3)], findings: {
    rounds: [round(1), round(2), round(3)], highlights: [{ ...finding, ...damage }], others: [], why_none: null, rule: "", counted: 2, maps: 1, compared: 1, ...all } }));
  assert.equal(read({}), true);
  // A newer app can count in another unit. The page leaves that finding out.
  assert.equal(read({ unit: "plants", count: 9 }), true);
  // A death can be in both lists, so their length says nothing about the count.
  assert.equal(read({ unit: "deaths", count: 5, out_of: 9, against: [0, 1] }), true);
  for (const damage of [
    { count: 3 }, { rounds: [7] }, { rounds: [-1] }, { against: [0] }, { count: 2, rounds: [0, 0], out_of: 3 }, { unit: "" },  { sureness: "" }, { checked: "" }, { label: null }, { reviewed: 3 }, { agrees: 3 },
    { to_confirm: null }, { side: "left" }, { unit: "deaths", count: 10, out_of: 9 }, { left_out: [{ reason: "", rounds: [2] }] },
  ]) assert.equal(read(damage), false, JSON.stringify(damage));
  assert.equal(read({}, { rounds: [round(1), round(2), round(3, null)], others: [{ ...finding, id: "b", rounds: [2] }] }), false, "a round without a clip");
  assert.equal(read({}, { rounds: [round(1), round(2), round(9)] }), false, "a round that is not there");
  assert.equal(read({}, { rounds: [round(1), round(1), round(3)] }), false, "a round twice");
  assert.equal(read({}, { others: [finding] }), false, "the same finding twice");
  const unanswered = { kinds: ["trade"], text: "No round answers this.", left_out: [{ reason: "no kill was read", rounds: [2] }] };
  assert.equal(read({}, { unanswered: [unanswered, { ...unanswered, text: "", left_out: [] }] }), true);
  for (const damage of [{ text: null }, { left_out: null }, { left_out: [{ reason: "x", rounds: [9] }] }]) assert.equal(read({}, { unanswered: [{ ...unanswered, ...damage }] }), false, JSON.stringify(damage));
  assert.equal(read({}, { highlights: [], why_none: null }), false, "no highlight and no reason");
  assert.equal(read({}, { highlights: [], why_none: "Luck could explain them." }), true);
});

test("a report that contradicts itself is refused, and one from a newer app opens", () => {
  const ref = (round_number, more = {}) => ({ map_game_id: "1", official_map: "Ascent", round_number, clip: sha, ...more });
  const claim = { kind: "rounds_won", player: null, official_map: "Ascent", side: "attack", maps: 1, count: 1, out_of: 2, text: "Won.", rounds: [ref(1)], against: [ref(2)], left_out: [ref(3, { reason: "its winner is unknown" })] };
  const read = (damage, rounds = [listed(1), listed(2), listed(3)], unknowns = []) => isDossier(reportWith({ rounds, unknowns, claims: [{ ...claim, ...damage }] }));
  assert.equal(read({}), true);
  assert.equal(read({ text: "On Ascent, they won 1 of 2 rounds on attack." }), true);
  const gone = { left_out: [ref(9, { clip: null, reason: "it has no clip" })] };
  assert.equal(read(gone, undefined, ["Ascent round 9 is not shown, because the clip of a kill in it is missing."]), true);
  for (const damage of [gone, { against: [ref(1)] }, { against: [ref(8)] }, { left_out: [ref(1, { reason: "x" })] }, { text: "On Ascent, they won 2 of 2 rounds on attack." }]) {
    assert.equal(read(damage), false, JSON.stringify(damage));
  }
  const kill = { id: "k", timestamp_ms: 1, clip_start_ms: 0, killer: null, victim: null, killer_team: null, victim_team: null, evidence_ids: [sha] };
  assert.equal(read({}, [listed(1, { kills: [kill, { ...kill, id: "l" }] }), listed(2), listed(3)]), true);
  assert.equal(read({}, [listed(1, { kills: [kill, kill] }), listed(2), listed(3)]), false, "a kill twice");
  assert.equal(read({}, [listed(1), listed(2), listed(3), listed(3)]), false, "a round twice");
  assert.equal(read({}, [listed(1, { end_ms: -1 }), listed(2), listed(3)]), false, "an end before the start");
  assert.equal(isDossier(reportWith({ claims: [{ kind: "plants", anything: 1 }], read_again: [{ map_game_id: "1", map_label: "Ascent" }] })), true);
  assert.equal(isDossier(reportWith({ read_again: [{ map_game_id: "1" }] })), false);
});

test("a highlight that is no tell has no label, and the report opens", () => {
  // As the app wrote it about three invented maps of 24 rounds.
  const highlight = {
    id: "won_after_first_kill:general",
    kind: "won_after_first_kill",
    topic: "after_first_kill",
    official_map: null,
    side: null,
    player: null,
    sentence: "Harbor Foxes won 30 of 30 rounds in which it got the first kill.",
    comparison: "River City: 18 of 30.",
    sureness: "Unlikely to be luck (30 rounds on 3 maps). The true rate could be 9 to 10 in 10. But one or two misread rounds could undo this.",
    checked: "A person reviewed 0 of the 30 rounds behind this. None was fully compared with the official record. No reviewed round counts for this. The app read rounds behind this that nobody reviewed. A person should confirm 3 more before you build on it.",
    label: "",
    suggestion: "Consider practising rounds that start with your first player lost, since they rarely let those go.",
    tell: null,
    stands_out: "often",
    fragile: true,
    reviewed_only: "nothing",
    count: 30,
    out_of: 30,
    unit: "rounds",
    maps: 3,
    reviewed: 0,
    agrees: 0,
    rounds: [1, 2, 5, 8, 9, 11, 12, 15, 18, 19, 21, 26, 29, 30, 32, 33, 36, 39, 42, 43, 50, 51, 53, 54, 57, 60, 61, 63, 67, 71],
    against: [],
    to_confirm: [1, 2, 26],
    left_out: [{"reason": "its winner is unknown", "rounds": [22, 40, 46, 64, 70]}],
  };
  const rounds = Array.from({ length: 72 }, (_, place) => ({ map_game_id: String(1 + Math.floor(place / 24)), round_number: 1 + place % 24 }));
  const read = (damage) => isDossier(reportWith({
    rounds: rounds.map((round) => listed(round.round_number, round)),
    findings: {
      rounds: rounds.map((round) => ({ ...round, official_map: "Ascent", clip: sha, reviewed: false, agrees: null })),
      highlights: [{ ...highlight, ...damage }], others: [], unanswered: [], why_none: null, rule: "", counted: 72, maps: 3, compared: 5,
    },
  }));
  assert.equal(read({}), true);
  assert.equal(read({ label: null }), false);
  assert.equal(read({ checked: "" }), false);
});
