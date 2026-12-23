import test from "node:test";
import assert from "node:assert/strict";

import {
  changeToKeep, countTables, countText, hasNewerReader, isAddedKill, killChanges, knownPlayers, leftOutRounds, placeOfCheck, questions,
  refusalText, savedText, sendCorrection, timeFromText, timeProblem,
} from "../app/dossier/[team]/correction-state.js";
import { POST as correct } from "../app/api/workflow/readings/corrections/route.js";
import { POST as readAgain } from "../app/api/workflow/readings/newer-reader/route.js";

const sha = "a".repeat(64);
const kill = (more = {}) => ({ key: "kill:3000:Quill", id: "k", timestamp_ms: 3000, killer: "Juno", victim: "Quill", killer_team: "target_team", victim_team: "opponent", evidence_ids: [sha], corrected: false, ...more });
const round = (round_number, more = {}) => ({
  key: `round:${round_number}`, state: `s${round_number}`, map_game_id: "1", official_map: "Ascent", map_label: "Ascent", round_number, target_team: "Harbor Foxes", opponent: "River City",
  winner: "target_team", side: "attack", start_ms: (round_number - 1) * 9000, end_ms: round_number * 9000, kills: [kill()], rejected_kills: [], ...more,
});
const ref = (round_number, more = {}) => ({ map_game_id: "1", official_map: "Ascent", round_number, clip: sha, ...more });
const claim = (more = {}) => {
  const made = { kind: "rounds_won", player: null, official_map: "Ascent", side: "attack", text: "", rounds: [], against: [], left_out: [], ...more };
  return { count: made.rounds.length, out_of: made.rounds.length + made.against.length, ...made };
};

test("a left-out round is asked about once, for what is not known, in the order of the map", () => {
  const part = {
    rounds: [round(1, { winner: null }), round(2, { side: null }), round(3), round(4), round(5), round(6, { key: undefined })],
    claims: [
      claim({ left_out: [ref(2, { reason: "its side is unknown" }), ref(4, { reason: "it differs from the official record" }), ref(6, { reason: "its winner is unknown" })] }),
      claim({ left_out: [ref(1, { reason: "its winner is unknown" })] }),
      claim({ side: "defense", left_out: [ref(2, { reason: "its side is unknown" })] }),
      claim({ kind: "first_kills", left_out: [ref(1, { reason: "a kill line could not be read" }), ref(3, { reason: "no kill was read" }), ref(5, { clip: null, reason: "it has no clip" }), ref(9, { reason: "no kill was read" })] }),
    ],
  };
  assert.deepEqual(questions(part).map((row) => [row.round_number, row.ask, row.reasons.length]), [
    [1, ["winner", "kills"], 2], [2, ["side"], 1], [3, ["kills"], 1], [4, ["winner", "side"], 1],
  ]);
  // Without a clip, a key or the round itself, nobody can answer. It is still named among the rounds left out.
  assert.deepEqual(leftOutRounds(part).map((row) => row.round_number).sort(), [1, 2, 3, 4, 5, 6, 9]);
  assert.match(savedText(part, "1:1"), /still left out of a count: its winner is unknown; a kill line/);
  assert.equal(savedText({ ...part, claims: [] }, "1:1"), "Saved. Round 1 on Ascent is in every count.");
});

test("a cell never says more than the sentence behind it", () => {
  const many = Array.from({ length: 6 }, (_, index) => ref(index + 1));
  assert.equal(countText(claim({ rounds: many.slice(0, 4), against: many.slice(4), text: "On Ascent, they won 4 of 6 rounds on attack." })), "4 of 6");
  assert.equal(countText(claim({ rounds: Array(9).fill(ref(1)), against: Array(6).fill(ref(2)), text: "On Ascent, they won 9 of 15 rounds on attack (60%). 2 rounds are left out." })), "9 of 15 (60%)");
  assert.equal(countText(claim({ rounds: [ref(1)], against: [ref(2)], text: "In round 1 on Ascent, they won on attack. They lost round 2 on Ascent." })), "Won round 1, lost round 2");
  assert.equal(countText(claim({ against: [ref(2)], text: "In round 2 on Ascent, they lost on attack." })), "Lost round 2");
  assert.equal(countText(claim({ official_map: null, kind: "first_kills", player: "Juno", rounds: [ref(1), ref(3, { official_map: "Bind" })], text: "" })), "Ascent 1, Bind 3");
  assert.equal(countText(claim({ kind: "first_kills", player: "Juno", rounds: many, text: "In 6 rounds" })), "6 rounds");
  assert.equal(countText(claim({ left_out: many, text: "it is unknown" })), "Unknown");
  const [table] = countTables([claim(), claim({ kind: "first_kills", player: "Juno" }), claim({ kind: "first_kills", player: "juno", side: "defense" }), claim({ kind: "first_kills" })]);
  assert.deepEqual(table.players.map((row) => [row.player, Boolean(row.attack), Boolean(row.defense)]), [["Juno", true, true]]);
});

test("a time is read as it is written in the report, and only inside the round", () => {
  for (const [text, ms] of [["0:00:01", 1000], ["1:02:03.5", 3_723_500], ["12:03", 723_000], [" 75:00 ", 4_500_000], ["0:00:01,25", 1250]]) assert.equal(timeFromText(text), ms, text);
  for (const text of ["", "12", "0:75:00", "0:00:75", "-1:00", "1:2:3:4", "now"]) assert.equal(timeFromText(text), null, text);
  assert.equal(timeProblem(9000, round(2)), null);
  assert.match(timeProblem(18_000, round(2)), /Round 2 goes from 0:00:09 to 0:00:18/);
});

test("what the app had read stands beside a corrected kill, and a missed kill is known as one", () => {
  const read = { killer: "Pike", victim: "Quill", killer_role: null, victim_role: "opponent" };
  assert.deepEqual(killChanges(kill({ corrected: true, read })), [{ name: "killer", read: "Pike" }, { name: "killer_role", read: null }]);
  assert.deepEqual(killChanges(kill()), []);
  assert.equal(isAddedKill(kill({ corrected: true, read: { killer: null, victim: null, killer_role: null, victim_role: null } })), true);
  assert.equal(isAddedKill(kill({ corrected: true, read })), false);
  const players = knownPlayers({ rounds: [round(1), round(2, { kills: [kill({ killer: "Quill", killer_team: "target_team", victim: null, victim_team: null })] })] }, "1");
  assert.deepEqual(players, [{ name: "Juno", team: "target_team" }, { name: "Quill", team: null }]);
});

test("a correction to check is kept only where that settles it", () => {
  const added = kill({ corrected: true, read: {}, victim_team: null });
  const part = { rounds: [round(1, { kills: [added] }), round(2, { rejected_kills: [{ key: "kill:10000:Pike", time_ms: 10_000, killer: null, victim: "Pike" }], kills: [] })] };
  const keep = (key, text = "The app reads other names there.") => changeToKeep({ key, text }, placeOfCheck(part, { map_game_id: "1", key }));
  assert.deepEqual(keep("kill:3000:Quill"), { killer: "Juno", victim: "Quill", killer_role: "target_team" });
  assert.deepEqual(keep("round:2"), { complete: true });
  assert.deepEqual(keep("kill:10000:Pike"), { rejected: true });
  assert.equal(keep("kill:10000:Pike", "The app no longer reads the kill at 0:00:10."), null);
  assert.equal(keep("kill:4000:Dune"), null);
  assert.equal(placeOfCheck(part, { map_game_id: "1", key: "kill:4000:Dune" }).round.round_number, 1);
  assert.equal(placeOfCheck(part, { map_game_id: "2", key: "round:1" }).round, null);
});

test("a newer reader is offered for the map that the notice names", () => {
  const part = { unknowns: ["Ascent: a person corrected this map, so it keeps its readings. A newer version of the reader exists."] };
  assert.equal(hasNewerReader(part, "Ascent"), true);
  assert.equal(hasNewerReader(part, "Asc"), false);
  assert.equal(hasNewerReader({ unknowns: ["Ascent: no kills were read."] }, "Ascent"), false);
});

test("a refusal names the teams and drops the advice that the page already followed", () => {
  const text = "Robin already corrected this: winner your team. Reload the page to change it.";
  assert.equal(refusalText(text, round(1), true), "Robin already corrected this: winner Harbor Foxes.");
  assert.equal(refusalText(text, round(1), false), "Robin already corrected this: winner Harbor Foxes. Reload the page to change it.");
});

test("a correction carries what the page showed, and an answer nobody can read is not called saved", async () => {
  const what = { round: round(1), key: "round:1", change: { winner: "opponent" }, author: "Dana", saw: "s1" };
  let sent;
  const answer = (body, status = 200) => async (_url, options) => { sent = JSON.parse(options.body); return new Response(body, { status }); };
  assert.deepEqual(await sendCorrection(what, answer("{\"id\":1}")), { saved: true });
  assert.deepEqual([sent.map_game_id, sent.key, sent.change, sent.author, sent.saw, Boolean(sent.reason)], [1, "round:1", { winner: "opponent" }, "Dana", "s1", true]);
  assert.deepEqual(await sendCorrection(what, answer("{\"detail\":\"No.\"}", 400)), { saved: false, refused: true, message: "No." });
  assert.equal((await sendCorrection(what, answer("{\"detail\":[{}]}", 422))).message, "The correction was not saved. Try again.");
  assert.match((await sendCorrection(what, answer("<html>"))).message, /may or may not be saved/);
  assert.match((await sendCorrection(what, async () => { throw new TypeError("network"); })).message, /may or may not be saved/);
});

test("the two routes pass on what the app says and never call an unknown result a failure", async (t) => {
  const request = (type = "application/json", body = "{\"key\":\"round:1\"}") => new Request("http://localhost/x", { method: "POST", headers: { "Content-Type": type }, body });
  for (const [route, path] of [[correct, "corrections"], [readAgain, "newer-reader"]]) {
    const asked = t.mock.method(globalThis, "fetch", async () => Response.json({ detail: "Robin was first." }, { status: 400 }));
    assert.equal((await route(request("text/plain"))).status, 415);
    assert.equal((await route(request(undefined, "{"))).status, 400);
    assert.equal(asked.mock.callCount(), 0);
    const refused = await route(request());
    assert.deepEqual([refused.status, (await refused.json()).detail], [400, "Robin was first."]);
    assert.match(String(asked.mock.calls[0].arguments[0]), new RegExp(`/workflow/readings/${path}$`));
    asked.mock.mockImplementation(async () => new Response("Traceback", { status: 500 }));
    const broken = await route(request());
    assert.equal(broken.status, 500);
    assert.doesNotMatch((await broken.json()).detail, /Traceback/);
    asked.mock.mockImplementation(async () => { throw new TypeError("fetch failed", { cause: { code: "ECONNREFUSED" } }); });
    assert.match((await (await route(request())).json()).detail, /Check that the app is running/);
    asked.mock.mockImplementation(async () => { throw new TypeError("terminated"); });
    assert.match((await (await route(request())).json()).detail, /did not answer in time/);
    asked.mock.restore();
  }
});
