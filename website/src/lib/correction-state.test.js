import test from "node:test";
import assert from "node:assert/strict";

import {
  confirmation, firstKillChoices, hasClipTimes, momentInClip, orderId, timeText,
  allFirstKills, changeBack, changeToKeep, countTables, countText, isAddedKill, killChange, killChanges, killFields, killNow, knownPlayers,
  leftOutRounds, mapsToReadAgain, onlyThisChange, placeOfCheck, questions, refusalText, whyNothing, withoutNewKinds,
  savedText, sendCorrection, timeFromText, timeProblem,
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

test("a round that is not counted is asked about once, for what is not known, and what completes most counts comes first", () => {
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
    [2, ["side"], 1], [1, ["winner", "kills"], 2], [3, ["kills"], 1], [4, ["winner", "side"], 1],
  ]);
  // Without a clip, a key or the round itself, nobody can answer. It is still named among the rounds left out.
  assert.deepEqual(leftOutRounds(part).map((row) => row.round_number).sort(), [1, 2, 3, 4, 5, 6, 9]);
  assert.match(savedText(part, "1:1"), /still not in every count: its winner is unknown; a kill line/);
  assert.equal(savedText({ ...part, claims: [claim({ rounds: [ref(1)] })] }, "1:1"), "Saved. Round 1 on Ascent is in every count.");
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

test("the first kills of all players are ours, and the rest are the other team's", () => {
  const four = [1, 2, 3, 4].map((number) => ref(number));
  const own = (player, mine) => claim({ kind: "first_kills", player, rounds: four.filter((row) => mine.includes(row.round_number)), against: four.filter((row) => !mine.includes(row.round_number)) });
  const [table] = countTables([own("Juno", [1]), own("Oslo", [3, 4])]);
  const all = allFirstKills(table, "attack");
  assert.deepEqual([all.rounds, all.against].map((list) => list.map((row) => row.round_number)), [[1, 3, 4], [2]]);
  assert.equal(all.player, null);
});

test("maps with one name are never mixed into one list of round numbers", () => {
  const second = { map_game_id: "2" };
  assert.equal(countText(claim({ rounds: [ref(1)], against: [ref(1, second)], text: "" })), "Won 1 round, lost 1 round");
  assert.equal(countText(claim({ official_map: null, rounds: [ref(1)], against: [ref(1, second)], text: "" })), "Won 1 round, lost 1 round");
  assert.equal(countText(claim({ official_map: null, kind: "first_kills", player: "Juno", rounds: [ref(1), ref(2, second)], text: "" })), "Ascent 1, Ascent 2");
});

test("only what two sources disagree about is asked, and not what a person has answered", () => {
  const ask = (more, others = [], kinds = ["rounds_won", "first_kills"]) => questions({
    rounds: [round(1, more), ...others], claims: kinds.map((kind) => claim({ kind, left_out: [ref(1, { reason: "they disagree" })] })),
  })[0]?.ask;
  const differs = (...differences) => ({ official: { differences } });
  assert.deepEqual(ask(differs("The app read KOI as the winner, but in the official record Fnatic won")), ["winner"]);
  assert.deepEqual(ask(differs("The app read the score KOI 1, Fnatic 0 after this round, but in the official record it is KOI 0, Fnatic 1")), ["winner"]);
  assert.deepEqual(ask(differs("A person puts Fnatic on attack, but in the official record they were on defense")), ["side"]);
  assert.deepEqual(ask(differs("Juno: the app counted 1 kill, the official record 2")), ["kills"]);
  assert.deepEqual(ask({}), ["winner", "side", "kills"]);
  assert.deepEqual(ask({ read: { winner: "opponent" } }), ["side", "kills"]);
  assert.equal(ask({ reviewed: true }), undefined);
  assert.deepEqual(ask({ reviewed: true, winner: null }), ["winner"]);
  // Another recording of the map, which no count names.
  const other = round(1, { map_game_id: "2", side: "defense" });
  assert.deepEqual(ask({}, [other]), ["side"]);
  const part = { rounds: [round(1), other], claims: [claim({ left_out: [ref(1, { reason: "two recordings of it disagree" })] })] };
  assert.match(savedText(part, "2:1"), /use another recording of round 1 on Ascent. It is still not in every count: two recordings/);
});

test("a team follows the player's name until it is chosen by hand, and typing a name again changes nothing", () => {
  const players = [{ name: "Juno", team: "target_team" }, { name: "Vesper", team: "opponent" }, { name: "Quill", team: null }];
  const before = { killer: "Juno", victim: "Quill", killer_role: "target_team", victim_role: null };
  const change = (typed, from = before) => killChange(from, killFields(from, typed, players));
  assert.deepEqual(change({ killer: " vesper " }), { killer: "vesper", killer_role: "opponent" });
  assert.deepEqual(change({ killer: "Vesper", killer_role: "target_team" }), { killer: "Vesper" });
  assert.deepEqual(change({ killer: "Nobody" }), { killer: "Nobody" });
  assert.deepEqual(change({ killer: "Juno " }), {});
  assert.deepEqual(change({}), {});
  const none = { killer: null, victim: null, killer_role: null, victim_role: null };
  assert.deepEqual(change({ killer: "Vesper", victim: "New" }, none), { killer: "Vesper", victim: "New", killer_role: "opponent", victim_role: "target_team" });
});

test("a change that somebody else mixed into is noticed", () => {
  const before = round(1, { read: {}, kills: [kill(), kill({ key: "kill:5000:Pike", id: "l" })] });
  const winner = { ...before, winner: "opponent", read: { winner: "target_team" } };
  const own = (after, key = before.key, change = { winner: "opponent" }, from = before) => onlyThisChange(from, after, key, change);
  assert.equal(own(winner), true);
  assert.equal(own({ ...winner, side: "defense" }), false);
  assert.equal(own({ ...winner, winner: "target_team" }), false);
  assert.equal(own({ ...winner, kills: [kill({ killer: "Dune" }), before.kills[1]] }), false);
  assert.equal(own({ ...winner, reviewed: true }), false);
  assert.equal(own({ ...before, state: "new" }, before.key, { complete: true }), false);
  assert.equal(own({ ...before, reviewed: true }, before.key, { complete: true }), true);
  assert.equal(own(winner, before.key, { winner: "opponent" }, { ...before, reviewed: true }), true);
  const named = (killer) => ({ ...before, kills: [kill({ killer, corrected: true }), before.kills[1]] });
  assert.equal(own(named("Oslo"), kill().key, { killer: "Oslo" }), true);
  assert.equal(own(named("Dune"), kill().key, { killer: "Oslo" }), false);
  assert.equal(own({ ...before, kills: [before.kills[1]], rejected_kills: [{ key: kill().key }] }, kill().key, { rejected: true }), true);
  assert.equal(own(before, kill().key, null, named("Oslo")), true);
  assert.equal(own(before, before.key, null, winner), true);
  assert.equal(own(undefined), false);
});

test("taking an answer back brings back what was there, also an earlier correction", () => {
  const fresh = round(1, { read: {} });
  assert.deepEqual(changeBack(fresh, "round:1", { winner: "opponent", side: "attack" }), { winner: null, side: null });
  assert.deepEqual(changeBack(round(1, { read: { winner: "opponent" } }), "round:1", { winner: "opponent" }), { winner: "target_team" });
  assert.deepEqual(changeBack(fresh, "round:1", { complete: true }), { complete: null });
  assert.equal(changeBack(fresh, kill().key, { rejected: true }), null);
  const corrected = round(1, { read: {}, kills: [kill({ corrected: true, read: {} })] });
  assert.deepEqual(changeBack(corrected, kill().key, { killer: "Dune" }), { killer: "Juno" });
  assert.deepEqual(changeBack(corrected, kill().key, { rejected: true }), { rejected: null });
  // An undo is taken back by saying again what was said.
  const read = { killer: "Dune", victim: "Quill", killer_role: "opponent", victim_role: "opponent" };
  assert.deepEqual(changeBack(round(1, { kills: [kill({ corrected: true, read })] }), kill().key, null), { killer: "Juno", killer_role: "target_team" });
  assert.deepEqual(changeBack(corrected, kill().key, null), { killer: "Juno", victim: "Quill", killer_role: "target_team", victim_role: "opponent" });
  assert.deepEqual(changeBack(round(1, { kills: [], rejected_kills: [{ key: kill().key }] }), kill().key, null), { rejected: true });
  assert.deepEqual(changeBack(round(1, { read: { side: "defense" }, reviewed: true }), "round:1", null), { side: "attack", complete: true });
  assert.deepEqual(changeBack(round(1, { read: { side: "defense" } }), "round:1", { side: null }), { side: "attack" });
});

test("a form says what the report has now, also when its kill is gone", () => {
  const now = (more) => killNow(round(1, more), kill().key, (row) => row.killer);
  assert.equal(now({}), "Juno");
  assert.equal(now({ kills: [], rejected_kills: [{ key: kill().key }] }), "this kill did not happen");
  assert.equal(now({ kills: [] }), "this kill is not in the round");
});

test("what only a newer app knows is left out and counted", () => {
  const known = { claims: [claim()], findings: { rounds: [], highlights: [], others: [{ unit: "rounds" }] } };
  assert.equal(withoutNewKinds(known).part, known);
  const { part, left } = withoutNewKinds({ claims: [claim(), { kind: "plants" }], findings: { highlights: [{ unit: "plants" }], others: [{ unit: "deaths" }] } });
  assert.deepEqual([left, part.claims.length, part.findings.highlights.length, part.findings.others.length], [2, 1, 0, 1]);
  assert.equal(withoutNewKinds({ rounds: [] }).left, 0);
});

test("the short reason why nothing stands out follows the numbers of the report", () => {
  const says = (counted, maps, compared) => whyNothing({ counted, maps, compared }).split(": ")[1];
  assert.equal(says(0, 0, 0), "no round can be counted yet.");
  assert.equal(says(20, 1, 0), "all rounds that count are from one map.");
  assert.equal(says(60, 3, 7), "luck could explain every result with enough rounds.");
  assert.equal(says(6, 2, 0), "there is too little to tell a habit from luck.");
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

test("a newer reader is offered for the maps that the report lists, and before that for the one a notice names", () => {
  const has = (part, label) => mapsToReadAgain({ rounds: [round(1, { map_label: label })], ...part }).length === 1;
  const part = { unknowns: ["Ascent: a person corrected this map, so it keeps its readings. A newer version of the reader exists."] };
  assert.equal(has(part, "Ascent"), true);
  assert.equal(has(part, "Asc"), false);
  assert.equal(has({ unknowns: ["Ascent: no kills were read."] }, "Ascent"), false);
  assert.equal(has({ ...part, read_again: [] }, "Ascent"), false);
  assert.deepEqual(mapsToReadAgain({ read_again: [{ map_game_id: "7", map_label: "Bind" }] }), [{ map_game_id: "7", map_label: "Bind" }]);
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

test("whoever confirms a round also says the side that it got from somewhere else", () => {
  const round = { key: "round:1", side: "attack", side_from: "half" };
  assert.deepEqual(confirmation(round), { complete: true, side: "attack" });
  assert.deepEqual(confirmation({ ...round, side_from: undefined }), { complete: true });
  assert.deepEqual(changeToKeep({ key: round.key, text: "" }, { round }), { complete: true, side: "attack" });
});

test("a moment in a clip becomes a moment in the recording only when the place of the clip is known", () => {
  const round = { round_number: 2, start_ms: 3_000, end_ms: 9_000, clip_starts: { end: 5_017, kill: 0 } };
  assert.equal(momentInClip(round, "end", 1.2345), 6_252);
  assert.equal(momentInClip(round, "kill", 0), 0);
  for (const [other, sha, seconds] of [[round, "other", 1], [round, "toString", 1], [round, "end", NaN], [{ ...round, clip_starts: undefined }, "end", 1]]) {
    assert.equal(momentInClip(other, sha, seconds), null);
  }
  assert.deepEqual([hasClipTimes(round), hasClipTimes({ clip_starts: {} }), hasClipTimes({})], [true, false, false]);
  for (const ms of [0, 7, 6_252, 59_999, 3_600_000, 3_725_040]) assert.equal(timeFromText(timeText(ms)), ms);
  assert.match(timeProblem(momentInClip(round, "end", 3.99), round), /Give a time in it/);
  assert.equal(timeProblem(momentInClip(round, "end", 3.9), round), null);
});

test("which kill came first is asked last, alone, and not again after I can't tell", () => {
  const early = kill();
  const late = kill({ key: "kill:4000:Juno", id: "l", timestamp_ms: 4000 });
  const round = { key: "round:4500", map_game_id: "1", official_map: "Ascent", round_number: 1, winner: "opponent", side: "attack", reviewed: true, read: {},
    kills: [early, late], rejected_kills: [], can_be_first: [early.key, late.key], asks_first: true, first_said: null };
  const left = { map_game_id: "1", official_map: "Ascent", round_number: 1, clip: sha, reason: "late" };
  const part = (more, kinds = ["first_kills"]) => ({ rounds: [{ ...round, ...more }], claims: kinds.map((kind) => (
    { kind, official_map: "Ascent", side: "attack", rounds: [], against: [], left_out: [left] })) });
  const asked = (...given) => questions(part(...given)).map((row) => row.ask);
  assert.deepEqual(asked({}), [["first"]]);
  assert.deepEqual(asked({ reviewed: false }), [["first"]]);
  assert.deepEqual(asked({ side: null }), [["side"]]);
  assert.deepEqual(asked({ asks_first: false, reviewed: false }), [["kills"]]);
  assert.deepEqual(firstKillChoices(round), [early, late]);
  const cannotTell = new Set([orderId(round)]);
  assert.deepEqual(questions(part({}), cannotTell), []);
  // With another kill to choose from it is another question, and the side is still asked for.
  assert.equal(questions(part({ can_be_first: [early.key] }), cannotTell).length, 1);
  assert.equal(questions(part({ side: null }), cannotTell).length, 1);

  const said = { ...round, first_said: late.key, asks_first: false };
  assert.equal(onlyThisChange(round, said, round.key, { first: late.key }), true);
  assert.equal(onlyThisChange(round, said, round.key, { first: early.key }), false);
  assert.equal(onlyThisChange(round, said, round.key, { complete: true }), false, "somebody else said it");
  assert.equal(onlyThisChange(said, round, round.key, { first: null }), true);
  assert.deepEqual(changeBack(round, round.key, { first: late.key }), { first: null });
  assert.deepEqual(changeBack(said, round.key, { first: early.key }), { first: late.key });
  assert.deepEqual(changeBack(said, round.key, null), { complete: true, first: late.key });
  assert.equal(changeToKeep({ key: round.key, about: "first", text: "" }, { round }), null);
});
