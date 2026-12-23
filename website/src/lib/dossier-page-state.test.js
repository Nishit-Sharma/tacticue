import test from "node:test";
import assert from "node:assert/strict";
import {
  appRoundsPlace, clipStartSeconds, clock, emptyPatternText, isPartlyRead, isPlainClick, killCountText, mapGroups, missingLines, noKillsReason, recordingNotes,
  followRoundLink, patternState, placeAfterMove, reportState, resultState, roundIdFromHash, roundsByMap, roundTimesText, scoreText, winnerText,
} from "../app/dossier/[team]/page-state.js";

const withheld = "Tactical patterns unavailable until per-kind Round coverage is reviewed";
const dossier = (unknowns, rounds = [{}]) => ({ pattern_library: { claims: [], unknowns }, round_explorer: { rounds } });

test("an empty pattern card reports a negative finding only after patterns were evaluated", () => {
  const nothing = "No repeated pattern found.";
  const text = (value) => emptyPatternText(patternState(value), "Counterplay", nothing);
  assert.equal(text(dossier([])), nothing);
  assert.match(text(dossier([withheld])), /full review/);
  for (const value of [dossier([withheld], []), dossier(["Deep analysis is still running"]), dossier([], []), {}, null]) {
    assert.match(text(value), /not checked yet/);
  }
});

test("strengths and weaknesses are a finding only where a reviewed round was compared", () => {
  const text = (value) => emptyPatternText(resultState(value), "Strengths", "No evidence-backed strengths.");
  for (const value of [dossier([withheld], []), {}, null]) {
    assert.equal(text(value), "Strengths: not checked yet. There are no finished round reviews to compare.");
  }
  assert.equal(text(dossier([withheld])), "No evidence-backed strengths.");
});

test("a report without any round says so, and one with missing maps names them first", () => {
  const app = (rounds, more = {}) => ({ partial: true, round_explorer: { rounds: [] }, machine_read_rounds: { rounds, unknowns: [], ...more } });
  assert.equal(reportState(app([])).text, "No rounds saved");
  assert.equal(reportState({ ...app([]), partial: false }).tone, "partial");
  assert.equal(reportState(app([{}], { maps_not_read: ["Lotus was not read."] })).alerts[0], "Lotus was not read.");
  const gone = { results_missing: "The saved results are missing." };
  assert.deepEqual(reportState({ ...app([]), ...gone }).alerts, ["The saved results are missing."]);
  assert.equal(reportState({ ...app([{}]), ...gone }).alerts[0], "The saved results are missing.");
  assert.equal(reportState(app([{}])).text, "Partial dossier");
  assert.deepEqual(reportState({ ...app([{}]), partial: false }), { text: "Ready", tone: "ready", alerts: [] });
});

test("only generated round anchors are read from the page address", () => {
  assert.equal(roundIdFromHash("#round-5b-22-31"), "round-5b-22-31");
  for (const hash of ["", "#brief", "#100%", "#round-%", "#round-%5b", "#round-"]) assert.equal(roundIdFromHash(hash), null);
});

test("only a plain left click on a round link stays in the page", () => {
  const click = { button: 0, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false };
  assert.equal(isPlainClick(click), true);
  for (const change of [{ metaKey: true }, { ctrlKey: true }, { shiftKey: true }, { altKey: true }, { button: 1 }]) {
    assert.equal(isPlainClick({ ...click, ...change }), false, JSON.stringify(change));
  }
});

test("maps without an official match are a group after the others", () => {
  const rounds = [appRound({ map_game_id: "2" }), appRound({ map_game_id: "1" }), appRound({ map_game_id: "2", round_number: 5 })];
  const ids = (part) => Object.values(mapGroups(part)).map((maps) => maps.map(([first]) => first.map_game_id));
  assert.deepEqual(ids({ rounds, unknown_match: { text: "Not known.", map_game_ids: ["2"] } }), [["1"], ["2"]]);
  // A report from before this group has only maps with a match.
  assert.deepEqual(ids({ rounds }), [["2", "1"], []]);
});

const appRound = (change = {}) => ({
  map_game_id: "1", official_map: "Ascent", map_label: "Ascent", recording: "map.mp4", target_team: "FNATIC", opponent: "Movistar KOI",
  round_number: 4, side: "attack", winner: "opponent", score_after: { target_team: 3, opponent: 1 },
  start_ms: 354988, live_start_ms: 383617, resolution_ms: 499600, end_ms: 499600, kills: [], unknowns: [], ...change,
});

test("a round the app read names both teams, and says unknown for what was not read", () => {
  assert.equal(winnerText(appRound()), "Movistar KOI won");
  assert.equal(winnerText(appRound({ winner: "target_team" })), "FNATIC won");
  assert.equal(winnerText(appRound({ winner: null })), "Winner unknown");
  assert.equal(scoreText(appRound()), "FNATIC 3 : 1 Movistar KOI");
  assert.equal(scoreText(appRound({ score_after: { target_team: 0, opponent: 0 } })), "FNATIC 0 : 0 Movistar KOI");
  assert.equal(scoreText(appRound({ score_after: null })), "Score unknown");
  assert.equal(killCountText([]), "No kills read");
  assert.equal(killCountText([{}]), "1 kill");
  assert.equal(killCountText([{}, {}]), "2 kills");
});

test("a map without any kills shows its own reason, and only when the reason can be placed", () => {
  const reason = "Ascent: no kills were read, because the ten players of this map are not known.";
  const part = (rounds, unknowns = ["Ascent: The last score read is 1-1.", reason]) => ({ rounds, unknowns });
  const ascent = [appRound(), appRound({ round_number: 5 })];
  assert.equal(noKillsReason(part(ascent), ascent), reason);
  assert.equal(noKillsReason(part(ascent, []), ascent), null);
  const read = [appRound(), appRound({ round_number: 5, kills: [{}] })];
  assert.equal(noKillsReason(part(read), read), null);
  const bind = [appRound({ map_game_id: "2", official_map: "Bind", map_label: "Bind" })];
  assert.equal(noKillsReason(part([...ascent, ...bind]), bind), null);
  // With two maps of one name, each has its own label, and a map without any round has one too.
  const label = "Ascent in map.mp4 from 0:01:02 to 0:01:34";
  const elsewhere = reason.replace("Ascent", label);
  assert.equal(noKillsReason(part(ascent, [elsewhere]), ascent), null);
  const second = [appRound({ map_game_id: "2", map_label: label })];
  assert.equal(noKillsReason(part([...ascent, ...second], [elsewhere]), second), elsewhere);
  assert.equal(noKillsReason(part([...ascent, ...second], [elsewhere]), ascent), null);
});

test("what was not read from a recording is said once, by name only beside another recording", () => {
  const text = "The Spike was not read from this recording yet. Run the recording again to add it.";
  const notes = (screen_readings, rounds = [appRound(), appRound({ round_number: 5 })]) => recordingNotes({ rounds, screen_readings });
  for (const none of [undefined, null, []]) assert.deepEqual(notes(none), []);
  assert.deepEqual(notes([{ recording: "map.mp4", text }]), [text]);
  assert.deepEqual(notes([{ recording: "map.mp4", text }], [appRound(), appRound({ recording: "two.mp4" })]), [`map.mp4: ${text}`]);
  assert.deepEqual(notes([{ recording: "map.mp4", text }, { recording: "two.mp4", text }]), [`map.mp4: ${text}`, `two.mp4: ${text}`]);
});

const notice = (kind, line, text) => ({ kind, line, text });
const read = (round_number, notices, partly_read = true) => (
  appRound({ round_number, notices, unknowns: notices.map((row) => row.text), partly_read }));

test("every notice of a map's rounds is in exactly one line, in time order", () => {
  const gone = (at) => notice("after_end_not_shown", "Scoreboard gone right after the round", `Gone from ${at}.`);
  const unread = (at) => notice("killfeed_row_unread", "A kill line could not be read", `Not read at ${at}`);
  const rounds = [
    read(1, [gone("0:01")], false), read(2, []),
    // The kind of a newer analysis, and a notice without any kind.
    read(3, [unread("0:03"), gone("0:04"), notice("something_new", null, "A new thing at 0:05.")]),
    read(4, [notice(null, null, "Words only.")]),
    read(5, [gone("0:06"), notice("something_new", null, "A new thing at 0:07."), unread("0:08"), unread("0:09")]),
  ];
  const lines = missingLines(rounds);
  assert.deepEqual(lines.map((line) => [line.text, line.rounds.map((round) => round.round_number)]), [
    ["Scoreboard gone right after the round", [1, 3, 5]],
    ["A kill line could not be read", [3, 5]],
    ["A new thing at 0:05", [3]],
    ["Words only", [4]],
    ["A new thing at 0:07", [5]],
  ]);
  for (const round of rounds) {
    for (const row of round.notices) {
      const found = lines.filter((line) => line.key === (row.line ? `kind:${row.kind}:${row.line}` : `text:${row.text}`));
      assert.equal(found.length, 1, row.text);
      assert.ok(found[0].rounds.includes(round), row.text);
    }
  }
  assert.deepEqual(rounds.map(isPartlyRead), [false, true, true, true, true]);
});

test("only the rounds whose notice is about kills are in a line that says so", () => {
  const end = (line, text) => notice("round_end_not_shown", line, text);
  const [plain, kills] = ["End of the round unknown", "End of the round unknown, kills may be missing"];
  const lines = missingLines([read(1, [end(plain, "One.")]), read(2, [end(kills, "Two.")]), read(3, [end(kills, "Three.")])]);
  assert.deepEqual(lines.map((line) => [line.text, line.rounds.map((round) => round.round_number)]), [[plain, [1]], [kills, [2, 3]]]);
  assert.equal(new Set(lines.map((line) => line.key)).size, 2);
});

// The parts of a browser window that the two functions use, with its history.
function browser(links) {
  const entries = [{ state: { router: "kept" }, hash: "" }];
  let at = 0;
  const view = {
    focused: null,
    document: { getElementById: (id) => (links[id] ? { hash: links[id], focus: () => { view.focused = id; } } : null) },
    history: {
      get state() { return entries[at].state; },
      replaceState: (state) => { entries[at] = { ...entries[at], state }; },
      pushState: (state, _title, hash) => { entries.splice(at + 1, Infinity, { state, hash }); at += 1; },
    },
    location: { get hash() { return entries[at].hash; } },
    open: (id) => { view.focused = id; },
    go: (steps) => {
      const old = `http://127.0.0.1/dossier/Fnatic${entries[at].hash}`;
      at += steps;
      placeAfterMove(view, old, view.open);
    },
  };
  return view;
}

test("Back puts the focus on the link that was followed, and Forward on the round", () => {
  const view = browser({ first: "#round-1", second: "#round-1", third: "#round-2" });
  followRoundLink(view, "second", "round-1", view.open);
  assert.equal(view.focused, "round-1");
  followRoundLink(view, "third", "round-2", view.open);
  for (const [steps, focused] of [[-1, "third"], [-1, "second"], [1, "round-1"], [1, "round-2"], [-1, "third"]]) {
    view.go(steps);
    assert.equal(view.focused, focused);
  }
  view.go(-1);
  assert.equal(view.history.state.router, "kept");
  // Back from another part of the page, which no round link led to.
  view.history.pushState(null, "", "#brief");
  view.focused = "brief";
  view.go(-1);
  assert.equal(view.focused, "brief");
});

test("a report of an older analysis has no lines and keeps the badge of every round with a notice", () => {
  const rounds = [appRound({ unknowns: ["The scoreboard is not on screen right after this round."] }), appRound({ round_number: 5 })];
  assert.deepEqual(missingLines(rounds), []);
  assert.deepEqual(rounds.map(isPartlyRead), [true, false]);
});

test("the times of a round never pass the last moment seen off as its end", () => {
  assert.equal(roundTimesText(appRound()), "Live from 0:06:23 to 0:08:19.");
  assert.equal(roundTimesText(appRound({ resolution_ms: null })), "Live from 0:06:23, end unknown. Last seen at 0:08:19.");
  assert.equal(
    roundTimesText(appRound({ live_start_ms: null })), "First seen at 0:05:54, start of play unknown. Ended at 0:08:19.",
  );
  assert.equal(
    roundTimesText(appRound({ live_start_ms: null, resolution_ms: null })),
    "Seen from 0:05:54 to 0:08:19. Start of play and end unknown.",
  );
  assert.equal(clock(3_723_999), "1:02:03");
  assert.equal(clock(null), "unknown");
});

test("a clip starts two seconds before its kill and never before the clip itself", () => {
  assert.equal(clipStartSeconds({ timestamp_ms: 55022, clip_start_ms: 52052 }), 0.97);
  assert.equal(clipStartSeconds({ timestamp_ms: 1000, clip_start_ms: 0 }), 0);
});

test("rounds the app read are grouped by map and recording in the order they came", () => {
  const rounds = [appRound(), appRound({ round_number: 5 }), appRound({ map_game_id: "2", official_map: "Bind" })];
  assert.deepEqual(roundsByMap(rounds).map((rows) => rows.map((row) => [row.official_map, row.round_number])), [
    [["Ascent", 4], ["Ascent", 5]], [["Bind", 4]],
  ]);
  assert.deepEqual(roundsByMap([]), []);
});

test("rounds the app read lead the page only while nothing is reviewed", () => {
  const report = (reviewed, part) => ({ round_explorer: { rounds: reviewed }, machine_read_rounds: part });
  const part = { rounds: [appRound()], unknowns: [] };
  assert.equal(appRoundsPlace(report([], part)), "first");
  assert.equal(appRoundsPlace(report([{}], part)), "after_reviewed");
  assert.equal(appRoundsPlace(report([], { rounds: [], unknowns: ["No layout"] })), "first");
  for (const empty of [undefined, { rounds: [], unknowns: [] }]) assert.equal(appRoundsPlace(report([], empty)), null);
});
