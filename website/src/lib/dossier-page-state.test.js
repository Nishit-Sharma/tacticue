import test from "node:test";
import assert from "node:assert/strict";
import {
  appRoundsPlace, clipStartSeconds, clock, emptyPatternText, isPlainClick, killCountText, noKillsReason, patternState, roundIdFromHash,
  roundsByMap, roundTimesText, scoreText, winnerText,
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

const appRound = (change = {}) => ({
  map_game_id: "1", official_map: "Ascent", recording: "map.mp4", target_team: "FNATIC", opponent: "Movistar KOI",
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
  const bind = [appRound({ map_game_id: "2", official_map: "Bind" })];
  assert.equal(noKillsReason(part([...ascent, ...bind]), bind), null);
  const elsewhere = reason.replace("Ascent:", "Ascent in other.mp4:");
  assert.equal(noKillsReason(part(ascent, [elsewhere]), ascent), null);
  const second = [appRound({ map_game_id: "2" })];
  assert.equal(noKillsReason(part([...ascent, ...second]), ascent), null);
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
