import assert from "node:assert/strict";
import test from "node:test";
import { coverageText, decisionText, formatTime, itemForHash, noEvidenceText, placeText } from "../app/review/page-state.js";

test("times read like the titles, also past an hour", () => {
  assert.equal(formatTime(487_900), "8:07");
  assert.equal(formatTime(3_599_999), "59:59");
  assert.equal(formatTime(4_087_000), "1:08:07");
  assert.equal(formatTime(null), "Time unknown");
});

test("an item names its round by number, and a span its start, end and frames", () => {
  assert.equal(placeText({ map_game_id: 2, round_id: 37, round_number: 4 }), "Map Game 2 · Round 4");
  assert.equal(placeText({ map_game_id: 2, round_id: null, round_number: null }), "Map Game 2");
  assert.equal(placeText({ map_game_id: 1, start_ms: 61_000, end_ms: 73_001, frame_count: 21 }), "Map Game 1 · 1:01 to 1:13 · 21 frames");
  assert.equal(placeText({ map_game_id: 1, start_ms: 61_000, end_ms: 61_001, frame_count: 1 }), "Map Game 1 · 1:01 · 1 frame");
});

test("a link that names either entry of a kill finds the kill", () => {
  const items = [{ key: "a", keys: ["a"] }, { key: "kill", keys: ["kill", "detection"] }, { key: "old" }];
  assert.equal(itemForHash(items, "#kill"), items[1]);
  assert.equal(itemForHash(items, "#detection"), items[1]);
  assert.equal(itemForHash(items, "#old"), items[2]);
  assert.equal(itemForHash(items, "#other"), undefined);
  assert.equal(itemForHash(items, ""), undefined);
});

test("only an item someone can settle asks for evidence it lacks", () => {
  assert.equal(noEvidenceText({ kind: "vision_coverage", not_correctable: "Nothing to correct." }), null);
  assert.match(noEvidenceText({ kind: "critical_boundary", not_correctable: null }), /Check the recording at this time/);
  assert.equal(noEvidenceText({ kind: "vision_observation", not_correctable: "Not reviewed." }), "No clip or picture was saved for this.");
});

test("a part someone already decided says so, and an undecided one says nothing", () => {
  assert.equal(decisionText("reject"), "Already rejected");
  assert.equal(decisionText("edit"), "Already corrected");
  assert.equal(decisionText(null), null);
  assert.equal(coverageText("visible"), "On screen");
  assert.equal(coverageText("hidden"), "Not clearly on screen");
});
