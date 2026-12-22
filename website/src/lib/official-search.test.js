import test from "node:test";
import assert from "node:assert/strict";

import { matchParts, needsChoice, searchStep } from "./official-search.js";

test("the page says that it looks for the match only while the analyzer searches", () => {
  const source = (stage) => ({ stages: [{ key: "scoreboard_readings", status: "running" }, { key: "official_match", error: null, ...stage }] });
  assert.equal(searchStep(source({ status: "running", detail: "0 of 2 matches checked." }))?.detail, "0 of 2 matches checked.");
  assert.ok(searchStep(source({ status: "running", detail: "" })), "a search that has nothing to count yet");
  for (const quiet of [{ status: "running" }, { status: "running", detail: null }, { status: "pending" }, { status: "completed" }]) {
    assert.equal(searchStep(source(quiet)), undefined, JSON.stringify(quiet));
  }
  assert.equal(searchStep({ stages: [] }), undefined);
});

test("a recording asks for a choice when any of its maps has no match but some to choose from", () => {
  const match = { series_id: "9", ordinal: 1 };
  const [has, asks, none] = [{ match, closest: [match] }, { match: null, closest: [match] }, { match: null, closest: [] }];
  assert.deepEqual([has, asks, none, null, undefined].map(needsChoice), [false, true, false, false, false]);
  const several = (...maps) => ({ reason: null, match: null, closest: [], maps });
  assert.equal(needsChoice(several(has, asks)), true);
  assert.equal(needsChoice(several(has, none)), false);
  assert.deepEqual(matchParts(several(has, none)), [has, none]);
  assert.deepEqual(matchParts(asks), [asks]);
});
