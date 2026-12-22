import test from "node:test";
import assert from "node:assert/strict";

import { searchStep } from "./official-search.js";

test("the page says that it looks for the match only while the analyzer searches", () => {
  const source = (stage) => ({ stages: [{ key: "scoreboard_readings", status: "running" }, { key: "official_match", error: null, ...stage }] });
  assert.equal(searchStep(source({ status: "running", detail: "0 of 2 matches checked." }))?.detail, "0 of 2 matches checked.");
  assert.ok(searchStep(source({ status: "running", detail: "" })), "a search that has nothing to count yet");
  for (const quiet of [{ status: "running" }, { status: "running", detail: null }, { status: "pending" }, { status: "completed" }]) {
    assert.equal(searchStep(source(quiet)), undefined, JSON.stringify(quiet));
  }
  assert.equal(searchStep({ stages: [] }), undefined);
});
