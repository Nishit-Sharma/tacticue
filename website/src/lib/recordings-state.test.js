import assert from "node:assert/strict";
import test from "node:test";
import { isRecordingList, mapsText, recordingsSummary } from "./recordings-state.js";

const row = (state, more) => ({ source_id: 1, name: "a.mp4", state, text: "In the report.", left_out: false, added_at_ms: 1, maps: [], ...more });

test("the summary counts every state and leaves none out", () => {
  assert.equal(recordingsSummary([row("in_report")]), "1 recording: 1 in the report");
  assert.equal(recordingsSummary([row("left_out"), row("in_report"), row("failed"), row("in_report")]), "4 recordings: 2 in the report, 1 failed, 1 left out");
  assert.equal(mapsText([{ official_map: "Bind", opponent: "Paper Rex" }, { official_map: "Haven", opponent: "KRÜ" }]), "Bind vs Paper Rex, Haven vs KRÜ");
});

test("a list that cannot be shown right is refused, and an older app that sends none is not", () => {
  assert.ok([undefined, null, [], [row("in_report"), row("failed", { source_id: null })]].every(isRecordingList));
  assert.ok(![{}, [null], [row(1)], [row("failed", { maps: [{}] })], [row("failed", { left_out: 1 })]].some(isRecordingList));
});
