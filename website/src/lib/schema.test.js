import test from "node:test";
import assert from "node:assert/strict";

import { isDossier, isReviewQueue, isWorkflowBatch } from "./schema.js";

test("workflow payload guards reject partial transport data", () => {
  assert.equal(isWorkflowBatch({ id: "batch-1" }), false);
  assert.equal(isWorkflowBatch({
    id: "batch-1",
    status: "processing",
    progress: 50,
    target_team: "Fnatic",
    meta_window_id: "stage-1",
    sources: [],
    map_games: [],
  }), true);
  assert.equal(isReviewQueue({ critical_count: 1, items: [{ key: "review-1" }] }), true);
  assert.equal(isReviewQueue({ critical_count: 1, items: [{}] }), false);
  assert.equal(isDossier({
    target_team: "Fnatic",
    meta_window_id: "stage-1",
    emergency_brief: {},
    map_playbooks: [],
    pattern_library: {},
    round_explorer: {},
    unknowns: [],
  }), true);
  assert.equal(isDossier({ target_team: "Fnatic" }), false);
});
