import assert from "node:assert/strict";
import test from "node:test";
import { GET } from "../app/api/workflow/batches/route.js";
import { batchHref, batchStateText, batchTone, countRecordings, dossierHref, recordingsText, windowText } from "./batch-state.js";
import { isBatchList } from "./schema.js";

const count = (...statuses) => countRecordings(statuses.map((status) => ({ status })));

test("every state of a batch has plain words, and a batch without one finished recording is not partly done", () => {
  const text = (status, recordings) => [batchStateText(status, recordings), batchTone(status, recordings)];
  assert.deepEqual(text("pending", count("pending")), ["Waiting", "pending"]);
  assert.deepEqual(text("processing", count("running")), ["Running", "processing"]);
  assert.deepEqual(text("completed", count("completed")), ["Done", "completed"]);
  assert.deepEqual(text("failed", count("completed")), ["Failed", "failed"]);
  assert.deepEqual(text("partial", count("completed", "failed")), ["Partly done", "partial"]);
  assert.deepEqual(text("partial", count("failed", "failed")), ["Failed", "failed"]);
  assert.equal(batchStateText("new", count()), "State unknown");
});

test("recordings are counted as done, failed or neither", () => {
  assert.equal(recordingsText(count("running")), "0 of 1 recording done");
  assert.equal(recordingsText(count("completed", "failed", "pending")), "1 of 3 recordings done, 1\u00a0failed");
});

test("the links and the patch and stage come out of the saved batch", () => {
  assert.equal(windowText("patch-a&stage-2@2025-07-16:fnatic:71"), "patch-a × stage-2");
  assert.equal(windowText(""), "");
  assert.equal(batchHref("a b"), "/upload?batch=a%20b");
  assert.equal(dossierHref({ target_team: "a/b", target_team_name: "", meta_window_id: "p&s@1" }), "/dossier/a%2Fb?meta_window_id=p%26s%401");
});

test("a list with an unreadable batch is accepted, and one with a missing part is not", () => {
  const batch = { id: "1", started_at_ms: 1, readable: true, status: "completed", target_team: "a", target_team_name: "A",
    meta_window_id: "", recordings: { total: 1, done: 1, failed: 0 }, has_dossier: false };
  assert.ok(isBatchList({ total: 2, items: [batch, { id: "2", started_at_ms: 1, readable: false }] }));
  assert.ok(isBatchList({ total: 0, items: [] }));
  for (const key of Object.keys(batch)) assert.ok(!isBatchList({ total: 1, items: [{ ...batch, [key]: undefined }] }), key);
  assert.ok(!isBatchList({ items: [] }));
  assert.ok(!isBatchList({}));
});

test("the list asks the analyzer for as many batches as the page does, and says when it does not run", async (t) => {
  let asked;
  const fetch = t.mock.method(globalThis, "fetch", async (url) => { asked = new URL(url); return Response.json({ items: [], total: 0 }); });
  const get = () => GET(new Request("http://localhost/api/workflow/batches?limit=25"));
  assert.deepEqual(await (await get()).json(), { items: [], total: 0 });
  assert.equal(asked.pathname + asked.search, "/workflow/batches?limit=25");
  fetch.mock.mockImplementation(async () => { throw new TypeError("fetch failed"); });
  const refused = await get();
  assert.equal(refused.status, 503);
  assert.match((await refused.json()).detail, /not running/);
});
