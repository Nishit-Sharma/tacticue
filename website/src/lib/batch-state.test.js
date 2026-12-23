import assert from "node:assert/strict";
import test from "node:test";
import { GET } from "../app/api/workflow/batches/route.js";
import { askAgainIn, asksForBatchAgain, batchHref, batchStateText, batchTone, countRecordings, dossierHref, finishedText, focusAfterList, keptMapsText, isFinished, listedDossierHref, recordingsText, sourceNote, sourceStateText, windowText } from "./batch-state.js";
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

test("a recording without saved rounds or with missing maps never reads as done", () => {
  const whole = { status: "completed", stopped: null, no_rounds: null };
  const empty = { ...whole, no_rounds: "No scoreboard was found." };
  const part = { ...whole, stopped: { text: "Haven was read to its end." } };
  const shown = (status, ...sources) => {
    const recordings = countRecordings(sources);
    return [batchStateText(status, recordings), batchTone(status, recordings), recordingsText(recordings)];
  };
  assert.deepEqual(shown("completed", empty), ["Finished, no rounds saved", "partial", "0 of 1 recording done, 1\u00a0without rounds"]);
  assert.deepEqual(shown("completed", whole, empty), ["Partly done", "partial", "1 of 2 recordings done, 1\u00a0without rounds"]);
  assert.deepEqual(shown("partial", part), ["Partly done", "partial", "0 of 1 recording done, 1\u00a0read in part"]);
  assert.deepEqual([whole, empty, part].map(sourceNote), [null, "No scoreboard was found.", "Haven was read to its end."]);
  assert.deepEqual([whole, empty, part].map(sourceStateText), ["completed", "finished, no rounds saved", "read in part"]);
});

test("a run that saved no map names what the report has from another one", () => {
  const batch = (row, more = {}) => ({ status: "partial", map_games: [], sources: [row], ...more });
  const has = { report_has: ["Ascent", "Bind"] };
  assert.equal(keptMapsText(batch(has)), "This run saved no map. The report has Ascent and Bind from another run.");
  assert.equal(keptMapsText(batch({ report_has: [], results_missing: true })), "The saved results are missing from the app's data folder.");
  for (const other of [batch({}), batch(has, { map_games: [{ id: 1 }] }), batch(has, { status: "processing" })]) assert.equal(keptMapsText(other), null);
});

test("the links and the patch and stage come out of the saved batch", () => {
  assert.equal(windowText({ meta_window_id: "patch-a&stage-2@2025-07-16:fnatic:71" }), "patch a × stage 2");
  assert.equal(windowText({ meta_window_id: "patch-a&stage-2@1", meta_window_name: "Stage 2, Patch A" }), "Stage 2, Patch A");
  assert.equal(windowText({ meta_window_id: "", meta_window_name: "" }), "");
  assert.equal(batchHref("a b"), "/upload?batch=a%20b");
  assert.equal(dossierHref({ target_team: "a/b", target_team_name: "", meta_window_id: "p&s@1" }), "/dossier/a%2Fb?meta_window_id=p%26s%401");
});

test("a list with an unreadable batch is accepted, and one with a missing part is not", () => {
  const batch = { id: "1", started_at_ms: 1, readable: true, status: "completed", target_team: "a", target_team_name: "A",
    meta_window_id: "", meta_window_name: "", recordings: { total: 1, done: 1, failed: 0 }, has_dossier: false };
  assert.ok(isBatchList({ total: 2, items: [batch, { id: "2", started_at_ms: null, readable: false }] }));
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

test("a batch is finished in three states, and nothing else is", () => {
  assert.deepEqual(["pending", "processing", "completed", "partial", "failed", "new"].map(isFinished), [false, false, true, true, true, false]);
});

test("the list is asked for again while a batch runs or after a failure, and never in a hidden tab", () => {
  const items = (...statuses) => statuses.map((status) => ({ readable: true, status }));
  assert.equal(askAgainIn({ items: items("completed", "processing") }), 3000);
  assert.equal(askAgainIn({ items: items("pending") }), 3000);
  assert.equal(askAgainIn({ items: items("completed", "partial", "failed") }), null);
  assert.equal(askAgainIn({ items: [{ readable: false }] }), null);
  assert.equal(askAgainIn({ items: [], failed: true }), 5000);
  assert.equal(askAgainIn({ items: items("processing"), failed: true, hidden: true }), null);
});

test("only a batch that finished since the last answer is announced", () => {
  const batch = (id, status, statuses) => ({ id, readable: true, status, target_team: id, target_team_name: "", recordings: count(...statuses) });
  const before = [batch("a", "processing", ["running"]), batch("b", "completed", ["completed"]), batch("c", "pending", ["pending"])];
  const after = [batch("new", "completed", ["completed"]), batch("a", "partial", ["failed"]), batch("b", "completed", ["completed"]), batch("c", "processing", ["running"])];
  assert.equal(finishedText(before, after), "a: Failed, 0 of 1 recording done, 1\u00a0failed.");
  assert.equal(finishedText([], after), "");
});

test("a list that takes too long is not told as an analyzer that does not run, and a fault has the page's own words", async (t) => {
  const deadline = new AbortController();
  t.mock.method(AbortSignal, "timeout", () => deadline.signal);
  const fetch = t.mock.method(globalThis, "fetch", (_url, options) => new Promise((_resolve, reject) => {
    options.signal.addEventListener("abort", () => reject(options.signal.reason), { once: true });
    deadline.abort();
  }));
  const get = () => GET(new Request("http://localhost/api/workflow/batches"));
  const late = await get();
  assert.equal(late.status, 504);
  assert.match((await late.json()).detail, /took too long/);
  fetch.mock.mockImplementation(async () => new Response("Internal Server Error", { status: 500 }));
  const broken = await get();
  assert.equal(broken.status, 500);
  assert.match((await broken.json()).detail, /could not list your batches/);
});

test("the page of a batch asks until the batch is finished, also after a failed answer, but not for a missing one", () => {
  const ask = (httpStatus, status) => asksForBatchAgain({ httpStatus, status });
  assert.deepEqual([ask(200, "processing"), ask(503), ask(200, "completed"), ask(200, "failed"), ask(404)], [true, true, false, false, false]);
});

test("the keyboard goes to the first new row or the heading, unless the person has moved on", () => {
  assert.equal(focusAfterList({ wanted: 5, rows: 20, movedOn: false }), 5);
  assert.equal(focusAfterList({ wanted: 5, rows: 5, movedOn: false }), null);
  assert.equal(focusAfterList({ wanted: 5, rows: 20, movedOn: true }), null);
  assert.equal(focusAfterList({ wanted: "heading", rows: 1, movedOn: false }), "heading");
});

test("the list links a dossier only when it holds something of the batch", () => {
  const batch = { target_team: "a", target_team_name: "A", meta_window_id: "p&s@1", has_dossier: true };
  assert.equal(listedDossierHref(batch), dossierHref(batch));
  assert.equal(listedDossierHref({ ...batch, has_dossier: false }), null);
});
