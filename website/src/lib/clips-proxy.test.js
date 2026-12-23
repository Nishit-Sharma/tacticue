import test from "node:test";
import assert from "node:assert/strict";

import { POST } from "../app/api/workflow/clips/route.js";

const STRETCH = { source_id: 1, start_ms: 21_000, end_ms: 29_000 };
const request = (type = "application/json") => new Request("http://localhost/api/workflow/clips", { method: "POST", headers: { "Content-Type": type }, body: JSON.stringify(STRETCH) });

test("a stretch goes to the app, and its clip or its refusal comes back as it is", async (t) => {
  let sent;
  const answers = [[200, { sha256: "a".repeat(64), start_ms: 21_000, end_ms: 29_000 }], [400, { detail: "The recording is no longer there." }]];
  const fetch = t.mock.method(globalThis, "fetch");
  for (const [status, answer] of answers) {
    fetch.mock.mockImplementation(async (url, options) => { sent = [new URL(url).pathname, options.method, JSON.parse(options.body)]; return Response.json(answer, { status }); });
    const response = await POST(request());
    assert.deepEqual([response.status, await response.json(), sent], [status, answer, ["/workflow/clips", "POST", STRETCH]]);
  }
});

test("another website cannot ask for a clip, and a broken app is told in plain words", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", async () => new Response("Traceback", { status: 500 }));
  assert.equal((await POST(request("text/plain"))).status, 415);
  assert.equal(fetch.mock.callCount(), 0);
  assert.deepEqual(await (await POST(request())).json(), { detail: "The clip could not be made, because something went wrong in the app." });
});
