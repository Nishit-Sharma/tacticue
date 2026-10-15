import test from "node:test";
import assert from "node:assert/strict";

import { GET } from "../app/api/workflow/batches/[id]/route.js";

test("leaving batch progress cancels the upstream request", async (t) => {
  const controller = new AbortController();
  let started;
  const fetching = new Promise((resolve) => { started = resolve; });
  let upstream;
  t.mock.method(globalThis, "fetch", (_url, options) => {
    upstream = options.signal;
    started();
    return new Promise((_resolve, reject) => {
      upstream?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
    });
  });
  const result = GET(new Request("http://localhost/api/workflow/batches/test", {
    signal: controller.signal,
  }), { params: Promise.resolve({ id: "test" }) });
  await fetching;
  controller.abort();
  assert.equal(upstream?.aborted, true);
  assert.equal((await result).status, 503);
});

test("a stalled progress response body reaches its deadline", { timeout: 1000 }, async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let started;
  const reading = new Promise((resolve) => { started = resolve; });
  t.mock.method(globalThis, "fetch", async (_url, options) => new Response(new ReadableStream({
    start(controller) {
      options.signal?.addEventListener("abort", () => controller.error(new DOMException("Aborted", "AbortError")), { once: true });
    },
    pull() { started(); },
  })));
  const result = GET(new Request("http://localhost/api/workflow/batches/test"), {
    params: Promise.resolve({ id: "test" }),
  });
  await reading;
  t.mock.timers.tick(15000);
  const response = await result;
  assert.equal(response.status, 504);
  assert.equal((await response.json()).detail, "Batch progress timed out. Retry the local analyzer.");
});
