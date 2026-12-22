import test from "node:test";
import assert from "node:assert/strict";

import { POST } from "../app/api/workflow/official-data/key/route.js";

const KEY = "invented-key-0123456789";
const request = () => new Request("http://localhost/api/workflow/official-data/key", { method: "POST", body: JSON.stringify({ key: KEY }) });

test("a key that cannot be delivered is not repeated in the answer or the log", async (t) => {
  const written = [];
  for (const name of ["log", "error", "warn"]) t.mock.method(console, name, (...parts) => written.push(parts.join(" ")));
  t.mock.method(globalThis, "fetch", async (url, options) => { throw new Error(`${url} ${options.body}`); });
  const response = await POST(request());
  assert.equal(response.status, 503);
  assert.ok(!(await response.text()).includes(KEY));
  assert.deepEqual(written, []);
});

test("the key goes to the local analyzer in the body and not in the address", async (t) => {
  let sent;
  t.mock.method(globalThis, "fetch", async (url, options) => { sent = { url, body: options.body }; return Response.json({ key_saved: true }); });
  assert.deepEqual(await (await POST(request())).json(), { key_saved: true });
  assert.ok(!sent.url.includes(KEY));
  assert.equal(JSON.parse(sent.body).key, KEY);
});
