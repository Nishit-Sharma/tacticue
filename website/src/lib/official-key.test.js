import test from "node:test";
import assert from "node:assert/strict";

import { changeKey } from "./official-key.js";

const KEY = "invented-key-0123456789";
const LOST = "The key may still be saved.";

test("a website that does not answer leaves open whether the key was changed", async (t) => {
  for (const answer of [async () => { throw new TypeError("Failed to fetch"); }, async () => new Response("<h1>Bad gateway</h1>", { status: 502 })]) {
    t.mock.method(globalThis, "fetch", answer);
    await assert.rejects(changeKey("DELETE", undefined, LOST), { message: LOST });
    t.mock.reset();
  }
});

test("a reply is passed on, and the key goes only into the body", async (t) => {
  const sent = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    sent.push([url, options]);
    return Response.json({ detail: "Unlock the Keychain." }, { status: 409 });
  });
  assert.deepEqual(await changeKey("POST", JSON.stringify({ key: KEY }), LOST), { ok: false, payload: { detail: "Unlock the Keychain." } });
  const [[url, options]] = sent;
  assert.ok(!url.includes(KEY));
  assert.deepEqual([options.method, options.headers["Content-Type"], JSON.parse(options.body)], ["POST", "application/json", { key: KEY }]);
});
