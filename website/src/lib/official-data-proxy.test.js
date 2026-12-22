import test from "node:test";
import assert from "node:assert/strict";

import { POST as startBatch } from "../app/api/workflow/batches/route.js";
import { POST as chooseMatch } from "../app/api/workflow/batches/[id]/official-match/route.js";
import { DELETE, POST } from "../app/api/workflow/official-data/key/route.js";
import { POST as correct } from "../app/api/workflow/review/route.js";
import { middleware } from "../middleware.js";

const KEY = "invented-key-0123456789";
const request = (headers = { "Content-Type": "application/json" }) => new Request("http://localhost/api/workflow/official-data/key", {
  method: "POST", headers, body: JSON.stringify({ key: KEY }),
});

test("a key that cannot be delivered is not repeated in the answer or the log", async (t) => {
  const written = [];
  for (const name of ["log", "error", "warn"]) t.mock.method(console, name, (...parts) => written.push(parts.join(" ")));
  t.mock.method(globalThis, "fetch", async (url, options) => { throw new Error(`${url} ${options.body}`); });
  const response = await POST(request());
  assert.equal(response.status, 503);
  const said = await response.text();
  assert.ok(!said.includes(KEY));
  // The analyzer can have saved the key before its answer was lost.
  assert.match(said, /may not have been saved.*reload this page/);
  assert.deepEqual(written, []);
});

test("the key goes to the local analyzer in the body and not in the address", async (t) => {
  let sent;
  t.mock.method(globalThis, "fetch", async (url, options) => { sent = { url, body: options.body }; return Response.json({ key_saved: true }); });
  assert.deepEqual(await (await POST(request())).json(), { key_saved: true });
  assert.ok(!sent.url.includes(KEY));
  assert.equal(JSON.parse(sent.body).key, KEY);
});

test("a removal is passed on as it is, and a lost answer is not told as a success", async (t) => {
  let sent;
  const fetch = t.mock.method(globalThis, "fetch", async (url, options) => {
    sent = { path: new URL(url).pathname, method: options.method, type: options.headers["Content-Type"], body: options.body };
    return Response.json({ detail: "Unlock the Keychain." }, { status: 409 });
  });
  const refused = await DELETE(request());
  assert.deepEqual([refused.status, await refused.json()], [409, { detail: "Unlock the Keychain." }]);
  assert.deepEqual(sent, { path: "/workflow/official-data/key", method: "DELETE", type: "application/json", body: undefined });
  fetch.mock.mockImplementation(async () => { throw new Error("offline"); });
  const lost = await DELETE(request());
  assert.equal(lost.status, 503);
  assert.match((await lost.json()).detail, /may still be saved/);
});

test("a form or plain text, which another website can send unasked, reaches the analyzer through no route", async (t) => {
  const sent = t.mock.method(globalThis, "fetch", async () => Response.json({}));
  const params = { params: Promise.resolve({ id: "1" }) };
  const routes = [POST, DELETE, chooseMatch, startBatch, correct];
  const typeless = request({});
  typeless.headers.delete("content-type");
  const refused = [request({ "Content-Type": "text/plain" }), request({ "Content-Type": "text/plain; application/json" }),
    request({ "Content-Type": "application/x-www-form-urlencoded" }), typeless];
  const form = new FormData();
  form.append("key", KEY);
  refused.push(new Request("http://localhost/", { method: "POST", body: form }));
  for (const foreign of refused) {
    for (const route of routes) assert.equal((await route(foreign.clone(), params)).status, 415);
  }
  assert.equal(sent.mock.callCount(), 0);
  for (const route of routes) {
    assert.equal((await route(request({ "Content-Type": "application/json; charset=utf-8" }), params)).status, 200);
  }
});

test("the website answers only to this computer's own names, on any port", () => {
  const ask = (host) => middleware(new Request("http://localhost/api/workflow/official-data/key", { headers: host === null ? {} : { host } }));
  for (const host of ["localhost", "localhost:3000", "127.0.0.1:3000", "127.0.0.1:3145", "[::1]:3000", "LocalHost:3000"]) {
    assert.equal(ask(host), undefined, host);
  }
  for (const host of ["evil.example", "evil.example:3000", "localhost.evil.example", "127.0.0.1.evil.example:3000", "192.168.0.7:3000", "", null]) {
    assert.equal(ask(host)?.status, 403, host);
  }
});
