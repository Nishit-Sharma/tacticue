import test from "node:test";
import assert from "node:assert/strict";
import { GET } from "../app/api/workflow/evidence/[sha256]/route.js";

test("evidence proxy preserves byte ranges, content type and unsatisfied ranges", async (t) => {
  const digest = "a".repeat(64);
  t.mock.method(globalThis, "fetch", async (_url, options) => {
    assert.equal(options.headers.Range, "bytes=2-4");
    return new Response("234", { status: 206, headers: { "content-type": "video/mp4", "content-range": "bytes 2-4/10", "content-length": "3", "accept-ranges": "bytes" } });
  });
  const response = await GET(new Request("http://localhost/evidence", { headers: { Range: "bytes=2-4" } }), { params: Promise.resolve({ sha256: digest }) });
  assert.equal(response.status, 206);
  assert.equal(response.headers.get("content-type"), "video/mp4");
  assert.equal(response.headers.get("content-range"), "bytes 2-4/10");
  assert.equal(await response.text(), "234");
  globalThis.fetch.mock.mockImplementation(async () => new Response(null, { status: 416, headers: { "content-range": "bytes */10" } }));
  const invalid = await GET(new Request("http://localhost/evidence", { headers: { Range: "bytes=20-" } }), { params: Promise.resolve({ sha256: digest }) });
  assert.equal(invalid.status, 416);
  assert.equal(invalid.headers.get("content-range"), "bytes */10");
});
