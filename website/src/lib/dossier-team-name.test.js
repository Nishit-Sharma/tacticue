import test from "node:test";
import assert from "node:assert/strict";
import { GET } from "../app/api/workflow/dossier/[team]/route.js";
import { teamFromAddress } from "../app/dossier/[team]/page-state.js";

const NAMES = ["Sentinels", "Paper Rex", "KRÜ Visa", "天霸", "A/B", "100%", "100%25 Club", "Rex?#&+"];

test("a team name goes from the link to the analyzer unchanged", async (t) => {
  let asked;
  t.mock.method(globalThis, "fetch", async (url) => {
    asked = new URL(url);
    return Response.json({});
  });
  for (const name of NAMES) {
    const team = teamFromAddress(encodeURIComponent(name));
    assert.equal(team, name);
    // Next.js gives a page the encoded part of the address, but a route the decoded one.
    const params = Promise.resolve({ team: decodeURIComponent(encodeURIComponent(team)) });
    assert.equal((await GET(new Request("http://localhost/api/workflow/dossier/x?meta_window_id=patch%201"), { params })).status, 200);
    assert.equal(asked.pathname, `/workflow/dossiers/${encodeURIComponent(name)}`);
    assert.equal(asked.searchParams.get("meta_window_id"), "patch 1");
  }
});

test("a badly encoded team name is reported instead of thrown", () => {
  for (const part of ["100%", "%", "%FF", "Paper%2"]) assert.equal(teamFromAddress(part), null);
  assert.equal(teamFromAddress(undefined), "");
});
