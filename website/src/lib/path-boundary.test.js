import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";

import { resolveWithinRoot } from "../app/api/_utils.js";

const root = path.resolve("/tmp/wayfinder-data");

test("fixed-root resolution accepts the root and simple descendants", () => {
  assert.equal(resolveWithinRoot(root), root);
  assert.equal(resolveWithinRoot(root, "analysis-1", "report"), path.join(root, "analysis-1", "report"));
});

test("fixed-root resolution rejects traversal and decoded separators", () => {
  for (const segment of [
    "..",
    "../wayfinder-data-copy",
    decodeURIComponent("..%2Fwayfinder-data-copy"),
    decodeURIComponent("analysis%2Freport"),
    decodeURIComponent("analysis%5Creport"),
    "/tmp/outside",
    "C:\\outside",
    "bad\0name",
  ]) {
    assert.equal(resolveWithinRoot(root, segment), null, segment);
  }
});

test("fixed-root resolution rejects same-prefix sibling roots", () => {
  assert.equal(resolveWithinRoot(root, "..", "wayfinder-data-copy"), null);
});
