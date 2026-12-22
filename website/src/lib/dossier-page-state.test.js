import test from "node:test";
import assert from "node:assert/strict";
import { emptyPatternText, isPlainClick, patternState, roundIdFromHash } from "../app/dossier/[team]/page-state.js";

const withheld = "Tactical patterns unavailable until per-kind Round coverage is reviewed";
const dossier = (unknowns, rounds = [{}]) => ({ pattern_library: { claims: [], unknowns }, round_explorer: { rounds } });

test("an empty pattern card reports a negative finding only after patterns were evaluated", () => {
  const nothing = "No repeated pattern found.";
  const text = (value) => emptyPatternText(patternState(value), "Counterplay", nothing);
  assert.equal(text(dossier([])), nothing);
  assert.match(text(dossier([withheld])), /full review/);
  for (const value of [dossier([withheld], []), dossier(["Deep analysis is still running"]), dossier([], []), {}, null]) {
    assert.match(text(value), /not checked yet/);
  }
});

test("only generated round anchors are read from the page address", () => {
  assert.equal(roundIdFromHash("#round-5b-22-31"), "round-5b-22-31");
  for (const hash of ["", "#brief", "#100%", "#round-%", "#round-%5b", "#round-"]) assert.equal(roundIdFromHash(hash), null);
});

test("only a plain left click on a round link stays in the page", () => {
  const click = { button: 0, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false };
  assert.equal(isPlainClick(click), true);
  for (const change of [{ metaKey: true }, { ctrlKey: true }, { shiftKey: true }, { altKey: true }, { button: 1 }]) {
    assert.equal(isPlainClick({ ...click, ...change }), false, JSON.stringify(change));
  }
});
