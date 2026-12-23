import test from "node:test";
import assert from "node:assert/strict";
import { plantMark, plantStretch, spikeText, unknownPlantsText } from "./spike-facts.js";

const known = (value) => ({ value, picture_ms: 1, why: null });
const unknown = (why) => ({ value: null, picture_ms: null, why });
const nothing = unknown(null);
const planted = {
  planted: known(true), plant_ms: known(2_772_400), site: known("A"), planter: known("Boaster"), ending: known("detonation"), disagreement: null, left_ms: 72_000,
};
const notPlanted = { planted: known(false), plant_ms: nothing, site: nothing, planter: nothing, ending: known("time"), disagreement: null };
const notKnown = (why, change) => ({
  planted: unknown(why), plant_ms: unknown(why), site: unknown(why), planter: unknown(why), ending: unknown(why), disagreement: null, ...change,
});
const round = (spike, change) => ({
  round_number: 7, target_team: "FNATIC", opponent: "KOI", side: "attack", winner: "target_team", live_start_ms: 2_700_000, official: null, spike, ...change,
});
const said = (spike, change) => spikeText(round(spike, change));

test("a plant is told with everything that is known, and the endings in words", () => {
  assert.equal(said(planted), "Spike planted on A by Boaster at 0:46:12, about 1:12 left. It exploded.");
  assert.match(said({ ...planted, ending: known("defuse") }), / It was defused\.$/);
  assert.match(said({ ...planted, ending: known("elimination") }), / Everybody on KOI was killed\.$/);
  assert.equal(said(notPlanted), "No plant. Time ran out.");
  assert.equal(said({ ...notPlanted, ending: known("elimination") }, { winner: "opponent" }), "No plant. Everybody on FNATIC was killed.");
  assert.equal(said({ ...planted, ending: known("something new") }), "Spike planted on A by Boaster at 0:46:12, about 1:12 left.");
});

test("a planter's name that was only read from the screen is told as not certain", () => {
  const as_read = { value: "fOrsakeN", picture_ms: 1, why: null, as_read: true };
  assert.equal(said({ ...planted, planter: as_read }), "Spike planted on A by fOrsakeN (name not certain) at 0:46:12, about 1:12 left. It exploded.");
  assert.doesNotMatch(said({ ...planted, planter: { ...as_read, value: null, why: "unclear" } }), /not certain/);
  assert.doesNotMatch(said({ ...planted, planter: { ...as_read, as_read: false } }), /not certain/);
});

test("a team is named as killed only where the winner is certain", () => {
  const killed = { ...planted, ending: known("elimination") };
  for (const change of [{ winner: null }, { official: { differences: ["Another winner"] } }, { winner: "opponent" }, { side: "defense" }]) {
    assert.match(said(killed, change), / Everybody on one team was killed\.$/, JSON.stringify(change));
  }
  assert.match(said(killed, { side: null }), /Everybody on KOI/);
});

test("the time left is given only inside the round clock, rounded down", () => {
  const at = (left_ms) => said({ ...planted, left_ms }).match(/, about (.*) left/)?.[1] ?? null;
  assert.deepEqual([100_000, 99_999, 72_000, 71_999, 999, 0].map(at), ["1:40", "1:39", "1:12", "1:11", "0:00", "0:00"]);
  assert.deepEqual([-1, 100_001].map(at), [null, null]);
  // Without the clock at the plant, nothing is worked out from the start of the round.
  for (const left_ms of [null, undefined]) assert.equal(said({ ...planted, left_ms }), "Spike planted on A by Boaster at 0:46:12. It exploded.");
});

test("what is missing is left out, and the reason is said once", () => {
  assert.equal(said({ ...planted, site: unknown("covered") }),
    "Spike planted by Boaster at 0:46:12, about 1:12 left. It exploded. Not known: the site, because part of the screen was covered.");
  assert.equal(said({ ...planted, plant_ms: unknown("not_shown"), planter: unknown("not_shown"), ending: unknown("not_shown"), left_ms: null }),
    "Spike planted on A. Not known: the time, the planter and how the round ended, because the scoreboard was not on screen.");
  assert.match(said({ ...planted, site: unknown("covered"), planter: unknown("unclear") }),
    /Not known: the site and the planter, because part of the screen was covered and the pictures do not settle it\.$/);
  assert.equal(said({ ...notPlanted, ending: unknown("unclear") }), "No plant. Not known: how the round ended, because the pictures do not settle it.");
});

test("a round where the plant is unknown says why, and still how it ended", () => {
  const start = "The app could not tell whether the Spike was planted, because";
  assert.equal(said(notKnown("not_shown")), `${start} the scoreboard was not on screen.`);
  assert.equal(said(notKnown("text_failed")), `${start} the text on screen could not be read.`);
  assert.equal(said(notKnown("not_read")), `${start} the app did not read that moment.`);
  assert.equal(said(notKnown("unclear", { ending: known("elimination") })), `${start} the pictures do not settle it. Everybody on KOI was killed.`);
  // A reason that a newer app adds.
  assert.equal(said(notKnown("something_new")), "The app could not tell whether the Spike was planted.");
});

test("what the pictures and the list of past rounds disagree about is neither repeated nor sure", () => {
  const about = (name) => ({ about: name, pictures_say: true, pictures_ms: 1, past_says: "time", past_ms: 2 });
  const doubted = { ...planted, ending: unknown("unclear"), disagreement: about("planted"), left_ms: null };
  assert.equal(said(doubted), "The pictures show a plant on A by Boaster at 0:46:12.");
  assert.equal(plantMark(round(doubted)), null);
  assert.equal(said(notKnown("unclear", { disagreement: about("planted") })), null);
  assert.equal(said({ ...doubted, disagreement: about("ending"), left_ms: 72_000 }), "Spike planted on A by Boaster at 0:46:12, about 1:12 left.");
  assert.equal(said({ ...notPlanted, ending: unknown("unclear"), disagreement: about("ending") }), "No plant.");
});

test("a round that was never read for the Spike says nothing", () => {
  for (const spike of [undefined, null]) {
    assert.equal(said(spike), null);
    assert.equal(plantMark(round(spike)), null);
    assert.equal(plantStretch(round(spike)), null);
  }
  assert.equal(unknownPlantsText([round(undefined), round(undefined)]), null);
});

test("the closed row marks only a plant that is known", () => {
  assert.equal(plantMark(round(planted)), "Plant A");
  assert.equal(plantMark(round({ ...planted, site: unknown("covered") })), "Plant");
  assert.equal(plantMark(round(notPlanted)), null);
  assert.equal(plantMark(round(notKnown("not_read"))), null);
});

test("a clip is offered only for a known plant with a stretch of the recording", () => {
  const stretch = { source_id: 1, start_ms: 2_767_400, end_ms: 2_775_400 };
  assert.deepEqual(plantStretch(round({ ...planted, stretch })), stretch);
  const others = [undefined, null, "x", {}, { ...stretch, source_id: null }, { ...stretch, start_ms: "0" }, { ...stretch, start_ms: -1 }, { ...stretch, end_ms: stretch.start_ms }];
  for (const other of others) assert.equal(plantStretch(round({ ...planted, stretch: other })), null, JSON.stringify(other));
  assert.equal(plantStretch(round(notKnown("unclear", { stretch }))), null);
});

test("a map says once that most plants are unknown, with the main reason", () => {
  const map = (...spikes) => unknownPlantsText(spikes.map((spike) => round(spike)));
  assert.equal(map(planted, notKnown("covered")), null);
  assert.equal(map(planted, notKnown("covered"), notKnown("covered")),
    "The app could not tell in 2 of 3 rounds whether the Spike was planted, because part of the screen was covered.");
  assert.equal(map(notKnown("covered"), notKnown("not_shown"), notKnown("not_shown")),
    "The app could not tell in 3 of 3 rounds whether the Spike was planted, most often because the scoreboard was not on screen.");
  assert.equal(map(notKnown(undefined)), "The app could not tell in 1 of 1 round whether the Spike was planted.");
  assert.equal(spikeText(round(notKnown("covered")), true), null);
  assert.match(spikeText(round(planted), true), /^Spike planted/);
});
