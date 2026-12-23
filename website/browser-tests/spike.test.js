import assert from "node:assert/strict";

import { focused, open, openRound, pageTest, report, scene, withServers } from "./page.js";

withServers();

const facts = (card) => card.getByRole("list", { name: /^The Spike in round/ });
const summaries = (page) => page.locator(".app-round > summary").allTextContents();

pageTest("a round says what is known about its Spike, and its closed row has a short mark", async () => {
  await scene({ scene: "spikes" });
  const page = await open();
  const said = async (number) => facts(await openRound(page, number)).textContent();
  assert.equal(await said(1), "Spike planted on A by Kestrel at 0:00:05, about 1:36 left. It exploded.");
  assert.equal(await said(2), "No plant. Time ran out.");
  assert.equal(await said(3), "Spike planted at 0:00:22, about 1:37 left. It was defused. Not known: the site and the planter, because part of the screen was covered.");
  assert.equal(await said(4), "The app could not tell whether the Spike was planted, because the text on screen could not be read.");
  assert.equal(await said(5), "The pictures show a plant on B by Juno at 0:00:41.");
  // The notice of the round is the only place that says what disagrees.
  const { unknowns } = (await report()).rounds[4];
  const notice = unknowns.find((text) => text.includes("Check which is right"));
  assert.equal(await page.locator(".app-round").nth(4).getByText(notice, { exact: true }).count(), 1);
  assert.deepEqual((await summaries(page)).map((text) => text.match(/Plant( [A-C])?/)?.[0] ?? null), ["Plant A", null, "Plant", null, null]);
  assert.equal(await page.getByRole("button", { name: /the plant in round/ }).count(), 0);
  assert.deepEqual(page.errors, []);
});

pageTest("the clip of a plant opens with the keyboard, and a name that was only read is not certain", async () => {
  await scene({ scene: "spikes" });
  const page = await open({ change: (part) => {
    part.rounds[0].spike.clip = part.rounds[0].kills[0].evidence_ids[0];
    part.rounds[2].spike.clip = null;
    part.rounds[0].spike.planter.as_read = true;
  } });
  const card = await openRound(page, 1);
  assert.match(await facts(card).textContent(), /by Kestrel \(name not certain\) at 0:00:05/);
  const button = card.getByRole("button", { name: "Play clip of the plant in round 1", exact: true });
  await button.focus();
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => document.querySelector("video[aria-label='Clip: the plant in round 1 on Ascent']")?.readyState >= 2);
  assert.equal(await focused(page), "Close clip of the plant in round 1");
  assert.equal(await page.getByRole("button", { name: /the plant in round/ }).count(), 1);
  assert.deepEqual(page.errors, []);
});

pageTest("a map says once that most plants are unknown, and its rounds do not repeat it", async () => {
  await scene({ scene: "spikes unknown" });
  const page = await open();
  const line = "The app could not tell in 4 of 5 rounds whether the Spike was planted, most often because the scoreboard was not on screen.";
  assert.equal(await page.locator("article").getByText(line, { exact: true }).count(), 1);
  assert.equal(await page.getByText(/whether the Spike was planted/).count(), 1);
  assert.equal(await page.locator(".app-round ul[aria-label^='The Spike']").count(), 1);
  assert.match(await facts(await openRound(page, 1)).textContent(), /Everybody on River City was killed\.$/);
});

pageTest("a report without Spike facts says nothing about it", async () => {
  await scene({ scene: "small" });
  assert.ok((await report()).rounds.every((round) => !("spike" in round)));
  const page = await open({ change: (part) => { delete part.screen_readings; } });
  assert.doesNotMatch(await page.locator("#app-rounds").textContent(), /Spike|plant/i);
  // The rest of the page is as it is with Spike facts. The findings say more with them, and test_round_findings.py has those.
  const rest = (place) => place.locator("#app-rounds").evaluate((part) => {
    const copy = part.cloneNode(true);
    copy.querySelectorAll("ul[aria-label^='The Spike'], section[aria-labelledby='findings-heading']").forEach((row) => row.remove());
    copy.querySelectorAll("summary .status-badge").forEach((mark) => { if (/^Plant/.test(mark.textContent)) { mark.previousSibling.remove(); mark.remove(); } });
    return copy.textContent;
  });
  const without = await rest(page);
  await scene({ scene: "spikes" });
  const withFacts = await open({ change: (part) => {
    delete part.screen_readings;
    const round = part.rounds[4];
    round.unknowns = round.unknowns.filter((text) => !text.includes("Check which is right"));
    round.notices = round.notices.filter((row) => row.kind !== "spike_disagrees");
  } });
  assert.equal(await rest(withFacts), without);
});

pageTest("a closed row with a plant fits a phone, with long names", async () => {
  await scene({ scene: "spikes" });
  const long = "Northern Lights Esports Academy";
  const page = await open({ change: (part) => {
    for (const round of part.rounds) Object.assign(round, { target_team: long, opponent: `${long} Two` });
    part.rounds[0].spike.planter.value = "TheLongestNicknameAnybodyEverHad";
  } });
  await page.setViewportSize({ width: 390, height: 844 });
  const card = await openRound(page, 1);
  assert.match(await facts(card).textContent(), /TheLongestNickname/);
  const outside = await page.locator(".app-round").first().evaluate((round) => {
    const { left, right } = round.getBoundingClientRect();
    return [...round.querySelectorAll("summary, summary *, ul[aria-label^='The Spike'] *")].filter((part) => {
      const box = part.getBoundingClientRect();
      return box.width && !part.closest(".sr-only") && (box.left < left - 1 || box.right > right + 1);
    }).map((part) => part.textContent);
  });
  assert.deepEqual(outside, []);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
});

pageTest("what was not read from a recording stands once above the maps", async () => {
  await scene({ scene: "small" });
  const { screen_readings: notes } = await report();
  assert.equal(notes.length, 1);
  assert.match(notes[0].text, /the Spike/);
  const page = await open();
  const note = page.locator("#app-rounds").getByText(notes[0].text, { exact: true });
  assert.equal(await note.count(), 1);
  assert.ok(await note.evaluate((row) => row.compareDocumentPosition(document.querySelector("#app-rounds article")) & Node.DOCUMENT_POSITION_FOLLOWING));
  const twice = await open({ change: (part) => { part.unknowns.push(notes[0].text); } });
  assert.equal(await twice.getByText(notes[0].text, { exact: true }).count(), 1);
  const without = await open({ change: (part) => { delete part.screen_readings; } });
  assert.equal(await without.getByText(notes[0].text).count(), 0);
  assert.deepEqual([...page.errors, ...without.errors], []);
});
