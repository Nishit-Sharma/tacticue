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

const withStretch = (end_ms = 8_000) => (part) => {
  part.rounds[0].spike.stretch = { source_id: 1, start_ms: 2_000, end_ms };
  part.rounds[2].spike.stretch = { source_id: 1, start_ms: 18_000, end_ms: 26_000 };
  part.rounds[0].spike.planter.as_read = true;
};
const plays = (page) => page.waitForFunction(() => document.querySelector("video[aria-label='Clip: the plant in round 1 on Ascent']")?.readyState >= 2);

pageTest("the clip of a plant is made when it is opened with the keyboard, and a name that was only read is not certain", async () => {
  await scene({ scene: "spikes" });
  const page = await open({ change: withStretch() });
  let release;
  const held = new Promise((resolve) => { release = resolve; });
  const asked = [];
  await page.route("**/api/workflow/clips", async (route) => { asked.push(route.request().postDataJSON()); await held; await route.continue(); });
  await page.setViewportSize({ width: 1440, height: 700 });
  const card = await openRound(page, 1);
  assert.match(await facts(card).textContent(), /by Kestrel \(name not certain\) at 0:00:05/);
  await card.getByRole("button", { name: "Play clip of the plant in round 1", exact: true }).focus();
  await page.keyboard.press("Enter");
  await card.getByText("Making the clip…", { exact: true }).waitFor();
  await facts(card).locator("[role=status]", { hasText: /^Making the clip$/ }).waitFor({ state: "attached" });
  assert.equal(await focused(page), "Close clip of the plant in round 1");
  release();
  await plays(page);
  assert.equal(await facts(card).getByRole("status").textContent(), "The clip is ready");
  // The clip is taller than the words before it, and all of it is on screen.
  assert.ok(await card.locator("video").evaluate((clip) => clip.getBoundingClientRect().bottom <= window.innerHeight + 1));
  assert.equal(await card.getByText("Making the clip…").count(), 0);
  assert.equal(await focused(page), "Close clip of the plant in round 1");
  assert.deepEqual(asked, [{ source_id: 1, start_ms: 2_000, end_ms: 8_000 }]);
  assert.equal(await page.getByRole("button", { name: /the plant in round/ }).count(), 1);

  // Its moment is a moment of the recording, but only for the round it is about.
  const video = card.locator("video");
  await video.evaluate((clip) => new Promise((resolve) => { clip.pause(); clip.addEventListener("seeked", resolve, { once: true }); clip.currentTime = 1.5; }));
  await card.getByRole("button", { name: /^Add a missed kill/ }).click();
  await card.getByRole("button", { name: "Use this moment" }).click();
  assert.equal(await card.getByLabel("Time in the recording").inputValue(), "0:00:03.500");
  const other = await openRound(page, 3);
  await other.getByRole("button", { name: /^Add a missed kill/ }).click();
  await other.getByRole("button", { name: "Use this moment" }).click();
  assert.match(await other.getByRole("alert").textContent(), /Play a clip of this round/);
  assert.deepEqual(page.errors, []);
});

pageTest("a clip that cannot be made says why in its place and can be tried again", async () => {
  await scene({ scene: "spikes" });
  const page = await open({ change: withStretch() });
  const gone = "The app's copy of this recording is missing from its data folder. Run the recording again.";
  let answer = (route) => route.fulfill({ status: 400, json: { detail: gone } });
  await page.route("**/api/workflow/clips", (route) => answer(route));
  const card = await openRound(page, 1);
  await card.getByRole("button", { name: "Play clip of the plant in round 1", exact: true }).click();
  const told = facts(card).getByRole("alert");
  const again = told.getByRole("button", { name: "Try again" });
  await told.getByText(gone, { exact: true }).waitFor();
  answer = (route) => route.abort();
  await again.click();
  await told.getByText("The app did not answer, so there is no clip yet. Check that the app is running.", { exact: true }).waitFor();
  assert.equal(await card.getByText(gone).count(), 0);
  answer = (route) => route.continue();
  // The clip is made, and its file is lost before it plays.
  await page.route("**/evidence/**", (route) => route.fulfill({ status: 404, json: { detail: "Evidence artifact not found" } }));
  await again.focus();
  await page.keyboard.press("Enter");
  await told.getByText(/could not be played/).waitFor();
  assert.notEqual(await page.evaluate(() => document.activeElement.tagName), "BODY");
  await page.unroute("**/evidence/**");
  await told.getByRole("button", { name: "Load the clip again" }).click();
  await plays(page);
  // The rest of the report was there all the time.
  assert.equal(await page.locator(".app-round").count(), 5);
  assert.deepEqual(page.errors, []);
});

pageTest("a clip that is closed while it is made does not come back, and a refusal of the app is shown as it is", async () => {
  await scene({ scene: "spikes" });
  const page = await open({ change: withStretch(30_000) });
  const card = await openRound(page, 1);
  let release;
  const held = new Promise((resolve) => { release = resolve; });
  await page.route("**/api/workflow/clips", async (route) => { await held; await route.continue(); });
  await card.getByRole("button", { name: "Play clip of the plant in round 1", exact: true }).click();
  await card.getByText("Making the clip…").waitFor();
  await card.getByRole("button", { name: "Close clip of the plant in round 1", exact: true }).click();
  const answered = page.waitForResponse("**/api/workflow/clips");
  release();
  await answered;
  assert.equal(await facts(card).getByRole("status").textContent(), "");
  assert.equal(await facts(card).locator("video, .alert").count(), 0);
  await card.getByRole("button", { name: "Play clip of the plant in round 1", exact: true }).click();
  await facts(card).getByRole("alert").getByText("A clip can be at most 15 seconds long.", { exact: true }).waitFor();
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
