import assert from "node:assert/strict";

import { open, openRound, pageTest, report, robin, saved, scene, withServers } from "./page.js";

withServers();

const confirm = (card) => card.getByRole("button", { name: /^Everything here is right/ });

pageTest("a side from the half is shown as one, and becomes the word of the person who confirms the round", async () => {
  await scene({ scene: "sides" });
  const before = JSON.stringify(await report());
  const page = await open();
  // No question is left for the two rounds without a side of their own.
  assert.equal(await page.locator(".question").count(), 0);
  const card = await openRound(page, 5);
  assert.match(await card.textContent(), /Harbor Foxes on attack.*The side is from the other rounds of this half\./s);
  await confirm(card).focus();
  await page.keyboard.press("Enter");
  await saved(page);
  await card.getByText("A person confirmed that this round is right").waitFor();
  assert.match(await card.locator(".corrected-note").textContent(), /The app had read no side/);
  for (const number of [1, 3, 4, 6]) await robin(number, null, { side: "defense" });
  const round = (await report()).rounds[4];
  assert.deepEqual([round.side, round.reviewed], ["attack", true]);
  for (const number of [1, 3, 4, 6]) await robin(number, null, null);
  await page.reload();
  const again = await openRound(page, 5);
  await again.getByRole("button", { name: /^Undo all/ }).click();
  await page.waitForFunction(() => !document.querySelector(".app-round[open] .corrected-note"));
  assert.ok(JSON.stringify(await report()) === before);
  assert.deepEqual(page.errors, []);
});

pageTest("a page with an older side cannot confirm it", async () => {
  await scene({ scene: "sides" });
  const page = await open();
  const card = await openRound(page, 5);
  for (const number of [1, 3, 4, 6]) await robin(number, null, { side: "defense" });
  await confirm(card).click();
  await card.getByRole("alert").getByText(/has changed since the page was opened.*Harbor Foxes on defense/s).waitFor();
  assert.equal((await report()).rounds[4].reviewed, false);
  // Now the page shows what is there, and pressing again confirms that.
  await confirm(card).click();
  await saved(page);
  const round = (await report()).rounds[4];
  assert.deepEqual([round.side, round.reviewed], ["defense", true]);
  assert.deepEqual(page.errors, []);
});
