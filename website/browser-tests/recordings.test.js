import assert from "node:assert/strict";

import { open, pageTest, report, scene, withServers } from "./page.js";

withServers();

const list = (page) => page.locator("#recordings");

pageTest("a recording is left out and taken back with the keyboard, and the focus stays on its button", async () => {
  await scene({ scene: "small" });
  const page = await open();
  assert.match(await list(page).locator("summary").textContent(), /1 recording: 1 in the report/);
  await list(page).locator("summary").focus();
  await page.keyboard.press("Enter");
  await page.keyboard.press("Tab");
  assert.equal(await page.evaluate(() => document.activeElement.getAttribute("aria-label")), "Leave out map.mp4");
  await page.keyboard.press("Enter");
  await list(page).getByText("map.mp4 is left out. Nothing was deleted.").waitFor();
  assert.equal(await page.locator(".app-round").count(), 0);
  assert.equal((await report()).rounds.length, 0);
  assert.match(await page.locator("main").textContent(), /Every recording of this report was left out/);
  assert.equal(await page.evaluate(() => document.activeElement.getAttribute("aria-label")), "Take back map.mp4");
  await page.reload();
  await list(page).locator("summary").click();
  assert.match(await list(page).locator("li").textContent(), /Left out.*Ascent vs/);
  await list(page).getByRole("button", { name: "Take back map.mp4" }).click();
  await list(page).getByText("map.mp4 is no longer left out.").waitFor();
  assert.equal(await page.locator(".app-round").count(), 5);
  assert.deepEqual(page.errors, []);
});

pageTest("the bar leads to the list from the end of the page and opens it", async () => {
  await scene({ scene: "small" });
  const page = await open();
  await page.locator("#veto-trends").scrollIntoViewIfNeeded();
  await page.getByRole("navigation", { name: "Dossier sections" }).getByRole("link", { name: "Recordings" }).click();
  const button = list(page).getByRole("button", { name: "Leave out map.mp4" });
  await button.waitFor();
  assert.ok(await button.evaluate((one) => one.getBoundingClientRect().top >= 0 && one.getBoundingClientRect().bottom <= window.innerHeight));
});

pageTest("a choice that is refused says so and changes nothing, and a double click saves once", async () => {
  await scene({ scene: "small" });
  const page = await open();
  await list(page).locator("summary").click();
  const button = list(page).getByRole("button");
  await page.route("**/api/workflow/recordings/left-out", (route) => route.fulfill({ status: 400, json: { detail: "Reload the page." } }));
  await button.click();
  assert.equal(await list(page).getByRole("alert").textContent(), "Reload the page.");
  assert.equal(await button.textContent(), "Leave out");
  assert.equal((await report()).rounds.length, 5);
  await page.unroute("**/api/workflow/recordings/left-out");
  let sent = 0;
  page.on("request", (request) => { sent += request.url().endsWith("/recordings/left-out"); });
  await button.dblclick();
  await list(page).getByText("is left out. Nothing was deleted.").waitFor();
  assert.equal(sent, 1);
  assert.equal(await list(page).getByRole("alert").count(), 0);
});
