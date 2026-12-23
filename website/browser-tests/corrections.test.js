import assert from "node:assert/strict";

import { focused, killer, open, openRound, pageTest, report, robin, save, saved, scene, withServers } from "./page.js";

withServers();

const undo = (place) => place.getByRole("button", { name: /^Undo/ });
const post = (page, count) => page.waitForFunction((wanted) => (
  [...document.querySelectorAll(".app-round[open] button")].filter((row) => /^(Undo|Saving)/.test(row.textContent)).length === wanted), count);

pageTest("winner and side are corrected and taken back, one or both", async () => {
  await scene({ scene: "small" });
  const before = JSON.stringify(await report());
  const page = await open();
  const card = await openRound(page, 1);
  const edit = card.getByRole("button", { name: /^Correct winner or side/ });
  // There and back again is no correction.
  await edit.click();
  await card.getByLabel("River City", { exact: true }).check();
  await card.getByLabel("Harbor Foxes", { exact: true }).check();
  await save(card);
  assert.match(await card.getByRole("alert").textContent(), /Nothing was changed/);
  assert.equal((await scene({})).posts, 0);
  await card.getByLabel("River City", { exact: true }).check();
  await card.getByLabel("Defense").check();
  await save(card);
  await saved(page);
  await page.waitForFunction(() => document.activeElement.textContent.startsWith("Correct winner"));
  assert.match(await card.locator(".corrected-note").textContent(), /Harbor Foxes won.*Harbor Foxes on attack/s);
  await card.getByRole("button", { name: /^Undo this the side/ }).click();
  await post(page, 1);
  const [round] = (await report()).rounds;
  assert.deepEqual([round.winner, round.side], ["opponent", "attack"]);
  await undo(card).click();
  await post(page, 0);
  assert.ok(JSON.stringify(await report()) === before);
  assert.deepEqual(page.errors, []);
});

pageTest("a kill is corrected, rejected, added and taken back, and the team follows the name", async () => {
  await scene({ scene: "small" });
  const before = JSON.stringify(await report());
  const page = await open();
  const card = await openRound(page, 1);
  const team = card.getByLabel("Team of the killer");
  await card.getByRole("button", { name: /^Correct Kestrel/ }).click();
  await killer(card).fill("Vesper");
  assert.equal(await team.inputValue(), "opponent");
  await killer(card).fill("Kestrel");
  assert.equal(await team.inputValue(), "target_team");
  await save(card);
  assert.match(await card.getByRole("alert").textContent(), /Nothing was changed/);
  await killer(card).fill("Vesper");
  await save(card);
  await saved(page);
  const [wrongTeam] = (await report()).rounds;
  assert.deepEqual([wrongTeam.kills[0].killer, wrongTeam.kills[0].killer_team], ["Vesper", "opponent"]);
  await card.getByRole("button", { name: /^Correct Vesper killed Juno/ }).click();
  await card.getByRole("button", { name: "This kill did not happen" }).click();
  await card.getByText("A person said that this did not happen").waitFor();
  await card.getByRole("button", { name: /^Add a missed kill/ }).click();
  await card.getByRole("button", { name: "Add this kill" }).click();
  assert.match(await card.getByRole("alert").textContent(), /Give the time/);
  await card.getByLabel("Time in the recording").fill("0:00:01.5");
  await killer(card).fill("Quill");
  assert.deepEqual([await team.inputValue(), await card.getByLabel("Team of the killed player").inputValue()], ["opponent", "target_team"]);
  await card.getByLabel("Killed player", { exact: true }).fill("Juno");
  await card.getByRole("button", { name: "Add this kill" }).click();
  await card.getByText("Added by a person.").waitFor();
  const [round] = (await report()).rounds;
  assert.deepEqual([round.kills.length, round.kills[0].timestamp_ms, round.rejected_kills.length], [2, 1500, 1]);
  // Two quick clicks on one round do not refuse each other.
  await page.evaluate(() => [...document.querySelectorAll(".app-round[open] button")].filter((row) => /^Undo/.test(row.textContent)).forEach((row) => row.click()));
  await page.waitForFunction(() => ![...document.querySelectorAll(".app-round button")].some((row) => /^(Undo|Saving)/.test(row.textContent)));
  assert.equal(await card.getByRole("alert").count(), 0);
  assert.ok(JSON.stringify(await report()) === before);
  assert.deepEqual(page.errors, []);
});

pageTest("typed text stays when the form or the round is closed, and leaving asks first", async () => {
  await scene({ scene: "small" });
  const page = await open();
  const card = await openRound(page, 1);
  const add = card.getByRole("button", { name: /^Add a missed kill/ });
  await add.click();
  await killer(card).fill("Quill");
  await card.getByLabel("Time in the recording").fill("0:00:01");
  await add.click();
  assert.match(await add.textContent(), /not saved/);
  await card.locator("summary").first().click();
  await card.locator("summary").first().click();
  await add.click();
  assert.deepEqual([await killer(card).inputValue(), await card.getByLabel("Time in the recording").inputValue()], ["Quill", "0:00:01"]);
  const asked = [];
  page.on("dialog", (dialog) => { asked.push(dialog.type()); dialog.dismiss(); });
  const address = page.url();
  for (const [leave, question] of [[() => page.getByRole("link", { name: "Home" }).click(), "confirm"], [() => page.close({ runBeforeUnload: true }), "beforeunload"]]) {
    await Promise.all([page.waitForEvent("dialog"), leave()]);
    assert.equal(asked.at(-1), question);
  }
  assert.equal(page.url(), address);
  await card.getByRole("button", { name: "Cancel" }).click();
  await page.getByRole("link", { name: "Home" }).click();
  await page.waitForURL(/\/$/);
  assert.equal(asked.length, 2);
});

pageTest("whoever is second sees who was first and what the report says now, and keeps their text", async () => {
  await scene({ scene: "small" });
  const page = await open();
  const card = await openRound(page, 1);
  const alert = card.getByRole("alert");
  const { key } = (await report()).rounds[0].kills[0];
  await card.getByRole("button", { name: /^Correct Kestrel/ }).click();
  await killer(card).fill("Oslo");
  await robin(1, key, { killer: "Tamsin" });
  await save(card);
  await alert.waitFor();
  assert.match(await alert.textContent(), /Robin already corrected this: killer Tamsin.*The report now says: Tamsin killed Quill/);
  assert.equal(await killer(card).inputValue(), "Oslo");
  // Now the kill is taken out of the round under the open form.
  await robin(1, key, { rejected: true });
  await save(card);
  await alert.getByText("Robin already corrected this: this kill did not happen").waitFor();
  assert.equal((await card.textContent()).match(/did not happen/g).length, 2, "once in words, and once on the button");
  assert.equal(await killer(card).inputValue(), "Oslo");
  await save(card);
  await saved(page);
  assert.equal((await report()).rounds[0].kills[0].killer, "Oslo");

  const question = page.locator(".question");
  await question.getByLabel("Attack").check();
  await robin(5, null, { side: "defense" });
  await save(question);
  await question.getByRole("alert").waitFor();
  assert.match(await question.getByRole("alert").textContent(), /Robin already corrected this: side defense/);
  assert.equal(await question.getByLabel("Attack").isChecked(), true);
  assert.deepEqual(page.errors, []);
});

pageTest("two fast clicks do not overwrite what somebody else changed in between", async () => {
  await scene({ scene: "small" });
  const page = await open();
  const card = await openRound(page, 1);
  const { key } = (await report()).rounds[0].kills[1];
  let first = true;
  await page.route("**/api/workflow/dossier/**", async (route) => {
    if (first) {
      first = false;
      await robin(1, key, { killer: "Pike" });
    }
    await route.continue();
  });
  await card.getByRole("button", { name: /^Correct Vesper/ }).click();
  await killer(card).fill("Dune");
  await card.getByRole("button", { name: /^Correct winner or side/ }).click();
  await card.getByLabel("Defense").check();
  await page.evaluate(() => document.querySelectorAll(".app-round[open] form button[type=submit]").forEach((row) => row.click()));
  await card.getByRole("alert").waitFor();
  assert.match(await card.getByRole("alert").textContent(), /Robin already corrected this: killer Pike/);
  assert.equal((await report()).rounds[0].kills[1].killer, "Pike");
});

pageTest("an error, a slow answer, a double click and no answer at all", async () => {
  await scene({ scene: "small" });
  const page = await open();
  const card = await openRound(page, 1);
  const edit = card.getByRole("button", { name: /^Correct winner or side/ });
  const submit = card.locator("form button[type=submit]");
  await edit.click();
  await card.getByLabel("Defense").check();
  await scene({ fail: 500 });
  await submit.click();
  await card.getByRole("alert").waitFor();
  assert.match(await card.getByRole("alert").textContent(), /was not saved, because something went wrong/);
  assert.equal(await card.getByLabel("Defense").isChecked(), true);
  await scene({ fail: "null", delay: 4.5, posts: 0 });
  await submit.dblclick();
  await saved(page, "Still saving");
  await saved(page);
  assert.equal((await scene({ delay: 0 })).posts, 1);
  assert.equal((await report()).rounds[0].side, "defense");
  await page.route("**/readings/corrections", (route) => route.abort());
  await edit.click();
  await card.getByLabel("Attack").check();
  await submit.click();
  await card.getByRole("alert").waitFor();
  assert.match(await card.getByRole("alert").textContent(), /may or may not be saved/);
  // The app saved it, and only its answer got lost.
  await page.unroute("**/readings/corrections");
  await page.route("**/readings/corrections", async (route) => { await route.fetch(); await route.abort(); });
  await submit.click();
  await saved(page, "answer got lost, but the report has the correction");
  assert.equal(await card.locator("form").count(), 0);
  const asked = [];
  page.on("dialog", (dialog) => { asked.push(dialog.type()); dialog.accept(); });
  await page.getByRole("link", { name: "Home" }).click();
  await page.waitForURL(/\/$/);
  assert.deepEqual(asked, []);
});

pageTest("taking an answer back brings an undone correction back, and refuses to wipe what somebody else said", async () => {
  await scene({ scene: "small" });
  const before = (await report()).rounds[2];
  await robin(3, before.kills[1].key, { killer: "Oslo" });
  const page = await open();
  const question = page.locator(".question");
  const back = question.getByRole("button", { name: /^Take that back/ });
  for (let skips = 0; skips < 2; skips += 1) await question.getByRole("button", { name: /^Skip/ }).click();
  await undo(question).click();
  await back.waitFor();
  assert.equal((await report()).rounds[2].kills[1].killer, "Tamsin");
  await back.click();
  await question.getByText("the app had read Tamsin").waitFor();
  assert.equal((await report()).rounds[2].kills[1].killer, "Oslo");

  await scene({ scene: "small" });
  await page.reload();
  await question.getByLabel("Attack").check();
  await save(question);
  await back.waitFor();
  await robin(5, null, { side: "defense" });
  // Another correction loads the report with Robin's answer in it.
  const card = await openRound(page, 1);
  await card.getByRole("button", { name: /^Correct winner or side/ }).click();
  await card.getByLabel("Defense").check();
  await save(card);
  await card.getByText("Corrected by a person.").waitFor();
  await back.click();
  await question.getByRole("alert").waitFor();
  assert.match(await question.getByRole("alert").textContent(), /Robin already corrected this/);
  assert.equal((await report()).rounds[4].side, "defense");
});

pageTest("text for a kill that somebody took out of the round comes back with the question", async () => {
  await scene({ scene: "small" });
  const page = await open();
  const question = page.locator(".question");
  const skip = () => question.getByRole("button", { name: /^Skip/ }).click();
  for (let skips = 0; skips < 2; skips += 1) await skip();
  await question.getByRole("button", { name: /^Correct Tamsin/ }).click();
  await killer(question).fill("Oslo");
  await robin(3, (await report()).rounds[2].kills[1].key, { rejected: true });
  await save(question);
  await question.getByRole("alert").waitFor();
  await skip();
  await question.getByRole("button", { name: "Look at them again" }).click();
  for (let skips = 0; skips < 2; skips += 1) await skip();
  assert.equal(await killer(question).inputValue(), "Oslo");
  assert.match(await question.textContent(), /The report now says: this kill did not happen/);
  await question.getByRole("button", { name: "Cancel" }).click();
  await question.getByText("A person said that this did not happen").waitFor();
});

pageTest("corrections to check are kept or taken back, and the recording is read again", async () => {
  await scene({ scene: "small" });
  const [first] = (await report()).rounds;
  await robin(1, first.kills[0].key, { killer: "Juno" });
  await robin(1, first.kills[1].key, { victim: "Tamsin" });
  await robin(4, null, { complete: true });
  await scene({ read_again: 1 });
  await scene({ older_reader: 1 });
  const page = await open();
  const items = page.locator(".check-item");
  assert.equal(await items.count(), 3);
  await items.filter({ hasText: "other names" }).getByRole("button", { name: /^Keep it/ }).click();
  await page.waitForFunction(() => document.querySelectorAll(".check-item").length === 2);
  assert.match(await focused(page), /Corrections to check: 2/);
  await items.filter({ hasText: "round is right" }).getByRole("button", { name: /confirm it again/ }).click();
  await page.waitForFunction(() => document.querySelectorAll(".check-item").length === 1);
  await items.getByRole("button", { name: /^Take it back/ }).click();
  await page.waitForFunction(() => !document.querySelector(".check-item"));
  const again = page.getByRole("button", { name: "Read again with the newest reader" });
  assert.match(await page.locator(".alert", { has: again }).textContent(), /reads the whole recording.*Your corrections stay/s);
  await scene({ posts: 0, fail: 500 });
  await again.click();
  await page.getByText("is not being read again").waitFor();
  assert.equal((await scene({ fail: "null" })).posts, 1);
  // The report's own field takes the place of the notice.
  const other = await open({ change: (part) => { part.read_again = []; } });
  assert.equal(await other.getByRole("button", { name: /^Read again/ }).count(), 0);
});
