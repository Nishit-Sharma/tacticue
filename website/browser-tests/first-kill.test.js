import assert from "node:assert/strict";

import { open, openRound, pageTest, report, robin, saved, scene, withServers } from "./page.js";

withServers();

const questionOf = (page) => page.locator(".question");
const thisOne = (page, words) => questionOf(page).getByRole("button", { name: new RegExp(`^This one : ${words}`) });
const cannotTell = (page) => questionOf(page).getByRole("button", { name: "I can’t tell" });
const firsts = async () => (await report()).rounds.map((round) => round.first_said);

pageTest("the first kill is asked for, answered by keyboard, taken back and undone on the round", async () => {
  await scene({ scene: "late" });
  const before = JSON.stringify(await report());
  const page = await open();
  const question = questionOf(page);
  await question.getByText("Which kill came first?").waitFor();
  assert.match(await question.textContent(), /Help the app: 2 rounds/);
  assert.equal(await question.getByRole("button", { name: /^This one/ }).count(), 2);
  assert.equal(await question.getByText("Are these all the kills").count(), 0);
  // The clip is there, and each kill can be looked at.
  assert.equal(await question.locator("video").count(), 1);
  assert.equal(await question.getByRole("button", { name: /^Play clip/ }).count(), 2);
  await thisOne(page, "Vesper killed Juno").focus();
  await page.keyboard.press("Enter");
  assert.match(await saved(page), /Saved. Round 1 on Ascent is in every count/);
  await page.waitForFunction(() => document.querySelector("#questions-heading").textContent.startsWith("Round 2"));
  await page.waitForFunction(() => document.activeElement.id === "questions-heading");
  const [round] = (await report()).rounds;
  assert.equal(round.first_said, round.kills[1].key);
  await question.getByRole("button", { name: /^Take that back/ }).click();
  await page.waitForFunction(() => document.querySelector("#questions-heading").textContent.startsWith("Round 1"));
  assert.deepEqual(await firsts(), [null, null, null]);
  await thisOne(page, "Kestrel killed Quill").click();
  await saved(page);
  const card = await openRound(page, 1);
  assert.match(await card.locator(".corrected-note").textContent(), /A person says that this kill came first: Kestrel killed Quill/);
  await card.getByRole("button", { name: /^Undo/ }).click();
  await page.waitForFunction(() => !document.querySelector(".app-round[open] .corrected-note"));
  assert.ok(JSON.stringify(await report()) === before);
  assert.deepEqual(page.errors, []);
});

pageTest("who cannot tell is not asked again in this visit, also after another page, and saves nothing", async () => {
  await scene({ scene: "late", posts: 0 });
  const page = await open();
  for (const number of [1, 2]) {
    await questionOf(page).getByText(`Round ${number} on Ascent`, { exact: true }).waitFor();
    await cannotTell(page).focus();
    await page.keyboard.press("Enter");
  }
  await questionOf(page).getByText("No open questions").waitFor();
  await page.waitForFunction(() => document.activeElement.id === "questions-heading");
  assert.equal(await questionOf(page).getByRole("button", { name: "Look at them again" }).count(), 0);
  assert.equal((await scene({})).posts, 0);
  await page.getByRole("link", { name: "Home" }).click();
  await page.waitForURL(/\/$/);
  await page.goBack();
  await page.locator("#app-rounds").waitFor();
  assert.equal(await questionOf(page).count(), 0);
  // Skipping is another thing: the question comes back.
  await page.reload();
  await questionOf(page).getByRole("button", { name: /^Skip/ }).click();
  await cannotTell(page).click();
  await questionOf(page).getByRole("button", { name: "Look at them again" }).click();
  await page.waitForFunction(() => document.activeElement.id === "questions-heading" && document.activeElement.textContent === "Round 1 on Ascent");
  assert.deepEqual(page.errors, []);
});

pageTest("two windows and a refused save", async () => {
  await scene({ scene: "late" });
  const page = await open();
  const question = questionOf(page);
  await scene({ fail: 500 });
  await thisOne(page, "Kestrel killed Quill").click();
  await question.getByRole("alert").getByText(/was not saved/).waitFor();
  await scene({ fail: "null" });
  // Somebody else said something else first.
  const [round] = (await report()).rounds;
  await robin(1, null, { first: round.kills[1].key });
  await thisOne(page, "Kestrel killed Quill").click();
  await question.getByText(/somebody has answered this/).waitFor();
  assert.deepEqual((await firsts())[0], round.kills[1].key);
  assert.equal(await question.getByRole("button", { name: /^This one/ }).count(), 0);
  await question.getByRole("button", { name: /^Skip/ }).click();
  // Another kill is corrected in between, so the choice is another one now.
  await robin(2, (await report()).rounds[1].kills[0].key, { killer: "Oslo" });
  await thisOne(page, "Kestrel killed Quill").click();
  await question.getByRole("alert").getByText(/has changed since the page was opened/).waitFor();
  await thisOne(page, "Oslo killed Quill").click();
  await saved(page);
  assert.equal((await report()).rounds[1].first_said, (await report()).rounds[1].kills[0].key);
  assert.deepEqual(page.errors, []);
});

pageTest("an answer that no longer fits is listed to check, and only the answer is taken back", async () => {
  await scene({ scene: "late" });
  const { key, kills } = (await report()).rounds[0];
  await robin(1, null, { winner: "opponent" });
  await robin(1, null, { first: kills[0].key });
  await robin(1, kills[1].key, { killer: "Pike" });
  const page = await open();
  const item = page.locator(".check-item");
  assert.match(await item.textContent(), /which kill came first, is no longer used, because the round now shows other kills or times/);
  assert.equal(await item.getByRole("button").count(), 1);
  await item.getByRole("button", { name: /^Take it back/ }).click();
  await page.waitForFunction(() => !document.querySelector(".check-item"));
  const [round] = (await report()).rounds;
  assert.deepEqual([round.key, round.winner, round.first_said, round.can_be_first.length], [key, "opponent", null, 2]);
  const card = await openRound(page, 1);
  assert.equal(await card.getByText(/kill came first/).count(), 0);
  assert.deepEqual(page.errors, []);
});

pageTest("confirming the kills of a round with a late one leads to this question", async () => {
  await scene({ scene: "late" });
  await robin(2, null, { complete: true });
  const page = await open();
  await questionOf(page).getByRole("button", { name: /^Skip/ }).click();
  await questionOf(page).getByText(/a person confirmed the kills, but one of them may be late/).waitFor();
  await thisOne(page, "Marrow killed Juno").click();
  await saved(page, "is in every count");
  const card = await openRound(page, 2);
  await card.getByRole("button", { name: /^Undo this the first kill/ }).click();
  await page.waitForFunction(() => !document.querySelector(".app-round[open] .corrected-note").textContent.includes("came first"));
  const round = (await report()).rounds[1];
  assert.deepEqual([round.reviewed, round.first_said], [true, null]);
  assert.deepEqual(page.errors, []);
});
