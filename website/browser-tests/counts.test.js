import assert from "node:assert/strict";

import { focused, killer, open, openRound, pageTest, report, robin, save, saved, scene, withServers } from "./page.js";

withServers();

pageTest("a count opens its rounds and clips, by the team that had the first kill", async () => {
  await scene({ scene: "big" });
  const part = await report();
  const page = await open();
  const table = page.locator(".count-table").first();
  const panel = table.locator(".count-panel");
  const heads = async () => Object.fromEntries((await panel.locator("h4").allTextContents()).map((text) => text.match(/(.+): (\d+) rounds?/).slice(1)));
  for (const side of ["attack", "defense"]) {
    const own = part.claims.filter((row) => row.official_map === null && row.side === side);
    const won = own.find((row) => row.kind === "rounds_won");
    const kills = own.filter((row) => row.kind === "first_kills");
    await table.getByRole("button", { name: new RegExp(`rounds won on ${side}`) }).first().click();
    assert.deepEqual(await heads(), { Won: String(won.count), Lost: String(won.out_of - won.count) });
    await table.getByRole("button", { name: new RegExp(`^Known in .*first kills on ${side}`) }).click();
    const ours = kills.filter((row) => row.player).reduce((sum, row) => sum + row.count, 0);
    assert.deepEqual(await heads(), { "First kill by Harbor Foxes": String(ours), "First kill by the other team": String(kills[0].out_of - ours) });
    await table.getByRole("button", { name: new RegExp(`not counted.*rounds won on ${side}`) }).click();
    assert.deepEqual(await heads(), { "Not counted": String(won.left_out.length) });
    assert.match(await panel.locator("li").first().textContent(), /its winner is unknown/);
  }
  await panel.getByRole("button", { name: /^Play clip/ }).first().click();
  await page.waitForFunction(() => document.querySelector(".count-panel video")?.readyState >= 2);
  await panel.locator("li a").first().click();
  assert.match(await focused(page), /^Round \d+/);
  await page.goBack();
  await page.waitForFunction(() => /, round \d+$/.test(document.activeElement.textContent));
  // The text of a closed round is in the page, for the browser's own search.
  assert.match(await page.locator(".app-round").nth(3).evaluate((card) => `${card.open} ${card.textContent}`), /^false .*killed/);
  assert.deepEqual(page.errors, []);
});

pageTest("maps without an official match are a group with its own counts, questions, clips and corrections", async () => {
  await scene({ scene: "match not known" });
  const part = await report();
  const [id] = part.unknown_match.map_game_ids;
  const page = await open();
  const group = page.getByRole("region", { name: "Match not known", exact: true });
  assert.match(await group.textContent(), /The match is not known\. Teams are named as on the scoreboard\./);
  assert.deepEqual(await group.locator("article h3").allTextContents(), ["unknown map 2: FXS vs River City"]);
  assert.equal(await group.locator(".app-round").count(), part.rounds.filter((row) => row.map_game_id === id).length);
  // Its counts have only its own rounds, and the counts above have none of them.
  const captions = (place) => place.locator(".count-table caption").allTextContents();
  assert.deepEqual(await captions(group), ["Rounds won and first kills on unknown map 2"]);
  assert.deepEqual(await captions(page), ["Rounds won and first kills on Ascent", "Rounds won and first kills on unknown map 2"]);
  assert.equal((await page.locator("#maps").textContent()).includes("unknown map 2"), false);
  await group.getByRole("button", { name: /rounds won on attack/ }).first().click();
  await group.locator(".count-panel").getByRole("button", { name: /^Play clip/ }).first().click();
  await page.waitForFunction(() => document.querySelector(".count-panel video")?.readyState >= 2);
  // Every round of the official map counts, so the first question is about this one, and its answer changes its own counts.
  const question = page.locator(".question");
  assert.match(await question.locator("h3").textContent(), /Round 5 on unknown map 2/);
  await question.getByLabel("Attack").check();
  await save(question);
  await saved(page, "Round 5 on unknown map 2 is in every count");
  assert.equal(await page.getByRole("button", { name: "Look for the match again" }).count(), 1);
  assert.deepEqual(page.errors, []);
});

pageTest("an answer to a question counts, leads on and can be taken back, with the keyboard", async () => {
  await scene({ scene: "small" });
  const before = JSON.stringify(await report());
  const page = await open({ name: null });
  const question = page.locator(".question");
  // The side opens four counts, so it is asked for first.
  assert.match(await question.locator("h3").textContent(), /Round 5 on Ascent/);
  await question.getByLabel("Attack").focus();
  await page.keyboard.press("Space");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog", { name: "Who is correcting?" });
  await dialog.waitFor();
  await page.keyboard.press("Enter");
  assert.match(await dialog.textContent(), /Enter your name first/);
  await page.keyboard.type("Dana");
  await page.keyboard.press("Enter");
  await saved(page, "Round 5 on Ascent is in every count");
  await page.waitForFunction(() => /Round 2/.test(document.activeElement.textContent));
  await question.getByRole("button", { name: /^Take that back/ }).click();
  await page.waitForFunction(() => /Round 5/.test(document.activeElement.textContent));
  assert.ok(JSON.stringify(await report()) === before);
  assert.deepEqual(page.errors, []);
});

pageTest("typed text keeps the question, and a confirmation waits for it", async () => {
  await scene({ scene: "small" });
  const page = await open();
  const question = page.locator(".question");
  for (let skips = 0; skips < 2; skips += 1) await question.getByRole("button", { name: /^Skip/ }).click();
  assert.match(await question.locator("h3").textContent(), /Round 3/);
  await question.getByRole("button", { name: /^Add a missed kill/ }).click();
  await killer(question).fill("Juno");
  await question.getByRole("button", { name: /^Everything here is right/ }).click();
  assert.match(await question.getByRole("alert").textContent(), /is not saved/);
  assert.equal((await scene({})).posts, 0);
  // Skipping the round and coming back.
  await question.getByRole("button", { name: /^Skip/ }).click();
  await question.getByRole("button", { name: "Look at them again" }).click();
  for (let skips = 0; skips < 2; skips += 1) await question.getByRole("button", { name: /^Skip/ }).click();
  assert.equal(await killer(question).inputValue(), "Juno");
  await question.getByRole("button", { name: "Cancel" }).click();
  await question.getByRole("button", { name: /^Everything here is right/ }).click();
  await saved(page, "Round 3 on Ascent is in every count");
});

pageTest("a confirmed round is not asked about again when that settles nothing", async () => {
  await scene({ scene: "one moment" });
  const page = await open();
  await page.locator(".question").getByRole("button", { name: /^Everything here is right/ }).click();
  await saved(page, "two kills came at the same moment");
  await page.reload();
  await page.locator(".count-table").waitFor();
  assert.equal(await page.locator(".question").count(), 0);
});

pageTest("only what differs from the official record is asked, with both values", async () => {
  await scene({ scene: "habit" });
  await scene({ differs: JSON.stringify({ 1: ["The app read Harbor Foxes on attack, but in the official record they were on defense"] }) });
  const page = await open();
  const question = page.locator(".question");
  while (!/Round 1 on/.test(await question.locator("h3").textContent())) await question.getByRole("button", { name: /^Skip/ }).click();
  assert.match(await question.textContent(), /on attack, but in the official record they were on defense/);
  assert.equal(await question.getByText("Who won this round?").count(), 0);
  assert.equal(await question.getByText("Are these all the kills").count(), 0);
  assert.equal(await question.getByText("Which side were Harbor Foxes on?").count(), 1);
});

pageTest("two maps with one name, and one map in two recordings, are told apart", async () => {
  await scene({ scene: "one name" });
  let page = await open();
  const won = page.locator(".count-table").getByRole("button", { name: /rounds won on attack/ }).first();
  assert.match(await won.textContent(), /^Won 2 rounds, lost 2 rounds/);
  await won.click();
  const lines = await page.locator(".count-panel li .round-ref-text").allTextContents();
  assert.equal(new Set(lines).size, 4, lines.join());

  await scene({ scene: "two recordings" });
  page = await open();
  const counted = (await report()).claims[0].left_out[0].map_game_id;
  const other = (await report()).rounds.findIndex((round) => round.map_game_id !== counted) + 1;
  const card = await openRound(page, other);
  await card.getByRole("button", { name: /^Correct winner or side/ }).click();
  await card.getByLabel("Defense").check();
  await save(card);
  const text = await saved(page);
  assert.match(text, /use another recording/);
  assert.match(text, /still not in every count/);
});

pageTest("an old report opens, a damaged one is refused, and what a newer app adds is named", async () => {
  await scene({ scene: "small" });
  const old = await open({ change: (part) => {
    for (const name of ["claims", "findings", "corrections_to_check"]) delete part[name];
    for (const round of part.rounds) {
      for (const name of ["key", "state", "corrected", "read", "rejected_kills"]) delete round[name];
      for (const kill of round.kills) { delete kill.key; delete kill.corrected; }
    }
  } });
  assert.equal(await old.locator(".app-round").count(), 5);
  assert.equal(await old.locator(".question, .count-table").count(), 0);
  assert.equal(await old.locator(".app-round button", { hasText: /Correct|Add|Everything/ }).count(), 0);
  const damaged = await open({ change: (part) => { part.rounds.push(structuredClone(part.rounds[0])); } });
  assert.equal(await damaged.locator("#app-rounds").count(), 0);
  assert.match(await damaged.locator("main").textContent(), /invalid dossier/);
  const newer = await open({ change: (part) => { part.claims.push({ kind: "plants", text: "5 plants" }); } });
  assert.match(await newer.locator("#app-rounds").textContent(), /One count or finding is from a newer version/);
  assert.equal(await newer.locator(".count-table").count(), 1);
  assert.deepEqual([...old.errors, ...newer.errors], []);
});

pageTest("a finding shows how sure it is and the rounds behind it", async (t) => {
  await scene({ scene: "habit" });
  const { findings } = await report();
  if (!findings) return t.skip("this backend has no findings");
  const page = await open();
  const part = page.locator("section[aria-labelledby=findings-heading]");
  const [highlight] = findings.highlights;
  assert.ok(highlight, findings.why_none);
  const first = part.locator(".finding").first();
  for (const words of [highlight.sentence, highlight.sureness, highlight.checked, highlight.label]) assert.ok((await first.textContent()).includes(words), words);
  assert.equal(await first.locator(".round-links a").count(), highlight.to_confirm.length);
  await first.locator("summary").click();
  await first.locator("section").first().waitFor();
  assert.equal(await first.locator("section").first().locator("li").count(), highlight.rounds.length);
  // A person confirms a round, and the report still opens.
  await robin(1, null, { complete: true });
  await page.reload();
  await page.locator(".app-round").first().waitFor();
  await scene({ scene: "small" });
  await page.reload();
  await page.locator("#findings-heading", { hasText: /^Findings$/ }).waitFor();
  assert.ok((await part.textContent()).includes((await report()).findings.why_none));
  assert.equal(await part.getByText("means").count(), 0);
});

pageTest("a highlight without a label is shown with the rounds to confirm", async (t) => {
  await scene({ scene: "wins after" });
  const { findings } = await report();
  if (!findings) return t.skip("this backend has no findings");
  const highlight = findings.highlights.find((row) => row.label === "");
  assert.ok(highlight, "no highlight without a label");
  const page = await open();
  const shown = page.locator(".finding", { hasText: highlight.sentence }).first();
  assert.ok((await shown.textContent()).includes(highlight.checked));
  assert.equal(await shown.locator(".status-badge").count(), 0);
  assert.equal(await shown.locator(".round-links a").count(), highlight.to_confirm.length);
  assert.deepEqual(page.errors, []);
});
