// What the head of a report and the page of a batch say, also on a narrow screen.
import assert from "node:assert/strict";
import { open, openBatch, pageTest, scene, withServers } from "./page.js";

withServers();

pageTest("the head names the event, not its id", async () => {
  const { window: id } = await scene({ scene: "small" });
  const page = await open();
  const head = page.locator(".page-header p");
  assert.equal(await head.textContent(), "VCT 2025 EMEA Stage 2, Stage 2 Groups, VALORANT 11.0");
  assert.match(id, /&/, "the id is the one that must not be shown");
  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  assert.deepEqual(page.errors, []);
});

pageTest("a run that kept the earlier result names what the report has, and not that no map was found", async () => {
  const row = { index: 0, source: "/recordings/map.mp4", status: "failed", progress: 50, stages: [], error: "It stopped.", stopped: null, no_rounds: null };
  const batch = { id: "one", status: "partial", progress: 100, target_team: "Harbor Foxes", meta_window_id: "a&b@1", meta_window_name: "Stage 2", partial: true, map_games: [], error: null };
  const text = async (more) => (await openBatch({ ...batch, sources: [{ ...row, ...more }] })).locator("main").innerText();
  const kept = await text({ report_has: ["Ascent", "Bind"] });
  assert.equal(kept.split("This run saved no map. The report has Ascent and Bind from an earlier run.").length, 3, "in the list and in the last line");
  assert.doesNotMatch(kept, /No Map Games|0 Map Games/);
  assert.match(await text({}), /No Map Games were indexed/);
});
