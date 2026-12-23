// What the head of a report says, on a wide and on a narrow screen.
import assert from "node:assert/strict";
import { open, pageTest, scene, withServers } from "./page.js";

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
