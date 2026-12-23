import assert from "node:assert/strict";

import { killer, open, openRound, pageTest, report, robin, saved, scene, withServers } from "./page.js";

withServers();

// Every picture of the recording shows how many tenths of a second came before it, as white blocks in the scoreboard.
const shownInPicture = (video) => video.evaluate((clip) => {
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [1280, 720];
  const context = canvas.getContext("2d");
  context.drawImage(clip, 0, 0, 1280, 720);
  const isWhite = (bit) => context.getImageData(40 + 16 * bit + 8, 110, 1, 1).data[0] > 128;
  if (!isWhite(0)) throw new Error("this picture shows no time");
  return Array.from({ length: 11 }, (_, bit) => (isWhite(bit + 1) ? 2 ** bit : 0)).reduce((sum, value) => sum + value) * 100;
});

const goTo = (video, seconds) => video.evaluate((clip, to) => new Promise((resolve) => {
  clip.pause();
  clip.addEventListener("seeked", () => setTimeout(resolve, 50), { once: true });
  clip.currentTime = to;
}), seconds);

pageTest("a missed kill gets the time of the picture, in a clip of a kill and in one of the end of a round", async () => {
  await scene({ scene: "as read" });
  const rounds = (await report()).rounds;
  const starts = rounds[0].clip_starts;
  assert.ok(new Set(Object.values(starts)).size > 1, `the clips of round 1 start at one place: ${JSON.stringify(starts)}`);
  const page = await open();
  const card = await openRound(page, 1);
  await card.getByRole("button", { name: /^Add a missed kill/ }).click();
  const time = card.getByLabel("Time in the recording");
  const use = card.getByRole("button", { name: "Use this moment" });
  // Nobody has looked at a clip yet, so there is no moment.
  await use.click();
  assert.match(await card.getByRole("alert").textContent(), /Play a clip of this round and pause it/);
  assert.equal(await time.inputValue(), "");
  const ms = async () => {
    const [, minutes, seconds, part] = (await time.inputValue()).match(/^0:(\d\d):(\d\d)\.(\d{3})$/);
    return (Number(minutes) * 60 + Number(seconds)) * 1000 + Number(part);
  };
  const seen = new Set();
  for (const play of await card.getByRole("button", { name: /^Play clip/ }).all()) {
    // The label changes when the clip is open, so the button is found again by its place.
    await play.evaluate((button) => button.click());
    const video = card.locator("video");
    await video.waitFor();
    for (const at of [1.31, 2.55]) {
      await goTo(video, at);
      const shown = await shownInPicture(video);
      await use.click();
      const taken = await ms();
      seen.add(shown);
      // Ten pictures a second: the picture and the start of the clip can each be a tenth of a second old.
      assert.ok(taken - shown >= 0 && taken - shown < 200, `the picture is from ${shown} ms, and the button gave ${taken}`);
    }
    await card.getByRole("button", { name: /^Close clip/ }).click();
  }
  assert.ok(seen.size >= 4, [...seen].join());
  assert.deepEqual(page.errors, []);
});

pageTest("the moment is taken by keyboard, saved, undone and refused like a typed one", async () => {
  await scene({ scene: "as read" });
  const before = JSON.stringify(await report());
  const [round] = JSON.parse(before).rounds;
  const page = await open();
  const card = await openRound(page, 1);
  const press = async (button) => { await button.focus(); await page.keyboard.press("Enter"); };
  await press(card.getByRole("button", { name: /^Add a missed kill/ }));
  await press(card.getByRole("button", { name: /^Play clip/ }).first());
  const video = card.locator("video");
  await video.waitFor();
  const use = card.getByRole("button", { name: "Use this moment" });
  const add = card.getByRole("button", { name: "Add this kill" });
  await goTo(video, 0.4);
  // Pressing the button also stops a clip that is still playing.
  await video.evaluate((clip) => clip.play());
  await press(use);
  assert.equal(await video.evaluate((clip) => clip.paused), true);
  await saved(page, "Time set to 0:00:");
  const taken = await card.getByLabel("Time in the recording").inputValue();
  const [near] = round.kills;
  const victims = (await report()).rounds[0].kills.map((kill) => kill.victim);
  await killer(card).fill("Quill");
  await card.getByLabel("Killed player", { exact: true }).fill("Oslo");
  await card.getByLabel("Team of the killer").selectOption("opponent");
  await card.getByLabel("Team of the killed player").selectOption("target_team");
  await scene({ fail: 500 });
  await press(add);
  await card.getByRole("alert").getByText(/was not saved/).waitFor();
  assert.equal(await card.getByLabel("Time in the recording").inputValue(), taken, "a refused save keeps the time");
  await scene({ fail: "null" });
  // Somebody else changed the round in the meantime.
  await robin(1, null, { side: round.side === "attack" ? "defense" : "attack" });
  await press(add);
  await card.getByRole("alert").getByText(/has changed since the page was opened/).waitFor();
  await press(add);
  await saved(page);
  const now = (await report()).rounds[0];
  assert.equal(now.kills.length, victims.length + 1);
  const own = now.kills.find((kill) => kill.victim === "Oslo");
  assert.equal(taken.endsWith(String(own.timestamp_ms % 1000).padStart(3, "0")), true, `${taken} and ${own.timestamp_ms}`);
  // Its own clip was cut now, and says where it starts too.
  assert.ok(own.evidence_ids[0] in now.clip_starts);
  await robin(1, null, null);
  await page.reload();
  const again = await openRound(page, 1);
  await again.locator(".corrected-note").getByRole("button", { name: /^Undo/ }).click();
  await page.waitForFunction(() => !document.querySelector(".app-round[open] .corrected-note"));
  assert.ok(JSON.stringify(await report()) === before);

  // A kill that the report already has is refused as before, whoever gave its time.
  await again.getByRole("button", { name: /^Add a missed kill/ }).click();
  await again.getByLabel("Time in the recording").fill(`0:00:0${Math.floor(near.timestamp_ms / 1000)}.${String(near.timestamp_ms % 1000).padStart(3, "0")}`);
  await killer(again).fill(near.killer);
  await again.getByLabel("Killed player", { exact: true }).fill(near.victim);
  await again.getByRole("button", { name: "Add this kill" }).click();
  await again.getByRole("alert").getByText(/already has this kill/).waitFor();
  assert.deepEqual(page.errors, []);
});

pageTest("a clip that has not loaded yet shows no moment", async () => {
  await scene({ scene: "as read" });
  const page = await open();
  let load;
  const held = new Promise((resolve) => { load = resolve; });
  await page.route("**/evidence/**", async (route) => { await held; await route.continue(); });
  const card = await openRound(page, 1);
  await card.getByRole("button", { name: /^Add a missed kill/ }).click();
  await card.getByRole("button", { name: /^Play clip/ }).nth(1).click();
  const video = card.locator("video");
  await video.waitFor();
  // Somebody presses play, and there is no picture yet.
  await video.evaluate((clip) => new Promise((resolve) => {
    clip.addEventListener("play", () => setTimeout(resolve), { once: true });
    clip.pause();
    clip.play().catch(() => {});
  }));
  const use = card.getByRole("button", { name: "Use this moment" });
  const time = card.getByLabel("Time in the recording");
  await use.click();
  assert.match(await card.getByRole("alert").textContent(), /Play a clip of this round and pause it/);
  assert.equal(await time.inputValue(), "");
  load();
  await page.waitForFunction(() => document.querySelector(".app-round video").readyState >= 2);
  await use.click();
  assert.match(await time.inputValue(), /^0:00:\d\d\.\d{3}$/);
  assert.deepEqual(page.errors, []);
});

pageTest("there is no such button where the report does not know the place of a clip", async () => {
  await scene({ scene: "as read" });
  const page = await open({ change: (part) => { delete part.rounds[0].clip_starts; part.rounds[1].clip_starts = {}; } });
  for (const number of [1, 2]) {
    const card = await openRound(page, number);
    await card.getByRole("button", { name: /^Add a missed kill/ }).click();
    await card.getByLabel("Time in the recording").waitFor();
    assert.equal(await card.getByRole("button", { name: "Use this moment" }).count(), 0);
  }
  assert.deepEqual(page.errors, []);
});
