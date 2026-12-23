// Starts the real backend and the built website for one test file, and holds what every test does with a page.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer } from "node:net";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const website = fileURLToPath(new URL("..", import.meta.url));
const started = [];
let api;
let web;
let browser;

async function freePort() {
  const server = createServer();
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  await new Promise((resolve) => server.close(resolve));
  return port;
}

function start(command, args, env) {
  const child = spawn(command, args, { cwd: website, env: { ...process.env, ...env }, stdio: ["ignore", "pipe", "pipe"] });
  let output = "";
  for (const stream of [child.stdout, child.stderr]) stream.on("data", (text) => { output = (output + text).slice(-4000); });
  started.push(child);
  return async (url) => {
    const until = Date.now() + 60_000;
    while (Date.now() < until && child.exitCode === null && child.signalCode === null) {
      if (await fetch(url).then((response) => response.ok, () => false)) return;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    throw new Error(`${command} ${args[0]} did not start:\n${output}`);
  };
}

export function withServers() {
  before(async () => {
    const [apiPort, webPort] = [await freePort(), await freePort()];
    api = `http://127.0.0.1:${apiPort}`;
    web = `http://127.0.0.1:${webPort}`;
    const backend = start(process.env.PYTHON || "python3", ["browser-tests/server.py", String(apiPort)]);
    const pages = start(process.execPath, ["node_modules/next/dist/bin/next", "start", "--hostname", "127.0.0.1", "--port", String(webPort)], { BACKEND_URL: api });
    const path = process.env.BROWSER_PATH;
    [browser] = await Promise.all([
      chromium.launch(path ? { executablePath: path } : { channel: "chrome" }), backend(`${api}/_test`), pages(web),
    ]);
  }, { timeout: 90_000 });
  after(async () => {
    await browser?.close();
    for (const child of started) child.kill();
  });
}

/** One test with a page of its own. */
export function pageTest(name, run) {
  test(name, { timeout: 30_000 }, async (t) => {
    try {
      await run(t);
    } finally {
      for (const context of browser.contexts()) await context.close();
    }
  });
}

export async function scene(query) {
  return (await fetch(`${api}/_test?${new URLSearchParams(query)}`)).json();
}

async function address(base, path) {
  return `${base}/${path}/Harbor%20Foxes?meta_window_id=${encodeURIComponent((await scene({})).window)}`;
}

/** The rounds in the report as the app gives it now. */
export async function report() {
  return (await (await fetch(await address(api, "workflow/dossiers"))).json()).machine_read_rounds;
}

/** Somebody else saves a correction, with what the report shows now. */
export async function robin(number, key, change) {
  const round = (await report()).rounds[number - 1];
  const response = await fetch(`${api}/workflow/readings/corrections`, {
    method: "POST", headers: { "Content-Type": "application/json", "x-second": "1" },
    body: JSON.stringify({ map_game_id: Number(round.map_game_id), key: key ?? round.key, change, author: "Robin", reason: "Seen.", saw: round.state }),
  });
  assert.equal(response.status, 200, await response.text());
}

/** Open the report. change can damage it on its way to the page. */
export async function open({ name = "Dana", change } = {}) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, reducedMotion: "reduce" });
  context.setDefaultTimeout(5000);
  if (name) await context.addInitScript((saved) => localStorage.setItem("tacticue-corrected-by", saved), name);
  const page = await context.newPage();
  page.errors = [];
  page.on("pageerror", (error) => page.errors.push(String(error)));
  if (change) {
    await page.route("**/api/workflow/dossier/**", async (route) => {
      const response = await route.fetch();
      const payload = await response.json();
      change(payload.machine_read_rounds);
      await route.fulfill({ json: payload });
    });
  }
  await page.goto(await address(web, "dossier"));
  await page.locator("#app-rounds, main .alert").first().waitFor();
  return page;
}

/** Open the page of a batch that the backend answers like this. */
export async function openBatch(batch) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
  context.setDefaultTimeout(5000);
  const page = await context.newPage();
  await page.route(`**/api/workflow/batches/${batch.id}`, (route) => route.fulfill({ json: batch }));
  await page.goto(`${web}/upload?batch=${batch.id}`);
  await page.locator("#available-heading").waitFor();
  return page;
}

export async function openRound(page, number) {
  const card = page.locator(".app-round").nth(number - 1);
  await card.locator("summary").first().click();
  await card.getByRole("button", { name: /^Add a missed kill/ }).waitFor();
  return card;
}

export async function saved(page, text = "Saved.") {
  await page.waitForFunction((words) => document.querySelector(".saved-note").textContent.includes(words), text);
  return page.locator(".saved-note").textContent();
}

export const save = (place) => place.getByRole("button", { name: "Save", exact: true }).click();
export const killer = (place) => place.getByLabel("Killer", { exact: true });
export const focused = (page) => page.evaluate(() => document.activeElement.textContent.trim());
