// Capture the README screenshots from a running deployment.
//
//   BASE_URL=https://hybrid-rag-research-assistant.vercel.app \
//   OUT_DIR=../../screenshots node capture.mjs
//
// Both variables are optional: BASE_URL defaults to the public demo and OUT_DIR
// defaults to the repository's screenshots/ directory. Run
// scripts/refresh_screenshots.sh instead if dependencies are not installed yet.
import { chromium } from "playwright";
import { fileURLToPath } from "node:url";
import path from "node:path";
import fs from "node:fs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BASE = (process.env.BASE_URL || "https://hybrid-rag-research-assistant.vercel.app").replace(/\/$/, "");
const OUT = path.resolve(process.env.OUT_DIR || path.join(HERE, "..", "..", "screenshots"));

fs.mkdirSync(OUT, { recursive: true });

const shot = (page, name) => page.screenshot({ path: path.join(OUT, name) });

async function settle(page, ms = 900) {
  await page.waitForTimeout(ms);
}

async function captureDesktop(browser) {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 960 },
    deviceScaleFactor: 2,
  });

  await page.goto(BASE, { waitUntil: "networkidle" });
  await page.waitForTimeout(1200);
  await shot(page, "01-ask-empty.png");

  // The retrieval controls: mode pill and the open top-k menu.
  const topK = page.locator(".select-trigger");
  await topK.scrollIntoViewIfNeeded();
  await page.waitForTimeout(300);
  await topK.click();
  await page.waitForSelector(".select-list");
  await page.waitForTimeout(350);
  const controls = await page.locator(".ask-controls").boundingBox();
  const menu = await page.locator(".select-list").boundingBox();
  const left = Math.min(controls.x, menu.x);
  const top = Math.min(controls.y, menu.y);
  const right = Math.max(controls.x + controls.width, menu.x + menu.width);
  const bottom = Math.max(controls.y + controls.height, menu.y + menu.height);
  await page.screenshot({
    path: path.join(OUT, "09-topk-menu.png"),
    clip: { x: left - 24, y: top - 20, width: right - left + 88, height: bottom - top + 40 },
  });
  await page.keyboard.press("Escape");
  await page.waitForSelector(".select-list", { state: "detached" });

  // Ask a real question through the example chip.
  await page.getByRole("button", { name: /What is the detection range/i }).click();
  await page.waitForSelector(".answer-card", { timeout: 60000 });
  await settle(page);
  await shot(page, "02-verified-answer.png");

  // Show the retrieval score breakdown expanded.
  await page.locator(".passage-head").first().click();
  await page.waitForTimeout(400);
  await page.locator(".answer-card").screenshot({
    path: path.join(OUT, "03-answer-closeup.png"),
  });

  // The in-app API panel that replaces the raw /api/health and /docs links.
  await page.getByRole("button", { name: /Live API|Connecting/i }).click();
  await page.waitForSelector(".side-panel");
  await settle(page, 700);
  await shot(page, "08-api-panel.png");
  await page.getByRole("button", { name: "Close panel" }).click();
  await page.waitForSelector(".side-panel", { state: "detached" });

  for (const [route, name] of [
    ["#corpus", "04-corpus.png"],
    ["#evaluation", "05-evaluation.png"],
    ["#architecture", "06-architecture.png"],
  ]) {
    await page.goto(`${BASE}/${route}`, { waitUntil: "networkidle" });
    await settle(page);
    await shot(page, name);
  }

  await page.close();
}

async function captureMobile(browser) {
  const page = await browser.newPage({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
  });
  await page.goto(BASE, { waitUntil: "networkidle" });
  await page.waitForTimeout(800);
  await shot(page, "07-mobile.png");
  await page.close();
}

const browser = await chromium.launch();
try {
  await captureDesktop(browser);
  await captureMobile(browser);
} finally {
  await browser.close();
}

console.log(`Screenshots written to ${OUT}`);
