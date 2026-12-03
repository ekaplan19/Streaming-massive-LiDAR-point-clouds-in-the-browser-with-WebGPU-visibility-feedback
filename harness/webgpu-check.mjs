// Bu makinedeki gerçek tarayıcılarda (headed) WebGPU'yu doğrular.
// Kullanım: node harness/webgpu-check.mjs  (FORCE_DGPU=1 ile --force_high_performance_gpu)
// Sonuç: results/webgpu-check.default-gpu.json veya results/webgpu-check.dgpu.json
import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { startServer } from "./server.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const BROWSERS = {
  chrome: process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
  edge: "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
};
const server = await startServer(8124);
const results = {};
for (const [name, exe] of Object.entries(BROWSERS)) {
  if (!fs.existsSync(exe)) continue;
  const browser = await chromium.launch({ executablePath: exe, headless: false, args: process.env.FORCE_DGPU ? ["--force_high_performance_gpu"] : [] });
  const page = await browser.newPage();
  await page.goto("http://127.0.0.1:8124/viewers/webgpu-check/index.html");
  await page.waitForFunction(() => window.__webgpu, null, { timeout: 30000 });
  results[name] = { version: browser.version(), ...(await page.evaluate(() => window.__webgpu)) };
  const gpuPage = await browser.newPage();
  await gpuPage.goto("chrome://gpu");
  results[name].gpuStatus = await gpuPage.evaluate(() => {
    const t = document.querySelector("info-view")?.shadowRoot?.textContent || document.body.innerText;
    const m = t.match(/WebGPU:\s*([^\n]+)/);
    return m ? m[1].trim() : null;
  }).catch(() => null);
  await browser.close();
}
server.close();
const out = path.join(ROOT, "results", process.env.FORCE_DGPU ? "webgpu-check.dgpu.json" : "webgpu-check.default-gpu.json");
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, JSON.stringify({ date: new Date().toISOString(), results }, null, 2));
console.log(JSON.stringify(results, null, 2));
