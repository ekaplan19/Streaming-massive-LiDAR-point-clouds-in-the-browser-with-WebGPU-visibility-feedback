// Ölçüm koşucusu (Playwright + CDP). Tek bir matris dosyasındaki koşuları sırayla yürütür; biten koşuları atlar.
//
//   node harness/run.mjs <matrix.json> [--only <runId-alt-dizesi>]
//
// matrix.json: { "runs": [ { id, dataset, path, params: {policy, ...}, net: {mbps, rttMs}, rep } ], "oracle": [ {dataset, path} ] }
// Koşu çıktısı: results/raw/runs/<id>/{frames/k.png, frames.jsonl, run.json}
// Oracle (GT):  results/raw/gt/<dataset>/<path>/{color/k.png, class/k.png, frames.jsonl}
import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { startServer } from "./server.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CHROME = process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const PORT = 8130;
const CAPTURE_INTERVAL = 0.5;

const matrixFile = process.argv[2];
const onlyIdx = process.argv.indexOf("--only");
const only = onlyIdx > 0 ? process.argv[onlyIdx + 1] : null;
const matrix = JSON.parse(fs.readFileSync(matrixFile, "utf8"));
// İstemci, koşu boyunca değişmesin diye donmuş bir kopyadan sunulur (build/<snapshot>/client)
const SNAPSHOT = matrix.snapshot || null;
const CLIENT_PATH = SNAPSHOT ? `/build/${SNAPSHOT}/client/index.html` : "/client/index.html";

const server = await startServer(PORT);
let browser = null;
async function getBrowser() {
  if (browser?.isConnected()) return browser;
  browser = await chromium.launch({
    executablePath: CHROME, headless: false,
    args: [...(matrix.gpu === "igpu" ? [] : ["--force_high_performance_gpu"]), "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows", "--window-size=1300,800"],
  });
  return browser;
}

function clientUrl(dataset, params, viewer = null) {
  const p = new URLSearchParams({ tileset: `/data/3dtiles/${dataset}/tileset.json`, width: 1280, height: 720, ...params });
  // viewer: dış baseline sayfası (viewers/<ad>/index.html), aksi halde donmuş istemci
  return `http://127.0.0.1:${PORT}${viewer ? `/viewers/${viewer}/index.html` : CLIENT_PATH}?${p}`;
}

async function openPage(url, onFrame) {
  const b = await getBrowser();
  const ctx = await b.newContext({ viewport: { width: 1280, height: 720 } });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && !m.text().includes("favicon") && errors.push(m.text()));
  await page.exposeFunction("__benchFrame", onFrame);
  const cdp = await ctx.newCDPSession(page);
  await page.goto(url);
  await page.waitForFunction(() => window.benchReady === true, null, { timeout: 60000 });
  return { ctx, page, cdp, errors };
}

async function runOne(run) {
  const dir = path.join(ROOT, "results", "raw", "runs", run.id);
  if (fs.existsSync(path.join(dir, "run.json"))) return "skip";
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(path.join(dir, "frames"), { recursive: true });
  const camPath = JSON.parse(fs.readFileSync(path.join(ROOT, "harness", "paths", run.dataset, `${run.path}.json`), "utf8"));
  const metaLines = [];
  const pending = [];
  const onFrame = (k, b64, meta) => {
    const p = fs.promises.writeFile(path.join(dir, "frames", `${String(k).padStart(3, "0")}.png`), Buffer.from(b64, "base64"));
    pending.push(p);
    metaLines.push(JSON.stringify({ k, ...meta }));
    return p;
  };
  const { ctx, page, cdp, errors } = await openPage(clientUrl(run.dataset, { autostart: 0, ...run.params }, run.viewer), onFrame);

  // Ağ: soğuk cache + kısıtlama (bayt sayımı CDP'den, yalnızca tile içerikleri)
  await cdp.send("Network.enable");
  await cdp.send("Network.setCacheDisabled", { cacheDisabled: true });
  if (run.net) await cdp.send("Network.emulateNetworkConditions", {
    offline: false, latency: run.net.rttMs, downloadThroughput: (run.net.mbps * 1e6) / 8, uploadThroughput: (run.net.mbps * 1e6) / 8,
  });
  const reqUrl = new Map();
  let cdpBytes = 0, cdpTiles = 0, tPlay = null;
  const byteLog = []; // [t_s (oynatma başından), kümülatif bayt]
  cdp.on("Network.requestWillBeSent", (e) => reqUrl.set(e.requestId, e.request.url));
  // Yalnızca oynatma başladıktan sonraki veri istekleri (tile içerikleri; dış viewer'larda da /data/ altı)
  cdp.on("Network.loadingFinished", (e) => { const u = reqUrl.get(e.requestId) || ""; if (tPlay && u.includes("/data/") && !u.endsWith("tileset.json")) { cdpBytes += e.encodedDataLength; cdpTiles++; byteLog.push([(Date.now() - tPlay) / 1000, cdpBytes]); } });

  const k0 = camPath.keyframes[0];
  await page.evaluate((k) => { bench.setPose({ eye: k.eye, target: k.target, fovY: k.fovY }); if (k.gaze) bench.setGaze(k.gaze[0], k.gaze[1]); }, { ...k0, fovY: camPath.fovY });
  await page.waitForTimeout(300);
  await page.evaluate(() => bench.takeFrameLog());
  const t0 = Date.now();
  tPlay = t0;
  await page.evaluate(([p, ci]) => bench.play(p, { captureInterval: ci }), [camPath, CAPTURE_INTERVAL]);
  await page.waitForFunction(() => bench.captureDone(), null, { timeout: (camPath.duration + 60) * 1000, polling: 250 });
  await new Promise((r) => setTimeout(r, 500));
  await Promise.all(pending);
  const res = await page.evaluate(() => ({ stats: bench.stats(), frameLog: bench.takeFrameLog(), loadLog: bench.loadLog(), adapter: bench.adapter, ts: bench.hasTimestamps, cfg: bench.cfg }));
  const version = (await getBrowser()).version();
  await ctx.close();

  fs.writeFileSync(path.join(dir, "frames.jsonl"), metaLines.join("\n"));
  fs.writeFileSync(path.join(dir, "framelog.json"), JSON.stringify(res.frameLog));
  fs.writeFileSync(path.join(dir, "loadlog.json"), JSON.stringify(res.loadLog));
  fs.writeFileSync(path.join(dir, "cdp_bytes.json"), JSON.stringify(byteLog));
  fs.writeFileSync(path.join(dir, "run.json"), JSON.stringify({
    ...run, snapshot: SNAPSHOT, browser: version, adapter: res.adapter, timestamps: res.ts, cfg: res.cfg, stats: res.stats,
    cdpTileBytes: cdpBytes, cdpTileRequests: cdpTiles, frames: metaLines.length, wallSeconds: (Date.now() - t0) / 1000, errors,
    finishedAt: new Date().toISOString(),
  }, null, 1));
  return `ok ${metaLines.length} kare, ${(cdpBytes / 1e6).toFixed(1)} MB, hata ${errors.length}`;
}

async function oracleOne({ dataset, path: pathName, params = {} }) {
  const dir = path.join(ROOT, "results", "raw", "gt", dataset, pathName);
  if (fs.existsSync(path.join(dir, "done.json"))) return "skip";
  fs.mkdirSync(path.join(dir, "color"), { recursive: true });
  fs.mkdirSync(path.join(dir, "class"), { recursive: true });
  const camPath = JSON.parse(fs.readFileSync(path.join(ROOT, "harness", "paths", dataset, `${pathName}.json`), "utf8"));
  const metas = [];
  let target = "color";
  const onFrame = async (k, b64, meta) => {
    await fs.promises.writeFile(path.join(dir, target, `${String(k).padStart(3, "0")}.png`), Buffer.from(b64, "base64"));
    if (target === "color") metas.push(JSON.stringify({ k, ...meta }));
  };
  // Oracle: aynı renderer/point size; bütçe ve eşzamanlılık sınırsız; tüm istenen düğümler yüklenene kadar beklenir
  const { ctx, page, errors } = await openPage(clientUrl(dataset, { policy: "sse", budget: 3200, concurrency: 48, ...params }), onFrame);
  const n = Math.round(camPath.duration / CAPTURE_INTERVAL);
  for (let k = 0; k <= n; k++) {
    const s = await page.evaluate(([p, t]) => bench.samplePath(p, t), [camPath, k * CAPTURE_INTERVAL]);
    await page.evaluate((s) => { bench.setPose({ eye: s.eye, target: s.target, fovY: s.fovY }); if (s.gaze) bench.setGaze(s.gaze[0], s.gaze[1]); }, { ...s, fovY: camPath.fovY });
    let stable = 0;
    for (let i = 0; i < 2400 && stable < 3; i++) { stable = (await page.evaluate(() => bench.idle())) ? stable + 1 : 0; await page.waitForTimeout(50); }
    target = "color"; await page.evaluate((k) => bench.renderOnce(k), k);
    target = "class"; await page.evaluate((k) => bench.renderOnce(k, 1), k);
  }
  const stats = await page.evaluate(() => bench.stats());
  await ctx.close();
  fs.writeFileSync(path.join(dir, "frames.jsonl"), metas.join("\n"));
  fs.writeFileSync(path.join(dir, "done.json"), JSON.stringify({ dataset, path: pathName, frames: metas.length, stats, errors, finishedAt: new Date().toISOString() }, null, 1));
  return `ok ${metas.length} kare`;
}

const log = (s) => { const line = `[${new Date().toISOString()}] ${s}`; console.log(line); fs.appendFileSync(path.join(ROOT, "results", "raw", "runner.log"), line + "\n"); };
fs.mkdirSync(path.join(ROOT, "results", "raw"), { recursive: true });
for (const o of matrix.oracle || []) {
  try { log(`GT ${o.dataset}/${o.path}: ${await oracleOne(o)}`); } catch (e) { log(`GT ${o.dataset}/${o.path} HATA ${e.message}`); try { await browser?.close(); } catch {} browser = null; }
}
for (const r of matrix.runs || []) {
  if (only && !r.id.includes(only)) continue;
  try { log(`${r.id}: ${await runOne(r)}`); } catch (e) { log(`${r.id} HATA ${e.message}`); try { await browser?.close(); } catch {} browser = null; }
}
await browser?.close();
server.close();
