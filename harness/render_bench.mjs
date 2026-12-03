// RQ4: aynı zamanlayıcı ve aynı düğüm kümesiyle WebGPU vs WebGL2 render maliyeti ve görünürlük geri beslemesinin maliyeti.
// Vsync ve kare hızı sınırı kapalı Chrome; sabit pozda nokta sayısı maxSSE ile artırılır; tüm düğümler yüklenince 4 s ölçülür.
//   node harness/render_bench.mjs <snapshot> -> results/raw/render_bench.json
import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { startServer } from "./server.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
// node harness/render_bench.mjs <snapshot> [backends=webgpu,webgl2] [gpu=dgpu|igpu] [çıktı adı]
const snapshot = process.argv[2];
const BACKENDS = (process.argv[3] || "webgpu,webgl2").split(",");
const GPU = process.argv[4] || "dgpu";
const OUTNAME = process.argv[5] || "render_bench";
const PORT = 8131;
const CASES = [
  { dataset: "ahn4_delft", path: "orbit", t: 0 },
  { dataset: "ahn4_delft", path: "flyover", t: 30 },
  { dataset: "toronto3d", path: "pan", t: 10 },
];
const SSES = [16, 8, 4, 2, 1];
const server = await startServer(PORT);
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: false,
  args: [...(GPU === "igpu" ? [] : ["--force_high_performance_gpu"]), "--disable-gpu-vsync", "--disable-frame-rate-limit", "--disable-background-timer-throttling", "--disable-renderer-backgrounding"],
});
const out = [];
const outFile = path.join(ROOT, "results", "raw", `${OUTNAME}.json`);
const pct = (a, q) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1)))]; };
for (const c of CASES) {
  const camPath = JSON.parse(fs.readFileSync(path.join(ROOT, "harness", "paths", c.dataset, `${c.path}.json`), "utf8"));
  for (const sse of SSES) {
    for (const backend of BACKENDS) {
      for (const vis of [false, true]) {
        let page;
        try {
        page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
        const q = new URLSearchParams({ tileset: `/data/3dtiles/${c.dataset}/tileset.json`, width: 1280, height: 720, policy: "sse", maxSSE: sse, budget: 3000, concurrency: 48, backend, visibility: vis ? "gpu" : "cpu" });
        await page.goto(`http://127.0.0.1:${PORT}/build/${snapshot}/client/index.html?${q}`);
        await page.waitForFunction(() => window.benchReady === true, null, { timeout: 60000 });
        const s = await page.evaluate(([p, t]) => bench.samplePath(p, t), [camPath, c.t]);
        await page.evaluate((s) => bench.setPose({ eye: s.eye, target: s.target }), s);
        let stable = 0, waited = 0;
        while (stable < 5 && waited < 90000) { stable = (await page.evaluate(() => bench.idle())) ? stable + 1 : 0; await page.waitForTimeout(100); waited += 100; }
        await page.waitForTimeout(500);
        await page.evaluate(() => bench.takeFrameLog());
        await page.waitForTimeout(4000);
        const log = await page.evaluate(() => bench.takeFrameLog());
        const st = await page.evaluate(() => bench.stats());
        const shotDir = path.join(ROOT, "results", "raw", "render_shots", OUTNAME);
        fs.mkdirSync(shotDir, { recursive: true });
        if (!vis) await page.screenshot({ path: path.join(shotDir, `${c.dataset}_${c.path}_sse${sse}_${backend}.png`) });
        const dts = log.slice(1).map((f) => f.dt);
        const rms = log.filter((f) => f.renderMs).map((f) => f.renderMs);
        const vms = log.filter((f) => f.visMs).map((f) => f.visMs);
        const vcpu = log.filter((f) => f.visCpuMs).map((f) => f.visCpuMs);
        const rec = {
          ...c, maxSSE: sse, backend, visibility: vis, converged: stable >= 5, points: log.at(-1)?.points, nodes: log.at(-1)?.nodes, gpuMB: st.gpuMB,
          frames: log.length, frame_ms_p50: pct(dts, 0.5), frame_ms_p95: pct(dts, 0.95), fps_p50: 1000 / pct(dts, 0.5),
          render_gpu_ms_p50: rms.length ? pct(rms, 0.5) : null, vis_gpu_ms_p50: vms.length ? pct(vms, 0.5) : null, vis_cpu_count_ms_p50: vcpu.length ? pct(vcpu, 0.5) : null,
          sched_cpu_ms_p50: pct(log.map((f) => f.cpuMs), 0.5), browser: browser.version(), gpu: GPU, adapter: await page.evaluate(() => bench.adapter),
        };
        console.log(JSON.stringify(rec));
        out.push(rec);
        fs.writeFileSync(outFile, JSON.stringify(out, null, 1));
        } catch (e) {
          const rec = { ...c, maxSSE: sse, backend, visibility: vis, error: String(e).slice(0, 300) };
          console.log(JSON.stringify(rec)); out.push(rec); fs.writeFileSync(outFile, JSON.stringify(out, null, 1));
        }
        try { await page?.close(); } catch {}
      }
    }
  }
}
await browser.close();
server.close();
