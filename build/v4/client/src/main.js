// İstemci girişi: URL parametrelerinden yapılandırma, render döngüsü, ölçüm API'si (window.bench).
import { loadTileset, applyProfile } from "./tileset.js";
import { Scheduler } from "./scheduler.js";
import { Loader } from "./loader.js";
import { createWebGPURenderer } from "./rendererWebGPU.js";
import { createWebGL2Renderer } from "./rendererWebGL2.js";
import { perspective, lookAt, mul, sub, norm, cross, add, scale, len } from "./math.js";

const q = new URLSearchParams(location.search);
const num = (k, d) => (q.has(k) ? Number(q.get(k)) : d);
const cfg = {
  tileset: q.get("tileset"),
  policy: q.get("policy") || "sse",
  visibility: q.get("visibility") || (q.get("policy") === "proposed" ? "gpu" : "cpu"),
  maxSSE: num("maxSSE", 8), // yayındaki viewer ile aynı (SSE 8)
  memoryBudgetMB: num("budget", 512),
  concurrency: num("concurrency", 16),
  pointSize: num("pointSize", 2),
  ws: num("ws", 1), wd: num("wd", 1), wg: num("wg", 1),
  sigmaDeg: num("sigma", 5),
  bytesNorm: q.get("bytesNorm") !== "0",
  profile: q.get("profile") || "general",
  colorMode: q.has("color") ? Number(q.get("color")) : null,
  seed: num("seed", 1),
  gazeSource: q.get("gaze") || "trace",
  predictMs: num("predict", 0), // ek yenilik 1: gecikme telafili öncelik
  wh: num("wh", 0),            // ek yenilik 2: GPU boşluk geri beslemesi ağırlığı
};

const canvas = document.getElementById("c");
const W = num("width", 1280), H = num("height", 720);
canvas.width = W; canvas.height = H;
canvas.style.width = W + "px"; canvas.style.height = H + "px";

const frameLog = [];
const gpuTimes = new Map();
let scheduler;
const backend = q.get("backend") || "webgpu";
const renderer = await (backend === "webgl2" ? createWebGL2Renderer : createWebGPURenderer)(canvas, {
  raster: backend === "webgpu-compute" ? "compute" : "sprite",
  onVisibility: (frame, counts, holes) => scheduler?.onVisibility(frame, counts, lastCam, holes),
  onTimings: (frame, t) => gpuTimes.set(frame, t),
});
const ts = await loadTileset(cfg.tileset);
const profiles = await (await fetch(new URL("../profiles.json", import.meta.url))).json();
const dsKey = Object.keys(profiles.datasets).find((k) => cfg.tileset.includes(`/${k}/`));
applyProfile(ts, profiles.datasets[dsKey]?.[cfg.profile] ?? { default: 1 });

const loader = new Loader({
  concurrency: cfg.concurrency,
  upload: (n, d) => renderer.upload(n, d),
  release: (n) => renderer.release(n),
  onLoaded: (n, b) => scheduler.onLoaded(n, b),
});
scheduler = new Scheduler(ts, loader, cfg);

const rootBox = ts.nodes[0];
const zRange = [rootBox.center[2] - Math.abs(rootBox.halfAxes[2][2]), rootBox.center[2] + Math.abs(rootBox.halfAxes[2][2])];
const colorMode = cfg.colorMode ?? (profiles.datasets[dsKey]?.color === "rgb" ? 0 : 2);

// Kamera: bench.setPose ile sürülür; yoksa kökün üstünden varsayılan bakış + basit orbit kontrolü
const r = rootBox.radius;
let pose = { eye: add(rootBox.center, [r * 0.6, -r * 0.9, r * 0.7]), target: rootBox.center.slice(), up: [0, 0, 1], fovY: (60 * Math.PI) / 180 };
let gazeNdc = [0, 0];
let path = null, pathStart = 0;
let lastCam = null;

function samplePath(p, tSec) {
  const k = p.keyframes;
  if (tSec <= k[0].t) return k[0];
  for (let i = 0; i < k.length - 1; i++) {
    if (tSec <= k[i + 1].t) {
      const a = k[i], b = k[i + 1], u = (tSec - a.t) / (b.t - a.t);
      const s = u; // anahtar kareler yoğun (≤0.25 s), doğrusal ara değer
      const lerp = (x, y) => x.map((v, j) => v + (y[j] - v) * s);
      return { eye: lerp(a.eye, b.eye), target: lerp(a.target, b.target), gaze: a.gaze && b.gaze ? lerp(a.gaze, b.gaze) : null };
    }
  }
  return k[k.length - 1];
}

// Tahmini kamera: son ~100 ms'deki poz değişiminden doğrusal ekstrapolasyon (predictMs ileri)
const poseHist = [];
function predictedCamera(now) {
  poseHist.push({ t: now, eye: pose.eye.slice(), target: pose.target.slice() });
  while (poseHist.length > 2 && now - poseHist[1].t >= 100) poseHist.shift();
  if (!cfg.predictMs || poseHist.length < 2) return null;
  const a = poseHist[0], dtm = now - a.t;
  if (dtm < 10) return null;
  const k = cfg.predictMs / dtm;
  const saved = pose;
  pose = { ...pose, eye: pose.eye.map((v, i) => v + (v - a.eye[i]) * k), target: pose.target.map((v, i) => v + (v - a.target[i]) * k) };
  const pc = buildCamera();
  pose = saved;
  return pc;
}

function buildCamera() {
  const view = lookAt(pose.eye, pose.target, pose.up);
  const d = len(sub(pose.target, pose.eye));
  const near = Math.max(0.1, d * 0.001), far = Math.max(5000, d * 20 + r * 4);
  const proj = perspective(pose.fovY, W / H, near, far);
  const viewProj = mul(proj, view);
  const forward = norm(sub(pose.target, pose.eye));
  const right = norm(cross(forward, pose.up));
  const up = cross(right, forward);
  const th = Math.tan(pose.fovY / 2);
  const gazeDir = norm(add(forward, add(scale(right, gazeNdc[0] * th * (W / H)), scale(up, gazeNdc[1] * th))));
  return { eye: pose.eye, forward, viewProj, fovY: pose.fovY, width: W, height: H, gazeDir };
}

let frame = 0, lastT = performance.now(), paused = false;
// Ölçüm: streaming yalnızca play() ile başlar (autostart=0). Yakalama, yol zamanı t_k = k·captureInterval
// geçildiğinde, kamera tam olarak planlanan p(t_k) pozuna konup çizilen karede yapılır (GT ile birebir aynı poz).
let started = q.get("autostart") !== "0";
let capture = null; // { interval, next, k, ctx2d }
const capCanvas = document.createElement("canvas");
capCanvas.width = W; capCanvas.height = H;
const cap2d = capCanvas.getContext("2d", { willReadFrequently: false });
let colorOverride = null;

function tick() {
  const now = performance.now();
  let capK = -1;
  if (path) {
    const tSec = (now - pathStart) / 1000;
    let tPose = tSec;
    if (capture && tSec >= capture.next) { capK = capture.k; tPose = capture.next; capture.k++; capture.next = capture.k * capture.interval; }
    const s = samplePath(path, tPose);
    pose = { ...pose, eye: s.eye, target: s.target };
    if (s.gaze && cfg.gazeSource !== "center") gazeNdc = s.gaze;
  }
  const cam = buildCamera();
  lastCam = cam;
  const predCam = predictedCamera(now);
  const render = started ? scheduler.update(cam, predCam) : [];
  const f = scheduler.frame;
  const stats = renderer.draw(render, { viewProj: cam.viewProj, pointSize: cfg.pointSize, colorMode: colorOverride ?? colorMode, zRange, frame: f, measureVisibility: started && (cfg.visibility === "gpu" || cfg.wh > 0 || q.get("measureVis") === "1") });
  frameLog.push({ f, t: now - (pathStart || 0), dt: now - lastT, cpuMs: scheduler.cpuMs, points: stats.points, nodes: stats.nodes, bytes: loader.bytes, inflight: loader.inflight, gpuMB: scheduler.gpuBytes / 1048576 });
  if (capK >= 0) grab(capK, { t: capK * capture.interval, wall: (now - pathStart) / 1000, bytes: loader.bytes, points: stats.points, nodes: stats.nodes, gpuMB: scheduler.gpuBytes / 1048576, gaze: gazeNdc.slice(), pose: { eye: pose.eye, target: pose.target } });
  lastT = now;
  frame++;
  if (path && capture && (now - pathStart) / 1000 > path.duration + capture.interval) { path = null; capture.done = true; }
  if (!paused) requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

// Kanvası (aynı görev içinde, sunumdan önce) 2D'ye kopyala, PNG'yi asenkron kodla ve harness'a gönder
function grab(k, meta) {
  cap2d.drawImage(canvas, 0, 0);
  capCanvas.toBlob(async (blob) => {
    const buf = new Uint8Array(await blob.arrayBuffer());
    let bin = ""; for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
    await window.__benchFrame?.(k, btoa(bin), meta);
  }, "image/png");
}

// Tek kare render + yakalama (oracle/GT için): verilen pozda, isteğe bağlı renk modunda
async function renderOnce(k, colorModeOverride) {
  colorOverride = colorModeOverride ?? null;
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const cam = buildCamera();
  const render = scheduler.update(cam);
  renderer.draw(render, { viewProj: cam.viewProj, pointSize: cfg.pointSize, colorMode: colorOverride ?? colorMode, zRange, frame: scheduler.frame, measureVisibility: false });
  const pts = render.reduce((s, x) => s + x.node.gpu.count, 0);
  await new Promise((res) => {
    cap2d.drawImage(canvas, 0, 0);
    capCanvas.toBlob(async (blob) => {
      const buf = new Uint8Array(await blob.arrayBuffer());
      let bin = ""; for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
      await window.__benchFrame?.(k, btoa(bin), { colorMode: colorOverride ?? colorMode, points: pts, nodes: render.length, gaze: gazeNdc.slice(), pose: { eye: pose.eye, target: pose.target } });
      res();
    }, "image/png");
  });
  colorOverride = null;
}

// Etkileşimli kullanım için minimal orbit (ölçümde kullanılmaz)
let drag = null;
canvas.addEventListener("pointerdown", (e) => (drag = [e.clientX, e.clientY]));
addEventListener("pointerup", () => (drag = null));
addEventListener("pointermove", (e) => {
  if (!drag || path) return;
  const dx = (e.clientX - drag[0]) * 0.005, dy = (e.clientY - drag[1]) * 0.005;
  drag = [e.clientX, e.clientY];
  const off = sub(pose.eye, pose.target);
  const rr = len(off);
  let az = Math.atan2(off[1], off[0]) - dx, el = Math.asin(off[2] / rr) + dy;
  el = Math.max(-1.5, Math.min(1.5, el));
  pose.eye = add(pose.target, [rr * Math.cos(el) * Math.cos(az), rr * Math.cos(el) * Math.sin(az), rr * Math.sin(el)]);
});
canvas.addEventListener("wheel", (e) => { if (path) return; const off = sub(pose.eye, pose.target); pose.eye = add(pose.target, scale(off, e.deltaY > 0 ? 1.1 : 0.9)); e.preventDefault(); });

window.bench = {
  backend, cfg, adapter: { vendor: renderer.adapterInfo?.vendor, architecture: renderer.adapterInfo?.architecture }, hasTimestamps: renderer.hasTimestamps,
  root: { center: rootBox.center, radius: rootBox.radius, halfAxes: rootBox.halfAxes, transform: ts.rootTransform },
  nodes: ts.nodes.length,
  setPose(p) { pose = { ...pose, ...p }; },
  getPose() { return { ...pose, gaze: gazeNdc.slice() }; },
  setGaze(x, y) { gazeNdc = [x, y]; },
  play(p, opts = {}) {
    path = p; pathStart = performance.now(); started = true;
    capture = opts.captureInterval ? { interval: opts.captureInterval, next: 0, k: 0, done: false } : null;
  },
  captureDone() { return !path && (!capture || capture.done); },
  samplePath(p, t) { return samplePath(p, t); },
  start() { started = true; },
  renderOnce,
  stop() { path = null; },
  idle() { return scheduler.idle(); },
  stats() {
    return {
      frame: scheduler.frame, bytes: loader.bytes, requests: loader.requests, completed: loader.completed, failed: loader.failed,
      inflight: loader.inflight, candidates: scheduler.lastCandidates, gpuMB: scheduler.gpuBytes / 1048576, evictions: scheduler.evictions,
      decodeMs: loader.decodeMs, rendered: scheduler.renderList.length,
    };
  },
  takeFrameLog() {
    const out = frameLog.splice(0).map((r) => ({ ...r, ...(gpuTimes.get(r.f) || {}) }));
    gpuTimes.clear();
    return out;
  },
  loadLog() { return loader.log.slice(); },
};
window.__dbg = { scheduler, ts, loader };
window.benchReady = true;
document.getElementById("info").textContent = `${cfg.policy} · ${ts.nodes.length} düğüm · ${renderer.adapterInfo?.vendor ?? ""}`;
