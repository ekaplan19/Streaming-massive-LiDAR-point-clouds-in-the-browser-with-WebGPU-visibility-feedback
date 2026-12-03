// Renderer'dan bağımsız zamanlayıcı: traversal, öncelik kuyruğu, istek yöneticisine iş verme, bellek bütçesi ve eviction.
import { sub, len, dot, scale, frustumPlanes, sphereInFrustum } from "./math.js";
import { makePolicy, gazeWeight } from "./policies.js";

export class Scheduler {
  /**
   * @param {object} tileset loadTileset() çıktısı
   * @param {object} loader  request(node), inflight, concurrency
   * @param {object} cfg     { policy, maxSSE, visibility: 'gpu'|'cpu', memoryBudgetMB, pointSize, ws, wd, wg, ... }
   */
  constructor(tileset, loader, cfg) {
    this.ts = tileset;
    this.loader = loader;
    this.cfg = cfg;
    this.priority = makePolicy(cfg);
    this.frame = 0;
    this.gpuBytes = 0;
    this.renderList = [];
    this.lastCandidates = 0;
    this.evictions = 0;
    this.cpuMs = 0;
    this.renderInfo = new Map(); // frame -> [{node, pixelRadius}] (görünürlük ölçümünü eşlemek için)
  }

  /**
   * cam: { eye, forward, viewProj, fovY, width, height, gazeDir }
   * predCam: (isteğe bağlı) predictMs sonrası tahmini kamera — gecikme telafili öncelik (ek yenilik 1)
   */
  update(cam, predCam = null) {
    const t0 = performance.now();
    const f = ++this.frame;
    const render = [];
    const candidates = [];
    const wantedLoaded = [];
    this.traverse(cam, f, render, candidates, wantedLoaded);
    if (predCam) {
      // Tahmini pozda da gez: istenen küme birleşimi, öncelik iki pozdaki değerin büyüğü
      const pc = [];
      this.traverse(predCam, f, null, pc, null, true);
      const seen = new Set(candidates);
      for (const n of pc) if (!seen.has(n)) candidates.push(n);
    }
    this.finish(f, render, candidates, wantedLoaded, t0);
    return render;
  }

  traverse(cam, f, render, candidates, wantedLoaded, isPred = false) {
    const cfg = this.cfg;
    const planes = frustumPlanes(cam.viewProj);
    const tanHalf = Math.tan(cam.fovY / 2);
    const halfDiag = Math.atan(tanHalf * Math.hypot(1, cam.width / cam.height));
    const maxSSE = cfg.maxSSE ?? 16;
    const useGpuV = cfg.visibility === "gpu";
    const wh = cfg.wh ?? 0;
    const holes = wh > 0 ? this.holes : null;

    const stack = [[this.ts.root, 1]];
    while (stack.length) {
      const [n, parentV] = stack.pop();
      if (!sphereInFrustum(planes, n.center, n.radius)) continue;
      const toC = sub(n.center, cam.eye);
      const centerDist = len(toC);
      const dist = Math.max(centerDist - n.radius, 0);
      const sse = (n.geometricError * cam.height) / (2 * Math.max(dist, 1e-3) * tanHalf);
      const pixelRadius = (n.radius / (Math.max(centerDist, 1e-3) * tanHalf)) * (cam.height / 2);
      const dir = centerDist > 1e-6 ? scale(toC, 1 / centerDist) : cam.forward;
      const offAxis = Math.acos(Math.min(1, Math.max(-1, dot(dir, cam.forward))));
      const gazeAngle = Math.acos(Math.min(1, Math.max(-1, dot(dir, cam.gazeDir))));
      // V(n): yüklü ve son karelerde ölçülmüşse kendi değeri, değilse ebeveyninki (deney-tasarimi §2)
      let V = 1;
      if (useGpuV) V = n.state === "loaded" && n.visibility !== null && f - n.visibilityFrame <= 4 ? n.visibility : parentV;
      const e = { node: n, sse, pixelRadius, dist: centerDist <= n.radius ? 0 : dist, offAxisNorm: offAxis / halfDiag, G: gazeWeight(gazeAngle, cfg.sigmaDeg), V, frame: f };
      let P = this.priority(e);
      // Ek yenilik 2: GPU'da ölçülen boşluklar — düğümün izdüşüm diskinin kapsadığı hücrelerdeki boş piksel oranı
      if (holes && n.state !== "loaded" && n.uri) P *= 1 + wh * this.holeFraction(n, cam, pixelRadius);
      if (isPred) { if (n.lastWanted === f) n._P = Math.max(n._P, P); else { n._P = P; n.lastWanted = f; } }
      else { n.lastWanted = f; n._P = P; }
      if (n.uri) {
        if (n.state === "loaded") { if (render) { render.push({ node: n, pixelRadius }); wantedLoaded.push(n); } }
        else if (n.state === "none") candidates.push(n);
      }
      if (sse > maxSSE) for (const c of n.children) stack.push([c, V]);
    }
  }

  holeFraction(n, cam, pixelRadius) {
    const h = this.holes;
    const m = cam.viewProj, c = n.center;
    const w = m[3] * c[0] + m[7] * c[1] + m[11] * c[2] + m[15];
    if (w <= 1e-6) return 0;
    const sx = ((m[0] * c[0] + m[4] * c[1] + m[8] * c[2] + m[12]) / w * 0.5 + 0.5) * cam.width;
    const sy = (0.5 - (m[1] * c[0] + m[5] * c[1] + m[9] * c[2] + m[13]) / w * 0.5) * cam.height;
    const r = Math.min(pixelRadius, Math.max(cam.width, cam.height));
    const x0 = Math.max(0, Math.floor((sx - r) / h.cell)), x1 = Math.min(h.gw - 1, Math.floor((sx + r) / h.cell));
    const y0 = Math.max(0, Math.floor((sy - r) / h.cell)), y1 = Math.min(h.gh - 1, Math.floor((sy + r) / h.cell));
    if (x1 < x0 || y1 < y0) return 0;
    let sum = 0, cnt = 0;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) { sum += h.frac[y * h.gw + x]; cnt++; }
    return cnt ? sum / cnt : 0;
  }

  finish(f, render, candidates, wantedLoaded, t0) {
    const cfg = this.cfg;

    // Bellek bütçesi: önce istenmeyenleri at (en eski önce)
    const budget = (cfg.memoryBudgetMB ?? 512) * 1024 * 1024;
    if (this.gpuBytes > budget) {
      const unwanted = this.ts.nodes.filter((n) => n.state === "loaded" && n.lastWanted !== f).sort((a, b) => a.lastWanted - b.lastWanted);
      for (const n of unwanted) { if (this.gpuBytes <= budget) break; this.evict(n); }
    }

    // İstek kuyruğu: en yüksek P'li indirilmemiş düğümler, eşzamanlı istek sınırına kadar
    candidates.sort((a, b) => b._P - a._P);
    this.lastCandidates = candidates.length;
    let leaves = null;
    for (const n of candidates) {
      if (this.loader.inflight >= this.loader.concurrency) break;
      const est = this.estimateGpuBytes(n);
      if (this.gpuBytes + this.loader.inflightBytes + est > budget) {
        // Bütçe dolu: daha düşük P'li yüklü bir yaprak varsa onu at, yoksa dur
        leaves ??= wantedLoaded.filter((m) => !m.children.some((c) => c.state === "loaded")).sort((a, b) => a._P - b._P);
        const victim = leaves[0];
        if (!victim || victim._P >= n._P) break;
        leaves.shift();
        this.evict(victim);
        const i = render.findIndex((r) => r.node === victim); if (i >= 0) render.splice(i, 1);
      }
      this.loader.request(n);
    }

    for (const r of render) r.node.lastRendered = f;
    this.renderList = render;
    this.renderInfo.set(f, render);
    this.renderInfo.delete(f - 8);
    this.cpuMs = performance.now() - t0;
  }

  estimateGpuBytes(n) { return n.points * 16; } // xyz f32 + paketlenmiş renk/sınıf u32

  onLoaded(n, gpuBytes) { this.gpuBytes += gpuBytes; n.gpuBytes = gpuBytes; }

  evict(n) {
    this.loader.release(n);
    this.gpuBytes -= n.gpuBytes || 0;
    n.gpuBytes = 0;
    n.state = "none";
    n.visibility = null;
    this.evictions++;
  }

  /** GPU görünürlük sayaçları geldiğinde (1–2 kare gecikmeli). counts[slot] = görünür piksel. */
  onVisibility(frame, counts, cam, holeInfo) {
    if (holeInfo) {
      const cellPx = holeInfo.cell * holeInfo.cell;
      const frac = new Float32Array(holeInfo.holes.length);
      for (let i = 0; i < frac.length; i++) frac[i] = holeInfo.holes[i] / cellPx;
      this.holes = { frac, gw: holeInfo.gw, gh: holeInfo.gh, cell: holeInfo.cell, frame };
    }
    const info = this.renderInfo.get(frame);
    if (!info) return;
    const ps = this.cfg.pointSize ?? 2;
    const screen = cam.width * cam.height;
    info.forEach((r, slot) => {
      const n = r.node;
      if (n.state !== "loaded") return;
      // Beklenen piksel: noktaların kapsayabileceği alan ile izdüşüm alanının küçüğü (öz-örtüşmeyi sınırlar)
      const footprint = Math.min(Math.PI * r.pixelRadius * r.pixelRadius, screen);
      const expected = Math.max(1, Math.min(n.points * ps * ps, footprint));
      n.visibility = Math.min(1, counts[slot] / expected);
      n.visibilityFrame = frame;
    });
  }

  idle() { return this.loader.inflight === 0 && this.lastCandidates === 0; }
}
