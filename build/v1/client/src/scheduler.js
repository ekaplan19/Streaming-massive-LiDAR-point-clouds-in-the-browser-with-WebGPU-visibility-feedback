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

  /** cam: { eye, forward, viewProj, fovY, width, height, gazeDir } */
  update(cam) {
    const t0 = performance.now();
    const f = ++this.frame;
    const cfg = this.cfg;
    const planes = frustumPlanes(cam.viewProj);
    const tanHalf = Math.tan(cam.fovY / 2);
    const halfDiag = Math.atan(tanHalf * Math.hypot(1, cam.width / cam.height));
    const maxSSE = cfg.maxSSE ?? 16;
    const render = [];
    const candidates = [];
    const wantedLoaded = [];
    const useGpuV = cfg.visibility === "gpu";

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
      n.lastWanted = f;
      n._P = this.priority(e);
      if (n.uri) {
        if (n.state === "loaded") { render.push({ node: n, pixelRadius }); wantedLoaded.push(n); }
        else if (n.state === "none") candidates.push(n);
      }
      if (sse > maxSSE) for (const c of n.children) stack.push([c, V]);
    }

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
    return render;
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
  onVisibility(frame, counts, cam) {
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
