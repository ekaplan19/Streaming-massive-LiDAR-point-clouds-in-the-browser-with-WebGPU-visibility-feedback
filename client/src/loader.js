// İstek yöneticisi: eşzamanlı istek sınırı, bayt sayımı, işçi havuzunda çözme, GPU'ya yükleme.
export class Loader {
  constructor({ concurrency = 16, workers = 3, onLoaded, upload, release }) {
    this.concurrency = concurrency;
    this.inflight = 0;
    this.inflightBytes = 0;
    this.bytes = 0;          // indirilen toplam bayt (yanıt gövdesi)
    this.requests = 0;
    this.completed = 0;
    this.failed = 0;
    this.decodeMs = 0;
    this.onLoaded = onLoaded;
    this.upload = upload;
    this.releaseFn = release;
    this.pool = Array.from({ length: workers }, () => new Worker(new URL("./decodeWorker.js", import.meta.url), { type: "module" }));
    this.next = 0;
    this.pending = new Map();
    this.seq = 0;
    this.pool.forEach((w) => (w.onmessage = (ev) => { const cb = this.pending.get(ev.data.id); this.pending.delete(ev.data.id); cb(ev.data); }));
    this.log = []; // [{t, nodeId, bytes, ms}] — zaman ekseninde bayt eğrisi için
  }

  decode(buffer) {
    const id = ++this.seq;
    const w = this.pool[this.next++ % this.pool.length];
    return new Promise((res) => { this.pending.set(id, res); w.postMessage({ id, buffer }, [buffer]); });
  }

  async request(node) {
    node.state = "loading";
    this.inflight++;
    const est = node.points * 16;
    this.inflightBytes += est;
    this.requests++;
    const t0 = performance.now();
    try {
      const res = await fetch(node.uri, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const buf = await res.arrayBuffer();
      this.bytes += buf.byteLength;
      const t1 = performance.now();
      const d = await this.decode(buf);
      if (d.error) throw new Error(d.error);
      this.decodeMs += performance.now() - t1;
      if (node.state !== "loading") return; // bu arada iptal edildi
      node.gpu = this.upload(node, d);
      node.state = "loaded";
      node.loadedAt = performance.now();
      this.completed++;
      this.log.push({ t: performance.now(), node: node.id, bytes: buf.byteLength, ms: performance.now() - t0 });
      this.onLoaded(node, d.count * 16);
    } catch (e) {
      console.warn("yükleme hatası", node.uri, e);
      node.state = "none";
      this.failed++;
    } finally {
      this.inflight--;
      this.inflightBytes -= est;
    }
  }

  release(node) {
    if (node.gpu) this.releaseFn(node);
    node.gpu = null;
  }
}
