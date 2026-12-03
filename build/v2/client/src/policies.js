// Öncelik politikaları. Hepsi aynı istenen-düğüm kümesini (SSE eşiğiyle) paylaşır; yalnızca indirme sırası değişir.
// e: { node, sse, pixelRadius, dist, offAxis (rad, ekran merkezine göre), gazeAngle (rad), V, frame }
//
// Önerilen: P(n) = SSE · V · (1 + w_s·S + w_d·D + w_g·G) / bytes      (deney-tasarimi.md §2)

const SIGMA_DEG = 5;

export function gazeWeight(angleRad, sigmaDeg = SIGMA_DEG) {
  const s = (sigmaDeg * Math.PI) / 180;
  return Math.exp(-(angleRad * angleRad) / (2 * s * s));
}

function hash01(id, seed) { // deterministik rastgele sıra (B6)
  let h = (id * 2654435761) ^ seed;
  h = Math.imul(h ^ (h >>> 16), 2246822507); h = Math.imul(h ^ (h >>> 13), 3266489909);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

const smoothstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

export function makePolicy(cfg) {
  const ws = cfg.ws ?? 1, wd = cfg.wd ?? 1, wg = cfg.wg ?? 1;
  const seed = cfg.seed ?? 1;
  switch (cfg.policy) {
    case "potree": // B1: Potree 1.8 — ekrandaki piksel yarıçapı; kamera düğüm içindeyse sonsuz
      return (e) => (e.dist <= 0 ? Infinity : e.pixelRadius);
    case "sse": // B2: 3D Tiles varsayılanı
      return (e) => e.sse;
    case "foveated": { // B3: Cesium foveatedScreenSpaceError mantığı: koni dışında öncelik düşer
      const cone = cfg.foveatedCone ?? 0.1, relax = cfg.foveatedRelax ?? 0.5;
      return (e) => e.sse * (1 - relax * smoothstep(cone, 1, e.offAxisNorm));
    }
    case "progs": // B4: katkı (detay) sıralaması, bakışsız
      return (e) => e.sse * (1 + wd * e.node.detail);
    case "gaze": // B5: yalnızca dikkat
      return (e) => e.sse * e.G;
    case "random": // B6
      return (e) => hash01(e.node.id, seed);
    case "proposed": {
      const useBytes = cfg.bytesNorm !== false;
      return (e) => {
        const util = e.sse * e.V * (1 + ws * e.node.semantic + wd * e.node.detail + wg * e.G);
        return useBytes ? util / Math.max(1, e.node.bytes) : util;
      };
    }
    default:
      throw new Error(`Bilinmeyen politika: ${cfg.policy}`);
  }
}
