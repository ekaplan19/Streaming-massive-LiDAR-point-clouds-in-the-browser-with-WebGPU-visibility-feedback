// GLB çözme işçisi: meshopt + quantization çözülür, GPU'ya hazır dizilere paketlenir.
import { MeshoptDecoder } from "../vendor/meshopt_decoder.module.js";
import { parsePointGlb } from "../../shared/pointGlb.js";

const ready = MeshoptDecoder.ready;

self.onmessage = async (ev) => {
  const { id, buffer } = ev.data;
  try {
    await ready;
    const p = parsePointGlb(buffer, MeshoptDecoder);
    // attr: RGBA8 renk (A = sınıf kodu) tek u32 içinde
    const attr = new Uint32Array(p.count);
    for (let i = 0; i < p.count; i++) {
      const r = p.colors ? p.colors[i * 3] : 255, g = p.colors ? p.colors[i * 3 + 1] : 255, b = p.colors ? p.colors[i * 3 + 2] : 255;
      const c = p.classification ? p.classification[i] : 0;
      attr[i] = r | (g << 8) | (b << 16) | (c << 24);
    }
    self.postMessage({ id, count: p.count, positions: p.positions, attr }, [p.positions.buffer, attr.buffer]);
  } catch (e) {
    self.postMessage({ id, error: String(e) });
  }
};
