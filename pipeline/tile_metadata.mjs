// Tile metadata: her düğüm için nokta sayısı, bayt, sınıf oranları h_c(n) ve detay skoru D(n).
// D(n) = 0.5 * norm(ortalama PCA surface variation) + 0.5 * norm(ortalama yerel renk varyansı),
// normalize veri seti içinde (p2–p98 aralığı [0,1]'e). Renk sabitse (ör. AHN4) renk terimi 0 kalır.
//
// Kullanım: node pipeline/tile_metadata.mjs <dataset_id> [--samples 2048] [--k 16]
// Girdi:  data/3dtiles/<id>/tileset.json (+ data/*.glb)
// Çıktı:  aynı tileset.json'a 3D Tiles 1.1 tile metadata yazılır; orijinal tileset.orig.json olarak saklanır.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { MeshoptDecoder } from "meshoptimizer";
import { parsePointGlb } from "../shared/pointGlb.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const dsId = args[0];
const opt = (name, def) => { const i = args.indexOf(name); return i >= 0 ? Number(args[i + 1]) : def; };
const SAMPLES = opt("--samples", 2048);
const K = opt("--k", 16);
const SEED = 12345;

const dir = path.join(ROOT, "data", "3dtiles", dsId);
const origPath = path.join(dir, "tileset.orig.json");
const tsPath = path.join(dir, "tileset.json");
if (!fs.existsSync(origPath)) fs.copyFileSync(tsPath, origPath);
const tileset = JSON.parse(fs.readFileSync(origPath, "utf8"));
await MeshoptDecoder.ready;

// Deterministik örnekleme için küçük PRNG (mulberry32)
function rng(seed) { return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

// Simetrik 3x3 matrisin özdeğerleri (analitik, Smith 1961)
function eig3(a00, a01, a02, a11, a12, a22) {
  const p1 = a01 * a01 + a02 * a02 + a12 * a12;
  if (p1 < 1e-30) return [a00, a11, a22].sort((x, y) => x - y);
  const q = (a00 + a11 + a22) / 3;
  const p2 = (a00 - q) ** 2 + (a11 - q) ** 2 + (a22 - q) ** 2 + 2 * p1;
  const p = Math.sqrt(p2 / 6);
  const b00 = (a00 - q) / p, b11 = (a11 - q) / p, b22 = (a22 - q) / p, b01 = a01 / p, b02 = a02 / p, b12 = a12 / p;
  const r = Math.max(-1, Math.min(1, (b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)) / 2));
  const phi = Math.acos(r) / 3;
  const e1 = q + 2 * p * Math.cos(phi), e3 = q + 2 * p * Math.cos(phi + (2 * Math.PI) / 3);
  return [e3, 3 * q - e1 - e3, e1];
}

// Uniform grid ile kNN (yaklaşık: hücre halkası genişletilerek en az K aday toplanır)
function buildGrid(pos, n) {
  let min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) { const v = pos[i * 3 + c]; if (v < min[c]) min[c] = v; if (v > max[c]) max[c] = v; }
  const ext = max.map((v, c) => Math.max(v - min[c], 1e-6));
  // Havadan veride noktalar 2.5B yüzeyde: hücre boyunu XY alanından türet (~K nokta/hücre sütunu)
  const cell = Math.max(Math.sqrt((ext[0] * ext[1]) / n) * Math.sqrt(K), 1e-3);
  const dims = ext.map((e) => Math.max(1, Math.ceil(e / cell)));
  const map = new Map();
  for (let i = 0; i < n; i++) {
    const key = cellKey(pos, i, min, cell, dims);
    let arr = map.get(key); if (!arr) map.set(key, (arr = [])); arr.push(i);
  }
  return { min, cell, dims, map };
}
function cellCoord(v, min, cell, dim) { return Math.min(dim - 1, Math.max(0, Math.floor((v - min) / cell))); }
function cellKey(pos, i, min, cell, dims) {
  const x = cellCoord(pos[i * 3], min[0], cell, dims[0]), y = cellCoord(pos[i * 3 + 1], min[1], cell, dims[1]), z = cellCoord(pos[i * 3 + 2], min[2], cell, dims[2]);
  return (z * dims[1] + y) * dims[0] + x;
}
function knn(grid, pos, qi, k) {
  const { min, cell, dims, map } = grid;
  const cx = cellCoord(pos[qi * 3], min[0], cell, dims[0]), cy = cellCoord(pos[qi * 3 + 1], min[1], cell, dims[1]), cz = cellCoord(pos[qi * 3 + 2], min[2], cell, dims[2]);
  for (let r = 1; r <= 4; r++) {
    const cand = [];
    for (let z = Math.max(0, cz - r); z <= Math.min(dims[2] - 1, cz + r); z++)
      for (let y = Math.max(0, cy - r); y <= Math.min(dims[1] - 1, cy + r); y++)
        for (let x = Math.max(0, cx - r); x <= Math.min(dims[0] - 1, cx + r); x++) {
          const arr = map.get((z * dims[1] + y) * dims[0] + x); if (arr) for (const j of arr) cand.push(j);
        }
    if (cand.length > k || r === 4) {
      const qx = pos[qi * 3], qy = pos[qi * 3 + 1], qz = pos[qi * 3 + 2];
      const d = cand.map((j) => [(pos[j * 3] - qx) ** 2 + (pos[j * 3 + 1] - qy) ** 2 + (pos[j * 3 + 2] - qz) ** 2, j]);
      d.sort((a, b) => a[0] - b[0]);
      return d.slice(0, k + 1).map((e) => e[1]); // kendisi dahil
    }
  }
}

function tileStats(glbPath) {
  const buf = fs.readFileSync(glbPath);
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const p = parsePointGlb(ab, MeshoptDecoder);
  const classHist = {};
  if (p.classification) for (const c of p.classification) classHist[c] = (classHist[c] || 0) + 1;
  let sv = 0, cv = 0, used = 0;
  if (p.count >= K + 1) {
    const grid = buildGrid(p.positions, p.count);
    const rand = rng(SEED ^ p.count);
    const m = Math.min(SAMPLES, p.count);
    for (let s = 0; s < m; s++) {
      const qi = m === p.count ? s : Math.floor(rand() * p.count);
      const nb = knn(grid, p.positions, qi, K);
      if (nb.length < 4) continue;
      let mx = 0, my = 0, mz = 0, ml = 0;
      const lum = [];
      for (const j of nb) {
        mx += p.positions[j * 3]; my += p.positions[j * 3 + 1]; mz += p.positions[j * 3 + 2];
        if (p.colors) { const L = (0.2126 * p.colors[j * 3] + 0.7152 * p.colors[j * 3 + 1] + 0.0722 * p.colors[j * 3 + 2]) / 255; lum.push(L); ml += L; }
      }
      const n = nb.length; mx /= n; my /= n; mz /= n; ml /= n;
      let a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0;
      for (const j of nb) {
        const dx = p.positions[j * 3] - mx, dy = p.positions[j * 3 + 1] - my, dz = p.positions[j * 3 + 2] - mz;
        a00 += dx * dx; a01 += dx * dy; a02 += dx * dz; a11 += dy * dy; a12 += dy * dz; a22 += dz * dz;
      }
      const [l3, l2, l1] = eig3(a00 / n, a01 / n, a02 / n, a11 / n, a12 / n, a22 / n);
      const sum = l1 + l2 + l3;
      sv += sum > 0 ? Math.max(0, l3) / sum : 0;
      if (lum.length) cv += lum.reduce((acc, L) => acc + (L - ml) ** 2, 0) / lum.length;
      used++;
    }
  }
  return { count: p.count, classHist, sv: used ? sv / used : 0, cv: used ? cv / used : 0 };
}

// 1) Tüm tile'ları gez, ham istatistikleri topla
const tiles = [];
(function walk(t) { tiles.push(t); (t.children || []).forEach(walk); })(tileset.root);
const raw = [];
const allClasses = new Set();
let done = 0;
const t0 = Date.now();
for (const t of tiles) {
  if (!t.content?.uri) { raw.push(null); continue; }
  const file = path.join(dir, t.content.uri);
  const st = tileStats(file);
  st.bytes = fs.statSync(file).size;
  Object.keys(st.classHist).forEach((c) => allClasses.add(Number(c)));
  raw.push(st);
  if (++done % 100 === 0) console.log(`${done}/${tiles.length} tile, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}

// 2) Veri seti içi robust normalizasyon (p2–p98)
const pct = (arr, q) => { const s = [...arr].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1)))]; };
const norm = (vals) => {
  const lo = pct(vals, 0.02), hi = pct(vals, 0.98);
  return (v) => (hi - lo > 1e-12 ? Math.min(1, Math.max(0, (v - lo) / (hi - lo))) : 0);
};
const present = raw.filter(Boolean);
const nSv = norm(present.map((r) => r.sv));
const nCv = norm(present.map((r) => r.cv));
const classCodes = [...allClasses].sort((a, b) => a - b);

// 3) 3D Tiles 1.1 metadata olarak yaz
tileset.schema = {
  id: "streaming_bench",
  classes: {
    tileset_info: { properties: { CLASS_CODES: { type: "SCALAR", componentType: "UINT8", array: true } } },
    tile_info: {
      properties: {
        POINT_COUNT: { type: "SCALAR", componentType: "UINT32" },
        CONTENT_BYTES: { type: "SCALAR", componentType: "UINT32" },
        CLASS_RATIOS: { type: "SCALAR", componentType: "FLOAT32", array: true, count: classCodes.length, description: "CLASS_CODES sırasıyla h_c(n)" },
        SURFACE_VARIATION: { type: "SCALAR", componentType: "FLOAT32", description: "kNN PCA λ3/(λ1+λ2+λ3) ortalaması" },
        COLOR_VARIATION: { type: "SCALAR", componentType: "FLOAT32", description: "kNN yerel luminans varyansı ortalaması" },
        DETAIL: { type: "SCALAR", componentType: "FLOAT32", description: "D(n) ∈ [0,1], veri seti içinde normalize" },
      },
    },
  },
};
tileset.metadata = { class: "tileset_info", properties: { CLASS_CODES: classCodes } };
tiles.forEach((t, i) => {
  const r = raw[i];
  if (!r) return;
  const hasColorVar = present.some((x) => x.cv > 0);
  const D = hasColorVar ? 0.5 * nSv(r.sv) + 0.5 * nCv(r.cv) : nSv(r.sv);
  t.metadata = {
    class: "tile_info",
    properties: {
      POINT_COUNT: r.count,
      CONTENT_BYTES: r.bytes,
      CLASS_RATIOS: classCodes.map((c) => +((r.classHist[c] || 0) / r.count).toFixed(5)),
      SURFACE_VARIATION: +r.sv.toFixed(6),
      COLOR_VARIATION: +r.cv.toFixed(6),
      DETAIL: +D.toFixed(5),
    },
  };
});
fs.writeFileSync(tsPath, JSON.stringify(tileset));

const summary = {
  dataset: dsId, tiles: present.length, points: present.reduce((a, r) => a + r.count, 0),
  bytes: present.reduce((a, r) => a + r.bytes, 0), classCodes,
  classTotals: Object.fromEntries(classCodes.map((c) => [c, present.reduce((a, r) => a + (r.classHist[c] || 0), 0)])),
  sv: { p2: pct(present.map((r) => r.sv), 0.02), p50: pct(present.map((r) => r.sv), 0.5), p98: pct(present.map((r) => r.sv), 0.98) },
  colorVariationPresent: present.some((x) => x.cv > 0),
  params: { samples: SAMPLES, k: K, seed: SEED }, seconds: (Date.now() - t0) / 1000,
};
const out = path.join(ROOT, "results", "metadata", `${dsId}.json`);
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, JSON.stringify(summary, null, 2));
console.log(JSON.stringify(summary, null, 2));
