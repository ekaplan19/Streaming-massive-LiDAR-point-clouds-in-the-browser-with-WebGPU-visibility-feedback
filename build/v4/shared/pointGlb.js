// gotiler 3D Tiles 1.1 nokta GLB'lerini çözer (EXT_meshopt_compression + KHR_mesh_quantization).
// Hem Node (pipeline) hem tarayıcı (WebGPU istemci) tarafından kullanılır; decoder dışarıdan verilir.

const COMPONENT = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const NORM_DIV = { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535 };

function mat4Mul(a, b) { // column-major
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}
const I4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
// 3D Tiles, glTF içeriğini y-up'tan z-up'a çevirir: (x, y, z) -> (x, -z, y)
const Y_UP_TO_Z_UP = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1];

function nodeMatrix(n) {
  if (n.matrix) return n.matrix;
  const [tx, ty, tz] = n.translation || [0, 0, 0];
  const [sx, sy, sz] = n.scale || [1, 1, 1];
  if (n.rotation && (n.rotation[0] || n.rotation[1] || n.rotation[2])) throw new Error("rotation desteklenmiyor");
  return [sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, sz, 0, tx, ty, tz, 1];
}

function findMeshTransform(json) {
  const scene = json.scenes[json.scene ?? 0];
  let found = null;
  const visit = (idx, parent) => {
    const n = json.nodes[idx];
    const m = mat4Mul(parent, nodeMatrix(n));
    if (n.mesh !== undefined && !found) found = { mesh: n.mesh, matrix: m };
    (n.children || []).forEach((c) => visit(c, m));
  };
  scene.nodes.forEach((n) => visit(n, Y_UP_TO_Z_UP));
  return found;
}

/**
 * @param {ArrayBuffer} buf GLB içeriği
 * @param {object} decoder meshoptimizer MeshoptDecoder (ready beklenmiş olmalı)
 * @returns {{count:number, positions:Float32Array, colors:Uint8Array|null, classification:Uint8Array|null, intensity:Uint16Array|null}}
 *   positions: tile koordinat sisteminde (tileset transform'u uygulanmadan önce), z-up, metre.
 */
export function parsePointGlb(buf, decoder) {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error("GLB değil");
  const jsonLen = dv.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)));
  const binOff = 20 + jsonLen + 8;
  const binLen = dv.getUint32(20 + jsonLen, true);
  const bin = new Uint8Array(buf, binOff, binLen);

  const views = json.bufferViews.map((bv) => {
    const ext = bv.extensions?.EXT_meshopt_compression;
    if (ext) {
      const out = new Uint8Array(ext.count * ext.byteStride);
      const src = bin.subarray(ext.byteOffset || 0, (ext.byteOffset || 0) + ext.byteLength);
      decoder.decodeGltfBuffer(out, ext.count, ext.byteStride, src, ext.mode, ext.filter || "NONE");
      return { data: out, stride: ext.byteStride };
    }
    return { data: bin.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength), stride: bv.byteStride };
  });

  const read = (accIdx, comps) => {
    if (accIdx === undefined) return null;
    const acc = json.accessors[accIdx];
    const v = views[acc.bufferView];
    const T = COMPONENT[acc.componentType];
    const size = T.BYTES_PER_ELEMENT;
    const stride = v.stride || size * comps;
    const out = new T(acc.count * comps);
    const off = acc.byteOffset || 0;
    // Hızlı yol: hizalı veride typed array görünümü ile eleman adımlı kopya
    if ((v.data.byteOffset + off) % size === 0 && stride % size === 0) {
      const view = new T(v.data.buffer, v.data.byteOffset + off, (v.data.byteLength - off) / size | 0);
      const st = stride / size;
      for (let i = 0, j = 0; i < acc.count; i++, j += st) for (let c = 0; c < comps; c++) out[i * comps + c] = view[j + c];
      return { acc, data: out };
    }
    const src = new DataView(v.data.buffer, v.data.byteOffset, v.data.byteLength);
    const getter = { 1: "getUint8", 2: T === Int16Array ? "getInt16" : "getUint16", 4: T === Float32Array ? "getFloat32" : "getUint32" }[size];
    const signed8 = T === Int8Array;
    for (let i = 0; i < acc.count; i++) {
      const base = (acc.byteOffset || 0) + i * stride;
      for (let c = 0; c < comps; c++) out[i * comps + c] = signed8 ? src.getInt8(base + c) : src[getter](base + c * size, true);
    }
    return { acc, data: out };
  };

  const { mesh, matrix } = findMeshTransform(json);
  const prim = json.meshes[mesh].primitives[0];
  const pos = read(prim.attributes.POSITION, 3);
  const count = pos.acc.count;
  const div = pos.acc.normalized ? NORM_DIV[pos.acc.componentType] : 1;
  const m = matrix;
  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const x = pos.data[i * 3] / div, y = pos.data[i * 3 + 1] / div, z = pos.data[i * 3 + 2] / div;
    positions[i * 3] = m[0] * x + m[4] * y + m[8] * z + m[12];
    positions[i * 3 + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
    positions[i * 3 + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
  }
  let colors = null;
  const col = read(prim.attributes.COLOR_0, json.accessors[prim.attributes.COLOR_0]?.type === "VEC4" ? 4 : 3);
  if (col) {
    const comps = col.data.length / count;
    colors = new Uint8Array(count * 3);
    const cdiv = col.acc.componentType === 5121 ? 1 : 257;
    for (let i = 0; i < count; i++) for (let c = 0; c < 3; c++) colors[i * 3 + c] = col.data[i * comps + c] / cdiv;
  }
  const cls = read(prim.attributes._CLASSIFICATION, 1);
  const inten = read(prim.attributes._INTENSITY, 1);
  return { count, positions, colors, classification: cls ? Uint8Array.from(cls.data) : null, intensity: inten ? Uint16Array.from(inten.data) : null };
}
