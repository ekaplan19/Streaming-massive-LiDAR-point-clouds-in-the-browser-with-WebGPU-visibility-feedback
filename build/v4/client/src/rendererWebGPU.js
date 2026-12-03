// WebGPU nokta renderer'ı + düğüm başına görünür piksel sayan compute pass (V(n) geri beslemesi).
// Her nokta ekran uzayında sabit boyutlu yuvarlak bir sprite (6 köşe, vertex_index'ten). Düğüm kimliği
// firstInstance ile gelir ve r32uint "id" hedefine yazılır; compute pass bu dokuda atomik sayım yapar.

const SHADER = /* wgsl */ `
struct U { viewProj: mat4x4f, viewport: vec2f, pointSize: f32, colorMode: u32, zRange: vec2f, _pad: vec2f };
@group(0) @binding(0) var<uniform> u: U;
@group(1) @binding(0) var<storage, read> pos: array<f32>;
@group(1) @binding(1) var<storage, read> attr: array<u32>;

struct VO { @builtin(position) p: vec4f, @location(0) color: vec3f, @location(1) uv: vec2f, @location(2) @interpolate(flat) slot: u32 };

fn classColor(c: u32) -> vec3f {
  switch c {
    case 0u: { return vec3f(0.55, 0.55, 0.55); }
    case 1u: { return vec3f(0.45, 0.65, 0.35); }
    case 2u: { return vec3f(0.65, 0.5, 0.35); }
    case 3u: { return vec3f(0.3, 0.75, 0.3); }
    case 4u: { return vec3f(0.85, 0.3, 0.3); }
    case 5u: { return vec3f(0.95, 0.85, 0.2); }
    case 6u: { return vec3f(0.85, 0.35, 0.25); }
    case 7u: { return vec3f(0.3, 0.45, 0.95); }
    case 8u: { return vec3f(0.85, 0.5, 0.95); }
    case 9u: { return vec3f(0.2, 0.5, 0.9); }
    case 26u: { return vec3f(0.95, 0.6, 0.15); }
    default: { return vec3f(0.7, 0.7, 0.7); }
  }
}

const CORNERS = array<vec2f, 6>(vec2f(-1,-1), vec2f(1,-1), vec2f(1,1), vec2f(-1,-1), vec2f(1,1), vec2f(-1,1));

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> VO {
  let i = vi / 6u;
  let corner = CORNERS[vi % 6u];
  let p = vec3f(pos[i * 3u], pos[i * 3u + 1u], pos[i * 3u + 2u]);
  var clip = u.viewProj * vec4f(p, 1.0);
  clip = vec4f(clip.xy + corner * u.pointSize / u.viewport * clip.w, clip.zw);
  let a = attr[i];
  let rgb = vec3f(f32(a & 255u), f32((a >> 8u) & 255u), f32((a >> 16u) & 255u)) / 255.0;
  let cls = a >> 24u;
  let h = clamp((p.z - u.zRange.x) / max(u.zRange.y - u.zRange.x, 1e-3), 0.0, 1.0);
  var col = rgb;
  if (u.colorMode == 1u) { col = classColor(cls); }
  if (u.colorMode == 2u) { col = classColor(cls) * (0.45 + 0.75 * h); }
  var o: VO; o.p = clip; o.color = col; o.uv = corner; o.slot = slot; return o;
}

struct FO { @location(0) color: vec4f, @location(1) id: u32 };
@fragment fn fs(v: VO) -> FO {
  if (dot(v.uv, v.uv) > 1.0) { discard; }
  var o: FO; o.color = vec4f(v.color, 1.0); o.id = v.slot + 1u; return o;
}
`;


// Compute tabanlı nokta rasterizasyonu (Schütz vd. 2021 yaklaşımının WebGPU uyarlaması; 64-bit atomik olmadığı için iki geçiş):
//  1) her nokta, pointSize×pointSize piksel karesine atomicMax(anahtar = ~derinlik) yazar
//  2) anahtarı kazanan nokta rengini ve düğüm kimliğini yazar
//  3) tam ekran üçgenle kanvasa ve kimlik dokusuna aktarılır (görünürlük pass'ı değişmeden çalışır)
const RASTER_SHADER = /* wgsl */ `
struct U { viewProj: mat4x4f, viewport: vec2f, pointSize: f32, colorMode: u32, zRange: vec2f, _pad: vec2f };
@group(0) @binding(0) var<uniform> u: U;
@group(1) @binding(0) var<storage, read> pos: array<f32>;
@group(1) @binding(1) var<storage, read> attr: array<u32>;
@group(2) @binding(0) var<storage, read_write> fbKey: array<atomic<u32>>;
@group(2) @binding(1) var<storage, read_write> fbColor: array<u32>;
@group(2) @binding(2) var<storage, read_write> fbId: array<u32>;
@group(3) @binding(0) var<uniform> slot: vec4u;

fn classColor(c: u32) -> vec3f {
  switch c {
    case 0u: { return vec3f(0.55, 0.55, 0.55); } case 1u: { return vec3f(0.45, 0.65, 0.35); }
    case 2u: { return vec3f(0.65, 0.5, 0.35); } case 3u: { return vec3f(0.3, 0.75, 0.3); }
    case 4u: { return vec3f(0.85, 0.3, 0.3); } case 5u: { return vec3f(0.95, 0.85, 0.2); }
    case 6u: { return vec3f(0.85, 0.35, 0.25); } case 7u: { return vec3f(0.3, 0.45, 0.95); }
    case 8u: { return vec3f(0.85, 0.5, 0.95); } case 9u: { return vec3f(0.2, 0.5, 0.9); }
    case 26u: { return vec3f(0.95, 0.6, 0.15); } default: { return vec3f(0.7, 0.7, 0.7); }
  }
}

struct Pr { ok: bool, px: vec2i, key: u32 };
fn project(i: u32) -> Pr {
  var r: Pr; r.ok = false;
  let c = u.viewProj * vec4f(pos[i * 3u], pos[i * 3u + 1u], pos[i * 3u + 2u], 1.0);
  if (c.w <= 0.0) { return r; }
  let ndc = c.xyz / c.w;
  if (ndc.z < 0.0 || ndc.z > 1.0) { return r; }
  let sx = (ndc.x * 0.5 + 0.5) * u.viewport.x;
  let sy = (0.5 - ndc.y * 0.5) * u.viewport.y;
  r.px = vec2i(i32(floor(sx - u.pointSize * 0.5 + 0.5)), i32(floor(sy - u.pointSize * 0.5 + 0.5)));
  r.key = 0xFFFFFFFFu - bitcast<u32>(ndc.z);
  r.ok = true;
  return r;
}

@compute @workgroup_size(256) fn depth(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= arrayLength(&attr)) { return; }
  let r = project(i);
  if (!r.ok) { return; }
  let ps = i32(max(1.0, round(u.pointSize)));
  let W = i32(u.viewport.x); let H = i32(u.viewport.y);
  for (var dy = 0; dy < ps; dy++) { for (var dx = 0; dx < ps; dx++) {
    let x = r.px.x + dx; let y = r.px.y + dy;
    if (x >= 0 && y >= 0 && x < W && y < H) { atomicMax(&fbKey[u32(y * W + x)], r.key); }
  } }
}

@compute @workgroup_size(256) fn color(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= arrayLength(&attr)) { return; }
  let r = project(i);
  if (!r.ok) { return; }
  let a = attr[i];
  let cls = a >> 24u;
  var col = vec3f(f32(a & 255u), f32((a >> 8u) & 255u), f32((a >> 16u) & 255u)) / 255.0;
  let h = clamp((pos[i * 3u + 2u] - u.zRange.x) / max(u.zRange.y - u.zRange.x, 1e-3), 0.0, 1.0);
  if (u.colorMode == 1u) { col = classColor(cls); }
  if (u.colorMode == 2u) { col = classColor(cls) * (0.45 + 0.75 * h); }
  let packed = pack4x8unorm(vec4f(clamp(col, vec3f(0.0), vec3f(1.0)), 1.0));
  let ps = i32(max(1.0, round(u.pointSize)));
  let W = i32(u.viewport.x); let H = i32(u.viewport.y);
  for (var dy = 0; dy < ps; dy++) { for (var dx = 0; dx < ps; dx++) {
    let x = r.px.x + dx; let y = r.px.y + dy;
    if (x >= 0 && y >= 0 && x < W && y < H) {
      let idx = u32(y * W + x);
      if (atomicLoad(&fbKey[idx]) == r.key) { fbColor[idx] = packed; fbId[idx] = slot.x + 1u; }
    }
  } }
}
`;

const RESOLVE_SHADER = /* wgsl */ `
struct U { viewProj: mat4x4f, viewport: vec2f, pointSize: f32, colorMode: u32, zRange: vec2f, _pad: vec2f };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> fbColor: array<u32>;
@group(0) @binding(2) var<storage, read> fbId: array<u32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return vec4f(p[i], 0, 1);
}
struct FO { @location(0) color: vec4f, @location(1) id: u32 };
@fragment fn fs(@builtin(position) p: vec4f) -> FO {
  let idx = u32(p.y) * u32(u.viewport.x) + u32(p.x);
  var o: FO; o.color = unpack4x8unorm(fbColor[idx]); o.color.a = 1.0; o.id = fbId[idx]; return o;
}
`;

const MAX_SLOTS = 16384;
const GRID_MAX = 4096;
const VIS_SHADER = /* wgsl */ `
@group(0) @binding(0) var ids: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> counts: array<atomic<u32>>;
// counts[0..MAX_SLOTS) düğüm başına görünür piksel; counts[MAX_SLOTS + hücre] 32x32 ekran hücresi başına boş piksel
const MAX_SLOTS: u32 = ${MAX_SLOTS}u;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let dim = textureDimensions(ids);
  if (g.x >= dim.x || g.y >= dim.y) { return; }
  let id = textureLoad(ids, vec2i(g.xy), 0).r;
  if (id > 0u && id - 1u < MAX_SLOTS) { atomicAdd(&counts[id - 1u], 1u); }
  if (id == 0u) {
    let gw = (dim.x + 31u) / 32u;
    atomicAdd(&counts[MAX_SLOTS + (g.y / 32u) * gw + g.x / 32u], 1u);
  }
}
`;


export async function createWebGPURenderer(canvas, { onVisibility, onTimings, raster = "sprite" } = {}) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU adapter yok");
  const hasTs = adapter.features.has("timestamp-query");
  const device = await adapter.requestDevice({ requiredFeatures: hasTs ? ["timestamp-query"] : [] });
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: "opaque" });

  const module = device.createShaderModule({ code: SHADER });
  const VC = GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE;
  const bgl0 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: VC, buffer: { type: "uniform" } }] });
  const bgl1 = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VC, buffer: { type: "read-only-storage" } },
    { binding: 1, visibility: VC, buffer: { type: "read-only-storage" } },
  ] });
  const pipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1] }),
    vertex: { module, entryPoint: "vs" },
    fragment: { module, entryPoint: "fs", targets: [{ format }, { format: "r32uint" }] },
    primitive: { topology: "triangle-list" },
    depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
  });
  const ubuf = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bg0 = device.createBindGroup({ layout: bgl0, entries: [{ binding: 0, resource: { buffer: ubuf } }] });

  // Compute rasterizasyon boru hatları
  let rasterPipes = null;
  if (raster === "compute") {
    const C = GPUShaderStage.COMPUTE;
    const bgl2 = device.createBindGroupLayout({ entries: [0, 1, 2].map((b) => ({ binding: b, visibility: C, buffer: { type: "storage" } })) });
    const bgl3 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: "uniform", hasDynamicOffset: true } }] });
    const rm = device.createShaderModule({ code: RASTER_SHADER });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1, bgl2, bgl3] });
    const slotBuf = device.createBuffer({ size: MAX_SLOTS * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const sl = new Uint32Array(MAX_SLOTS * 64);
    for (let i = 0; i < MAX_SLOTS; i++) sl[i * 64] = i;
    device.queue.writeBuffer(slotBuf, 0, sl);
    const F = GPUShaderStage.FRAGMENT;
    const bglR = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: F, buffer: { type: "uniform" } },
      { binding: 1, visibility: F, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: F, buffer: { type: "read-only-storage" } },
    ] });
    const resm = device.createShaderModule({ code: RESOLVE_SHADER });
    rasterPipes = {
      bgl2, bglR,
      depth: device.createComputePipeline({ layout, compute: { module: rm, entryPoint: "depth" } }),
      color: device.createComputePipeline({ layout, compute: { module: rm, entryPoint: "color" } }),
      slotBG: device.createBindGroup({ layout: bgl3, entries: [{ binding: 0, resource: { buffer: slotBuf, size: 16 } }] }),
      resolve: device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bglR] }),
        vertex: { module: resm, entryPoint: "vs" },
        fragment: { module: resm, entryPoint: "fs", targets: [{ format }, { format: "r32uint" }] },
        primitive: { topology: "triangle-list" },
      }),
    };
  }

  const visModule = device.createShaderModule({ code: VIS_SHADER });
  const visPipeline = device.createComputePipeline({ layout: "auto", compute: { module: visModule, entryPoint: "main" } });
  const counts = device.createBuffer({ size: (MAX_SLOTS + GRID_MAX) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const readRing = Array.from({ length: 3 }, () => ({ buf: device.createBuffer({ size: (MAX_SLOTS + GRID_MAX) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false }));

  let querySet = null, tsResolve = null, tsRing = null;
  if (hasTs) {
    querySet = device.createQuerySet({ type: "timestamp", count: 4 });
    tsResolve = device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    tsRing = Array.from({ length: 3 }, () => ({ buf: device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false }));
  }

  let w = 0, h = 0, depthTex, idTex, visBindGroup, fb = null;
  function resize() {
    const W = canvas.width, H = canvas.height;
    if (W === w && H === h) return;
    w = W; h = H;
    depthTex?.destroy(); idTex?.destroy();
    depthTex = device.createTexture({ size: [w, h], format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    idTex = device.createTexture({ size: [w, h], format: "r32uint", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    if (rasterPipes) {
      fb?.bufs.forEach((b) => b.destroy());
      const bufs = [0, 1, 2].map(() => device.createBuffer({ size: w * h * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
      fb = {
        bufs,
        bg: device.createBindGroup({ layout: rasterPipes.bgl2, entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) }),
        resolveBG: device.createBindGroup({ layout: rasterPipes.bglR, entries: [
          { binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: { buffer: bufs[1] } }, { binding: 2, resource: { buffer: bufs[2] } },
        ] }),
      };
    }
    visBindGroup = device.createBindGroup({ layout: visPipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: idTex.createView() }, { binding: 1, resource: { buffer: counts } },
    ] });
  }

  let gpuBytes = 0;
  const api = {
    device, adapterInfo: adapter.info, hasTimestamps: hasTs, raster,
    get gpuBytes() { return gpuBytes; },
    upload(node, d) {
      const pb = device.createBuffer({ size: Math.max(16, d.positions.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const ab = device.createBuffer({ size: Math.max(16, d.attr.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(pb, 0, d.positions);
      device.queue.writeBuffer(ab, 0, d.attr);
      gpuBytes += pb.size + ab.size;
      return { pb, ab, count: d.count, bytes: pb.size + ab.size, bg: device.createBindGroup({ layout: bgl1, entries: [{ binding: 0, resource: { buffer: pb } }, { binding: 1, resource: { buffer: ab } }] }) };
    },
    release(node) {
      gpuBytes -= node.gpu.bytes;
      node.gpu.pb.destroy(); node.gpu.ab.destroy();
    },
    /** render: [{node}], opts: { viewProj, pointSize, colorMode, zRange, frame, measureVisibility } */
    draw(render, opts) {
      resize();
      const u = new Float32Array(28);
      u.set(opts.viewProj, 0);
      u[16] = w; u[17] = h; u[18] = opts.pointSize;
      new Uint32Array(u.buffer)[19] = opts.colorMode;
      u[20] = opts.zRange[0]; u[21] = opts.zRange[1];
      device.queue.writeBuffer(ubuf, 0, u);

      const enc = device.createCommandEncoder();
      const n = Math.min(render.length, MAX_SLOTS);
      let points = 0;
      if (rasterPipes) {
        fb.bufs.forEach((b) => enc.clearBuffer(b));
        const cp = enc.beginComputePass({ timestampWrites: querySet ? { querySet, beginningOfPassWriteIndex: 0 } : undefined });
        cp.setBindGroup(0, bg0);
        cp.setBindGroup(2, fb.bg);
        for (const pipe of [rasterPipes.depth, rasterPipes.color]) {
          cp.setPipeline(pipe);
          for (let i = 0; i < n; i++) {
            const g = render[i].node.gpu;
            cp.setBindGroup(1, g.bg);
            cp.setBindGroup(3, rasterPipes.slotBG, [i * 256]);
            cp.dispatchWorkgroups(Math.ceil(g.count / 256));
          }
        }
        cp.end();
        for (let i = 0; i < n; i++) points += render[i].node.gpu.count;
        const rp = enc.beginRenderPass({
          colorAttachments: [
            { view: ctx.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } },
            { view: idTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } },
          ],
          timestampWrites: querySet ? { querySet, endOfPassWriteIndex: 1 } : undefined,
        });
        rp.setPipeline(rasterPipes.resolve);
        rp.setBindGroup(0, fb.resolveBG);
        rp.draw(3);
        rp.end();
      } else {
      const pass = enc.beginRenderPass({
        colorAttachments: [
          { view: ctx.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } },
          { view: idTex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        ],
        depthStencilAttachment: { view: depthTex.createView(), depthLoadOp: "clear", depthClearValue: 1, depthStoreOp: "discard" },
        timestampWrites: querySet ? { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } : undefined,
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg0);
      for (let i = 0; i < n; i++) {
        const g = render[i].node.gpu;
        pass.setBindGroup(1, g.bg);
        pass.draw(g.count * 6, 1, 0, i);
        points += g.count;
      }
      pass.end();
      }

      let ring = null;
      if (opts.measureVisibility) {
        const gridN = Math.ceil(w / 32) * Math.ceil(h / 32);
        enc.clearBuffer(counts, 0, n * 4 || 4);
        enc.clearBuffer(counts, MAX_SLOTS * 4, gridN * 4);
        const cp = enc.beginComputePass({ timestampWrites: querySet ? { querySet, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } : undefined });
        cp.setPipeline(visPipeline);
        cp.setBindGroup(0, visBindGroup);
        cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
        cp.end();
        ring = readRing.find((r) => !r.busy); // boş halka yoksa bu karenin ölçümü atlanır (asenkron, 1–2 kare gecikme)
        if (ring) {
          enc.copyBufferToBuffer(counts, 0, ring.buf, 0, Math.max(4, n * 4));
          enc.copyBufferToBuffer(counts, MAX_SLOTS * 4, ring.buf, MAX_SLOTS * 4, gridN * 4);
          ring.gridN = gridN;
        }
      }
      let tsr = null;
      if (querySet) {
        const qc = opts.measureVisibility ? 4 : 2;
        enc.resolveQuerySet(querySet, 0, qc, tsResolve, 0);
        tsr = tsRing.find((r) => !r.busy);
        if (tsr) enc.copyBufferToBuffer(tsResolve, 0, tsr.buf, 0, 32);
      }
      device.queue.submit([enc.finish()]);

      const frame = opts.frame;
      if (ring) {
        ring.busy = true;
        const gridN = ring.gridN, gw = Math.ceil(w / 32), gh = Math.ceil(h / 32);
        ring.buf.mapAsync(GPUMapMode.READ).then(() => {
          const c = new Uint32Array(ring.buf.getMappedRange(0, Math.max(4, n * 4)).slice(0));
          const holes = new Uint32Array(ring.buf.getMappedRange(MAX_SLOTS * 4, gridN * 4).slice(0));
          ring.buf.unmap(); ring.busy = false;
          onVisibility?.(frame, c, { holes, gw, gh, cell: 32 });
        });
      }
      if (tsr) {
        tsr.busy = true;
        const vis = !!opts.measureVisibility;
        tsr.buf.mapAsync(GPUMapMode.READ).then(() => {
          const t = new BigUint64Array(tsr.buf.getMappedRange().slice(0));
          tsr.buf.unmap(); tsr.busy = false;
          onTimings?.(frame, { renderMs: Number(t[1] - t[0]) / 1e6, visMs: vis ? Number(t[3] - t[2]) / 1e6 : 0 });
        });
      }
      return { points, nodes: n };
    },
  };
  return api;
}
