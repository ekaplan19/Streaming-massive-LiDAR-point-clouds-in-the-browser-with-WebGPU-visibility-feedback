// WebGL2 backend'i (RQ4 ablation): WebGPU renderer'ı ile aynı arayüz ve aynı görüntü.
// gl.POINTS + gl_PointSize = pointSize (WebGPU sprite'ı ile aynı piksel çapı), yuvarlak discard,
// MRT ile r32ui düğüm kimliği. WebGL2'de compute yok: görünürlük sayımı için kimlik tamponu PBO'ya
// asenkron okunur (fence ile), sayım CPU'da yapılır.

const VS = `#version 300 es
precision highp float; precision highp int;
layout(location=0) in vec3 pos;
layout(location=1) in uint attr;
uniform mat4 viewProj; uniform float pointSize; uniform int colorMode; uniform vec2 zRange; uniform uint slot;
out vec3 vColor; flat out uint vSlot;
vec3 classColor(uint c) {
  if (c == 0u) return vec3(0.55, 0.55, 0.55); if (c == 1u) return vec3(0.45, 0.65, 0.35);
  if (c == 2u) return vec3(0.65, 0.5, 0.35); if (c == 3u) return vec3(0.3, 0.75, 0.3);
  if (c == 4u) return vec3(0.85, 0.3, 0.3); if (c == 5u) return vec3(0.95, 0.85, 0.2);
  if (c == 6u) return vec3(0.85, 0.35, 0.25); if (c == 7u) return vec3(0.3, 0.45, 0.95);
  if (c == 8u) return vec3(0.85, 0.5, 0.95); if (c == 9u) return vec3(0.2, 0.5, 0.9);
  if (c == 26u) return vec3(0.95, 0.6, 0.15); return vec3(0.7, 0.7, 0.7);
}
void main() {
  gl_Position = viewProj * vec4(pos, 1.0);
  gl_Position.z = gl_Position.z * 2.0 - gl_Position.w; // WebGPU [0,1] projeksiyonunu GL [-1,1]'e çevir
  gl_PointSize = pointSize;
  vec3 rgb = vec3(float(attr & 255u), float((attr >> 8u) & 255u), float((attr >> 16u) & 255u)) / 255.0;
  uint cls = attr >> 24u;
  float h = clamp((pos.z - zRange.x) / max(zRange.y - zRange.x, 1e-3), 0.0, 1.0);
  vColor = rgb;
  if (colorMode == 1) vColor = classColor(cls);
  if (colorMode == 2) vColor = classColor(cls) * (0.45 + 0.75 * h);
  vSlot = slot;
}`;
const FS = `#version 300 es
precision highp float; precision highp int;
in vec3 vColor; flat in uint vSlot;
layout(location=0) out vec4 outColor; layout(location=1) out uint outId;
void main() {
  vec2 d = gl_PointCoord * 2.0 - 1.0;
  if (dot(d, d) > 1.0) discard;
  outColor = vec4(vColor, 1.0); outId = vSlot + 1u;
}`;

export async function createWebGL2Renderer(canvas, { onVisibility, onTimings } = {}) {
  const gl = canvas.getContext("webgl2", { antialias: false, depth: false, alpha: false, powerPreference: "high-performance", preserveDrawingBuffer: false });
  if (!gl) throw new Error("WebGL2 yok");
  const dbg = gl.getExtension("WEBGL_debug_renderer_info");
  const rendererName = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const tq = gl.getExtension("EXT_disjoint_timer_query_webgl2");
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  const U = Object.fromEntries(["viewProj", "pointSize", "colorMode", "zRange", "slot"].map((n) => [n, gl.getUniformLocation(prog, n)]));

  let w = 0, h = 0, fbo, colorRb, idRb, depthRb;
  function resize() {
    if (canvas.width === w && canvas.height === h) return;
    w = canvas.width; h = canvas.height;
    [colorRb, idRb, depthRb].forEach((r) => r && gl.deleteRenderbuffer(r));
    fbo ??= gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const rb = (fmt, att) => { const r = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, r); gl.renderbufferStorage(gl.RENDERBUFFER, fmt, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, att, gl.RENDERBUFFER, r); return r; };
    colorRb = rb(gl.RGBA8, gl.COLOR_ATTACHMENT0);
    idRb = rb(gl.R32UI, gl.COLOR_ATTACHMENT1);
    depthRb = rb(gl.DEPTH_COMPONENT32F, gl.DEPTH_ATTACHMENT);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  }

  // Asenkron kimlik okuma halkası
  const ring = Array.from({ length: 3 }, () => ({ pbo: gl.createBuffer(), sync: null, frame: 0, n: 0, busy: false }));
  const timers = [];
  let gpuBytes = 0;

  function pollReadbacks() {
    for (const r of ring) {
      if (!r.busy || !r.sync) continue;
      const st = gl.clientWaitSync(r.sync, 0, 0);
      if (st === gl.TIMEOUT_EXPIRED) continue;
      gl.deleteSync(r.sync); r.sync = null;
      const t0 = performance.now();
      const ids = new Uint32Array(w * h);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, r.pbo);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, ids);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const counts = new Uint32Array(Math.max(1, r.n));
      for (let i = 0; i < ids.length; i++) { const v = ids[i]; if (v && v <= r.n) counts[v - 1]++; }
      r.busy = false;
      r.cpuCountMs = performance.now() - t0;
      lastCpuCountMs = r.cpuCountMs;
      onVisibility?.(r.frame, counts);
    }
    for (let i = timers.length - 1; i >= 0; i--) {
      const t = timers[i];
      if (gl.getQueryParameter(t.q, gl.QUERY_RESULT_AVAILABLE)) {
        const ns = gl.getQueryParameter(t.q, gl.QUERY_RESULT);
        if (!gl.getParameter(tq.GPU_DISJOINT_EXT)) onTimings?.(t.frame, { renderMs: ns / 1e6, visMs: 0, visCpuMs: lastCpuCountMs });
        gl.deleteQuery(t.q); timers.splice(i, 1);
      }
    }
  }
  let lastCpuCountMs = 0;

  return {
    backend: "webgl2",
    adapterInfo: { vendor: rendererName, architecture: "webgl2" },
    hasTimestamps: !!tq,
    get gpuBytes() { return gpuBytes; },
    upload(node, d) {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const pb = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, d.positions, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      const ab = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, ab); gl.bufferData(gl.ARRAY_BUFFER, d.attr, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1); gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
      gl.bindVertexArray(null);
      const bytes = d.positions.byteLength + d.attr.byteLength;
      gpuBytes += bytes;
      return { vao, pb, ab, count: d.count, bytes };
    },
    release(node) {
      gpuBytes -= node.gpu.bytes;
      gl.deleteVertexArray(node.gpu.vao); gl.deleteBuffer(node.gpu.pb); gl.deleteBuffer(node.gpu.ab);
    },
    draw(render, opts) {
      resize();
      pollReadbacks();
      let q = null;
      if (tq && timers.length < 4) { q = gl.createQuery(); gl.beginQuery(tq.TIME_ELAPSED_EXT, q); }
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(0, 0, w, h);
      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 1]);
      gl.clearBufferuiv(gl.COLOR, 1, [0, 0, 0, 0]);
      gl.clearBufferfi(gl.DEPTH_STENCIL, 0, 1, 0);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS);
      gl.useProgram(prog);
      gl.uniformMatrix4fv(U.viewProj, false, opts.viewProj);
      gl.uniform1f(U.pointSize, opts.pointSize);
      gl.uniform1i(U.colorMode, opts.colorMode);
      gl.uniform2f(U.zRange, opts.zRange[0], opts.zRange[1]);
      let points = 0;
      for (let i = 0; i < render.length; i++) {
        const g = render[i].node.gpu;
        gl.uniform1ui(U.slot, i);
        gl.bindVertexArray(g.vao);
        gl.drawArrays(gl.POINTS, 0, g.count);
        points += g.count;
      }
      gl.bindVertexArray(null);
      if (opts.measureVisibility) {
        const r = ring.find((x) => !x.busy);
        if (r) {
          gl.readBuffer(gl.COLOR_ATTACHMENT1);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, r.pbo);
          gl.bufferData(gl.PIXEL_PACK_BUFFER, w * h * 4, gl.STREAM_READ);
          gl.readPixels(0, 0, w, h, gl.RED_INTEGER, gl.UNSIGNED_INT, 0);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
          r.sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
          r.frame = opts.frame; r.n = render.length; r.busy = true;
        }
      }
      // Rengi kanvasa aktar (y ekseni GL'de yukarı: blit ile aynı yön korunur)
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
      gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (q) { gl.endQuery(tq.TIME_ELAPSED_EXT); timers.push({ q, frame: opts.frame }); }
      gl.flush();
      return { points, nodes: render.length };
    },
  };
}
