// Ölçümler için yerel statik sunucu. Repo kökünü sunar (viewers/, data/, tools/potree build).
// Önbellek kapalı: her koşu soğuk başlangıç ölçer. Sunucu tarafı bayt sayımı CDP sayımını doğrulamak içindir.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript",
  ".css": "text/css", ".json": "application/json", ".glb": "model/gltf-binary",
  ".bin": "application/octet-stream", ".png": "image/png", ".svg": "image/svg+xml",
  ".wasm": "application/wasm", ".map": "application/json",
};

export const stats = { requests: 0, bytes: 0 };

export function startServer(port = 8123) {
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, "http://x");
    if (url.pathname === "/__stats") {
      res.writeHead(200, { "content-type": "application/json" });
      return res.end(JSON.stringify(stats));
    }
    if (url.pathname === "/__reset") {
      stats.requests = 0; stats.bytes = 0;
      return res.end("ok");
    }
    const file = path.join(ROOT, decodeURIComponent(url.pathname));
    if (!file.startsWith(ROOT)) { res.writeHead(403); return res.end(); }
    fs.stat(file, (err, st) => {
      if (err || !st.isFile()) { res.writeHead(404); return res.end(); }
      const headers = {
        "content-type": TYPES[path.extname(file).toLowerCase()] || "application/octet-stream",
        "cache-control": "no-store",
        "access-control-allow-origin": "*",
        "accept-ranges": "bytes",
      };
      // Potree 2.0 octree.bin'i Range istekleriyle okur.
      const range = req.headers.range && /bytes=(\d+)-(\d*)/.exec(req.headers.range);
      let start = 0, end = st.size - 1, status = 200;
      if (range) {
        start = Number(range[1]);
        end = range[2] ? Math.min(Number(range[2]), st.size - 1) : st.size - 1;
        status = 206;
        headers["content-range"] = `bytes ${start}-${end}/${st.size}`;
      }
      headers["content-length"] = end - start + 1;
      stats.requests++; stats.bytes += end - start + 1;
      res.writeHead(status, headers);
      if (req.method === "HEAD") return res.end();
      fs.createReadStream(file, { start, end }).pipe(res);
    });
  });
  return new Promise((r) => server.listen(port, "127.0.0.1", () => r(server)));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const port = Number(process.argv[2] || 8123);
  await startServer(port);
  console.log(`http://127.0.0.1:${port}/  (kök: ${ROOT})`);
}
