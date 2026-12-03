// 3D Tiles 1.1 tileset.json -> düz düğüm listesi. Tüm geometri kök çerçevesinde (gotiler yalnızca köke transform koyar).

export async function loadTileset(url) {
  const res = await fetch(url);
  const json = await res.json();
  const base = new URL(url, location.href);
  const classCodes = json.metadata?.properties?.CLASS_CODES || [];
  const nodes = [];

  const visit = (t, parent, depth) => {
    if (t.transform && parent) throw new Error("Alt düğüm transform'u desteklenmiyor");
    const b = t.boundingVolume.box;
    if (!b) throw new Error("Yalnızca box bounding volume destekleniyor");
    const ax = [b[3], b[4], b[5]], ay = [b[6], b[7], b[8]], az = [b[9], b[10], b[11]];
    const radius = Math.sqrt(ax.reduce((s, v) => s + v * v, 0) + ay.reduce((s, v) => s + v * v, 0) + az.reduce((s, v) => s + v * v, 0));
    const props = t.metadata?.properties || {};
    const node = {
      id: nodes.length,
      parent,
      children: [],
      depth,
      center: [b[0], b[1], b[2]],
      halfAxes: [ax, ay, az],
      radius,
      geometricError: t.geometricError,
      uri: t.content?.uri ? new URL(t.content.uri, base).href : null,
      points: props.POINT_COUNT ?? 0,
      bytes: props.CONTENT_BYTES ?? 0,
      classRatios: props.CLASS_RATIOS || [],
      detail: props.DETAIL ?? 0,
      // çalışma zamanı durumu
      state: "none", // none | loading | loaded
      gpu: null,
      lastWanted: -1,
      lastRendered: -1,
      visibility: null, // GPU'dan gelen son V(n) ölçümü
      semantic: 0,
    };
    nodes.push(node);
    if (parent) parent.children.push(node);
    (t.children || []).forEach((c) => visit(c, node, depth + 1));
  };
  visit(json.root, null, 0);
  return { json, nodes, root: nodes[0], classCodes, rootTransform: json.root.transform || null };
}

// S(n) = Σ_c ω_c · h_c(n). profile: { classCode: weight }, eksik sınıf ağırlığı = profile.default ?? 0
export function applyProfile(tileset, profile) {
  const w = tileset.classCodes.map((c) => profile[c] ?? profile.default ?? 0);
  for (const n of tileset.nodes) n.semantic = n.classRatios.reduce((s, h, i) => s + h * w[i], 0);
}
