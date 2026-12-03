"""Veri seti başına 5 senaryolu kamera yolu (60 s) + sentetik dikkat (gaze) izi üretir.

Yollar tileset'in kök çerçevesinde (z yukarı, metre). Hedefler tile metadata'sından seçilir:
bina oranı en yüksek yaprak tile (orbit/zoom hedefi), zemin yüksekliği zemin ağırlıklı tile'lardan.

Sentetik gaze (eye tracker yok): fiksasyon + sakkad modeli. Bakış ekran merkezinden
kamera açısal hızı yönünde önde gider (baş–göz eşgüdümü), üstüne σ=4° izotropik saçılım; sakkad aralığı
250–450 ms. Parametreler aşağıda sabit ve tohumludur; EyeNavGS istatistiklerinden doğrudan örneklenmemiştir.

Kullanım: python harness/make_paths.py ahn4_delft  -> harness/paths/<id>/<senaryo>.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DT = 0.25
DURATION = 60.0
FOV_Y = math.radians(60)
ASPECT = 16 / 9

PROFILE = {
    # mode: aerial (havadan) | street (mobil); building: bina sınıf kodu
    "ahn4_delft": {"mode": "aerial", "building": 6, "ground": 2},
    "toronto3d": {"mode": "street", "building": 4, "ground": 1},
    "ahn4_calib": {"mode": "aerial", "building": 6, "ground": 2},
    "usgs3dep_sf": {"mode": "aerial", "building": 1, "ground": 2, "hscale": 2.0},  # bina sınıfı yok; sınıf 1 (bina+bitki) hedef
}


def load_tiles(ds):
    ts = json.loads((ROOT / "data" / "3dtiles" / ds / "tileset.json").read_text())
    codes = ts["metadata"]["properties"]["CLASS_CODES"]
    leaves = []

    def walk(t):
        if not t.get("children"):
            b = t["boundingVolume"]["box"]
            p = t.get("metadata", {}).get("properties", {})
            leaves.append({"c": np.array(b[:3]), "hz": abs(b[11]), "h": dict(zip(codes, p.get("CLASS_RATIOS", []))), "n": p.get("POINT_COUNT", 0)})
        for c in t.get("children", []):
            walk(c)

    walk(ts["root"])
    b = ts["root"]["boundingVolume"]["box"]
    return leaves, np.array(b[:3]), np.array([abs(b[3]), abs(b[7]), abs(b[11])])


def look(eye, target):
    return {"eye": [float(v) for v in eye], "target": [float(v) for v in target]}


def scenario_frames(name, P, leaves, center, half, rng):
    prof = P
    gz = float(np.median([l["c"][2] - l["hz"] for l in leaves if l["h"].get(prof["ground"], 0) > 0.5] or [center[2] - half[2]]))
    bld = max((l for l in leaves if l["n"] > np.median([x["n"] for x in leaves])), key=lambda l: l["h"].get(prof["building"], 0))
    bt = bld["c"].copy(); bt[2] = max(bt[2], gz + 5)
    xy = np.array([l["c"][:2] for l in leaves])
    # Ana eksen (yol yönü / veri uzanımı)
    cov = np.cov((xy - xy.mean(0)).T)
    w, v = np.linalg.eigh(cov)
    axis = np.append(v[:, -1], 0.0)
    ext = float(np.sqrt(w[-1]) * 1.7)
    side = np.cross([0, 0, 1], axis)
    mid = np.append(xy.mean(0), gz)
    aerial = prof["mode"] == "aerial"
    hs = prof.get("hscale", 1.0)  # yüksek katlı şehir: havadan yükseklikleri ölçekle
    ts = np.arange(0, DURATION + 1e-9, DT)
    out = []
    for t in ts:
        u = t / DURATION
        if name == "flyover":  # yüksekten geçiş
            h = 250 * hs if aerial else 15
            eye = mid + axis * ext * (2 * u - 1) + [0, 0, h]
            tgt = eye + axis * (h * 1.2) - [0, 0, h * (0.9 if aerial else 0.6)]
        elif name == "orbit":  # bina etrafında
            r, h = (70 * hs, 45 * hs) if aerial else (25, 10)
            a = 2 * math.pi * u
            eye = bt + [r * math.cos(a), r * math.sin(a), h]
            tgt = bt
        elif name == "zoom":  # sokak seviyesine yakınlaşma
            s = 1 - (1 - u) ** 2
            h0, h1 = (450 * hs, 3 * hs) if aerial else (150, 2)
            d0, d1 = (250, 40) if aerial else (120, 25)
            h = h0 + (h1 - h0) * s
            d = d0 + (d1 - d0) * s
            eye = bt + side * d + [0, 0, h]
            tgt = bt
        elif name == "pan":  # yatay tarama
            h = 80 * hs if aerial else 2.5
            a = 2 * math.pi * u
            eye = mid + [0, 0, h]
            dirv = np.array([math.cos(a), math.sin(a), -0.35 if aerial else -0.05])
            tgt = eye + dirv * 50
        elif name == "abrupt":  # ani yön değişimleri: her 5 s'de yeni yön, 0.3 s geçiş
            h = 60 * hs if aerial else 2.5
            eye = mid + axis * ext * 0.6 * (2 * u - 1) + [0, 0, h]
            seg = int(t // 5)
            headings = rng.uniform(0, 2 * math.pi, size=14)
            a0, a1 = headings[max(seg - 1, 0)], headings[seg]
            k = min(1.0, (t - seg * 5) / 0.3)
            a = a0 + (a1 - a0) * k
            dirv = np.array([math.cos(a), math.sin(a), -0.4 if aerial else -0.05])
            tgt = eye + dirv * 50
        out.append({"t": round(float(t), 3), **look(eye, tgt)})
    return out


def add_gaze(frames, rng):
    """Fiksasyon/sakkad + açısal hız yönünde öncü bakış; NDC olarak yazılır."""
    th = math.tan(FOV_Y / 2)
    gx = gy = 0.0
    next_sacc = 0.0
    prev_dir = None
    for f in frames:
        e, tg = np.array(f["eye"]), np.array(f["target"])
        d = (tg - e) / np.linalg.norm(tg - e)
        yaw_rate = pitch_rate = 0.0
        if prev_dir is not None:
            yaw_rate = (math.atan2(d[1], d[0]) - math.atan2(prev_dir[1], prev_dir[0]))
            yaw_rate = (yaw_rate + math.pi) % (2 * math.pi) - math.pi
            pitch_rate = math.asin(np.clip(d[2], -1, 1)) - math.asin(np.clip(prev_dir[2], -1, 1))
            yaw_rate /= DT; pitch_rate /= DT
        prev_dir = d
        if f["t"] >= next_sacc:
            # öncü bileşen: 0.25 s ileriye bakış, ±15° ile sınırlı; saçılım σ=4°
            lead_x = np.clip(-yaw_rate * 0.25, -math.radians(15), math.radians(15))
            lead_y = np.clip(pitch_rate * 0.25, -math.radians(10), math.radians(10))
            gx = lead_x + rng.normal(0, math.radians(4))
            gy = lead_y + rng.normal(0, math.radians(4))
            next_sacc = f["t"] + rng.uniform(0.25, 0.45)
        f["gaze"] = [float(np.clip(math.tan(gx) / (th * ASPECT), -0.95, 0.95)), float(np.clip(math.tan(gy) / th, -0.95, 0.95))]


def main():
    ds = sys.argv[1]
    leaves, center, half = load_tiles(ds)
    out = ROOT / "harness" / "paths" / ds
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(["flyover", "orbit", "zoom", "pan", "abrupt"]):
        rng = np.random.default_rng(1000 + i)
        fr = scenario_frames(name, PROFILE[ds], leaves, center, half, rng)
        add_gaze(fr, rng)
        (out / f"{name}.json").write_text(json.dumps({"dataset": ds, "scenario": name, "duration": DURATION, "fovY": FOV_Y, "keyframes": fr}))
        print(name, len(fr), "kare; başlangıç", fr[0]["eye"], "->", fr[0]["target"])


if __name__ == "__main__":
    main()
