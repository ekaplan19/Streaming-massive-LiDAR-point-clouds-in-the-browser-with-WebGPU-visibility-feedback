"""Downloads the open LiDAR inputs used in the paper into data/raw/ and checks them.

  python scripts/fetch_datasets.py [ahn4_delft ahn4_calib usgs3dep_sf toronto3d]   (default: all)

* AHN4 (two GeoTiles sub-tiles): direct HTTPS download, verified against data_checksums/SHA256SUMS.
* USGS 3DEP San Francisco: 500 x 500 m cut from the public Entwine Point Tile on AWS (pipeline/fetch_ept.py),
  then noise classes 7 and 18 are removed (scripts/clean_noise.py). EPT node order can change the byte layout,
  so this set is verified by point count (38,556,991 after cleaning), not by hash.
* Toronto-3D: CC BY-NC 4.0, distributed by its authors through a link on their GitHub page. The script does not
  download it; it prints the steps and converts the PLY files once Toronto_3D.zip is in data/raw/toronto3d/.
  The converted LAZ files are checked by point count (the LAZ header carries the conversion date, so hashes differ).
"""
import hashlib
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SUMS = {}
for line in (ROOT / "data_checksums" / "SHA256SUMS").read_text().splitlines():
    if line.strip() and not line.startswith("#"):
        h, name = line.split(maxsplit=1)
        SUMS[name.lstrip("*")] = h

AHN4 = {
    "ahn4_delft": ("https://geotiles.citg.tudelft.nl/AHN4_T/37EN1_01.LAZ", "data/raw/ahn4_delft/C_37EN1_01.LAZ"),
    "ahn4_calib": ("https://geotiles.citg.tudelft.nl/AHN4_T/37EN1_02.LAZ", "data/raw/ahn4_calib/C_37EN1_02.LAZ"),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(rel):
    p = ROOT / rel
    want = SUMS.get(rel)
    got = sha256(p)
    status = "OK" if got == want else f"MISMATCH (expected {want})"
    print(f"  sha256 {rel}: {status}")
    return got == want


def download(url, rel):
    dst = ROOT / rel
    if dst.exists():
        print(f"  {rel} exists, skipping download")
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {url}")
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
    check(rel)


def usgs():
    raw = RAW / "usgs3dep" / "sf_downtown.laz"
    clean = RAW / "usgs3dep_sf" / "sf_downtown_clean.laz"
    if not raw.exists():
        subprocess.run([sys.executable, str(ROOT / "pipeline" / "fetch_ept.py"), "CA_SanFrancisco_1_B23", "--lonlat", "-122.398", "37.792",
                        "--size", "500", "--out", str(raw)], check=True)
    if not clean.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "clean_noise.py"), str(raw), str(clean)], check=True)
    import laspy
    n = laspy.open(clean).header.point_count
    print(f"  usgs3dep_sf: {n:,} points after cleaning ({'OK' if n == 38556991 else 'DIFFERS from the paper: 38,556,991'})")


def toronto():
    d = RAW / "toronto3d"
    z = d / "Toronto_3D.zip"
    if not z.exists():
        print("  Toronto-3D (CC BY-NC 4.0) must be downloaded by hand:\n"
              "    1. Open https://github.com/WeikaiTan/Toronto-3D and follow the download link.\n"
              f"    2. Save Toronto_3D.zip as {z.relative_to(ROOT)} and run this script again.")
        return
    check("data/raw/toronto3d/Toronto_3D.zip")
    if not all((d / f"L00{i}.ply").exists() for i in range(1, 5)):
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                name = Path(m).name
                if name.endswith(".ply") or name in ("Colors.xml", "Mavericks_classes_9.txt"):
                    (d / name).write_bytes(zf.read(m))
    if not all((d / f"L00{i}.laz").exists() for i in range(1, 5)):
        subprocess.run([sys.executable, str(ROOT / "pipeline" / "ply_to_laz.py"), *[str(d / f"L00{i}.ply") for i in range(1, 5)],
                        "--out", str(d)], check=True)
    import laspy
    expected = {1: 21567172, 2: 10283800, 3: 39721590, 4: 6747648}  # point counts in the paper's run
    for i, n0 in expected.items():
        n = laspy.open(d / f"L00{i}.laz").header.point_count
        print(f"  L00{i}.laz: {n:,} points ({'OK' if n == n0 else f'DIFFERS, expected {n0:,}'})")
    print("  note: the PLY files stay in data/raw/toronto3d/ but pipeline/convert.py reads only the .laz files")


def main():
    want = sys.argv[1:] or ["ahn4_delft", "ahn4_calib", "usgs3dep_sf", "toronto3d"]
    for ds in want:
        print(f"[{ds}]")
        if ds in AHN4:
            download(*AHN4[ds])
        elif ds == "usgs3dep_sf":
            usgs()
        elif ds == "toronto3d":
            toronto()
        else:
            sys.exit(f"unknown dataset {ds}")


if __name__ == "__main__":
    main()
