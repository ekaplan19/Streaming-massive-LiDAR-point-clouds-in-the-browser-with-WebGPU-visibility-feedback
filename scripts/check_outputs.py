"""Compares the regenerated outputs with the published ones (committed in this repository)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["results/tables/all_runs.csv"] + [f"paper/build/tables/table{i}.csv" for i in range(1, 10)] + ["paper/build/tables/text_numbers.json"]


def published(rel):
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def norm(b):
    return b.replace(b"\r\n", b"\n")


if subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True).returncode != 0:
    sys.exit("not a git checkout: cannot compare with the published files")
bad = 0
for rel in FILES:
    ref = published(rel)
    if ref is None:
        bad += 1
        print(f"MISSING    {rel} (not in the repository)")
        continue
    same = norm((ROOT / rel).read_bytes()) == norm(ref)
    bad += not same
    print(f"{'identical' if same else 'DIFFERENT'}  {rel}")
print("All outputs identical to the published results." if not bad else f"{bad} file(s) differ from the published results.")
sys.exit(1 if bad else 0)
