"""Recompute the headline quantities from archived evidence. Run with Python 3.10+."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O to enable the checks.")

def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))

for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    checksum, filename = line.split("  ", 1)
    assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == checksum, filename

from collections import defaultdict
data = rows("results/episodes.csv")
assert len(data) == 14400
cells = defaultdict(dict)
for r in data:
    group = cells[r["arm"]]
    key = (r["config"], r["layout"], r["init"], r["target"])
    assert key not in group
    group[key] = r["end"] == "success"
assert len(cells) == 36
layouts = set(next(iter(cells.values())))
assert len(layouts) == 400 and all(set(x) == layouts for x in cells.values())
reference = read("reports/24h/grid_evidence.json")
for i, n in enumerate([240, 960, 3840, 15360]):
    scores = []
    for size in "sml":
        key = f"c{i}{size}"
        wins = [sum(cells[key + str(j)].values()) for j in range(3)]
        assert sum(wins) == reference[key]["wins"]
        assert all(abs(w/400-x)<1e-7 for w,x in zip(wins, reference[key]["seeds"]))
        scores.append(f"{sum(wins)/1200:.2%}")
    print(n, *scores)
