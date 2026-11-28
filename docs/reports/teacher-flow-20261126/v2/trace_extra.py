"""Raw lines around messages A and B, for the timeline pictures in the v2 report (read-only).

Only reads the original capture; no model, no training, no writes outside this folder.
Run (Windows PowerShell):
wsl -d Ubuntu-24.04 -- bash -lc '/home/tim/can-fl/.venv/bin/python -I /mnt/c/Users/tim/Desktop/can-fl-20261121/docs/reports/teacher-flow-20261126/v2/trace_extra.py'
"""

import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
ev = json.loads((REPORT / "evidence.json").read_text(encoding="utf-8"))
raw = Path(ev["provenance"]["raw_path"])
assert raw.exists(), raw

h = hashlib.sha256()
with open(raw, "rb") as f:
    for b in iter(lambda: f.read(4 << 20), b""):
        h.update(b)
assert h.hexdigest() == ev["provenance"]["raw_sha256"], "raw file changed"

lo, hi = 71700, 71760  # 1-based line numbers; A is 71,748 and B is 71,756
near = []
first = None
with open(raw, encoding="ascii") as f:
    for n, line in enumerate(f, 1):
        if n == 1:
            first = line.rstrip("\n")
        if n < lo:
            continue
        if n > hi:
            break
        p = line.split()
        i, _ = p[2].split("#", 1)
        near.append(dict(line=n, raw=line.rstrip("\n"), ts=float(p[0][1:-1]), can_id=int(i, 16)))

# the recording has one continuous segment (evidence.json), so its first line is the segment start
out = dict(
    generated=time.strftime("%Y-%m-%d %H:%M:%S"),
    raw_path=str(raw),
    raw_sha256=h.hexdigest(),
    first_line=first,
    segment_start_ts=float(first.split()[0][1:-1]),
    near=near,
)
(HERE / "evidence-extra.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(dict(near=len(near), first=near[0]["line"], last=near[-1]["line"])))
