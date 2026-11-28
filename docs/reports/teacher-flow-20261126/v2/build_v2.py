"""Build the v2 report: same content as ../index.html, new presentation.

Inputs (nothing is recomputed here):
  ../evidence.json         the original measured evidence (made by ../trace_report.py)
  evidence-extra.json      raw lines 71,700-71,760 around A and B, only used for the timeline pictures
  src/style.css, src/body.html, src/app.js
Outputs:
  index.html     standalone page (open directly; print and JSON download work here)
  artifact.html  same page without the document skeleton, for publishing as a claude.ai artifact
                 (print, download and links to local files are hidden there because they cannot work)

Usage (Windows PowerShell):  python -I build_v2.py
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
ROOT = REPORT.parents[2]

d = json.loads((REPORT / "evidence.json").read_text(encoding="utf-8"))
ex = json.loads((HERE / "evidence-extra.json").read_text(encoding="utf-8"))
assert ex["raw_sha256"] == d["provenance"]["raw_sha256"]

# same source spans as ../build_report.py
SPANS = {
    "read": ("teacher/road.py", 54, 81),
    "split": ("teacher/road.py", 159, 169),
    "blocks": ("teacher/road.py", 218, 232),
    "windows": ("teacher/dataset.py", 31, 42),
    "window_lines": ("teacher/dataset.py", 45, 49),
    "text": ("teacher/text.py", 64, 84),
    "encode": ("teacher/mlm.py", 59, 87),
    "char": ("teacher/mlm.py", 35, 42),
    "tokenmap": ("teacher/mlm.py", 45, 56),
    "teacher": ("teacher/mlm.py", 111, 132),
    "mask": ("teacher/mlm.py", 90, 100),
    "pad": ("teacher/mlm.py", 103, 108),
    "forward": ("teacher/mlm.py", 134, 153),
    "train": ("teacher/mlm.py", 249, 279),
    "val": ("teacher/mlm.py", 190, 247),
    "score": ("teacher/mlm.py", 288, 315),
    "top5": ("teacher/run.py", 322, 325),
    "metrics": ("metrics.py", 11, 37),
}
d["code"] = {}
for key, (f, a, b) in SPANS.items():
    lines = (ROOT / "src/canfl" / f).read_text(encoding="utf-8").splitlines()
    d["code"][key] = {"file": "src/canfl/" + f, "start": a, "end": b, "text": "\n".join(lines[a - 1 : b])}
# same "report" block as ../build_report.py, so the downloaded JSON keeps the first version's labels
d["report"] = {
    "scope": "ROAD v2 / ModernBERT seg4 / 2026-11-21 snapshot",
    "inference": "CPU FP32 evaluation of existing historical v1 mb15-seg4; no training or optimizer update",
    "real_outputs": ["original source lines", "read_log arrays", "v2 block assignment", "128-row window",
                     "message_text", "4 segments", "tokenizer IDs and offsets", "character/message map", "fixed-seed masks",
                     "PAD/attention", "historical checkpoint forward probabilities/NLL", "8-group message scores/top5"],
    "teaching_only": ["gradient-update animation", "validation-loss example", "threshold slider and ROC/AUC 4-window example"],
}
d["near"] = ex["near"]
d["segment_start_ts"] = ex["segment_start_ts"]

blob = json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
css = (HERE / "src/style.css").read_text(encoding="utf-8")
body = (HERE / "src/body.html").read_text(encoding="utf-8")
js = (HERE / "src/app.js").read_text(encoding="utf-8")

TITLE = "CAN → ModernBERT 流程報告"
FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700'
    '&family=JetBrains+Mono:wght@400;500;700&family=Noto+Sans+TC:wght@400;500;700;900&display=swap">'
)


def page(local: bool) -> str:
    head = f"<title>{TITLE}</title>\n" '<meta name="claude:viewport-fit-sides" content="cover">\n' f"{FONTS}\n<style>\n{css}\n</style>\n"
    flag = f"<script>window.REPORT_LOCAL={'true' if local else 'false'};</script>\n"
    # the artifact viewer cannot print or download, so its copy leaves out that code entirely
    script = js if local else re.sub(r"/\*LOCAL-ONLY-START\*/.*?/\*LOCAL-ONLY-END\*/", "", js, flags=re.S)
    assert local or "a.download" not in script
    tail = f'<script id="evidence" type="application/json">{blob}</script>\n<script>\n{script}\n</script>\n'
    if not local:
        return head + flag + body + "\n" + tail
    return (
        '<!doctype html>\n<html lang="zh-Hant">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        + head
        + flag
        + "</head>\n<body>\n"
        + body
        + "\n"
        + tail
        + "</body>\n</html>\n"
    )


(HERE / "index.html").write_text(page(True), encoding="utf-8")
(HERE / "artifact.html").write_text(page(False), encoding="utf-8")
print("evidence", len(blob.encode("utf-8")), "bytes; index.html", len(page(True).encode("utf-8")), "bytes")
