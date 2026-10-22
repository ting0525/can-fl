"""把 s07-results.json 做成 S7 結果網頁（表格的數字從結果檔算，說明文字在 s07-template.html）。

用法（在筆電上，只用標準函式庫）：
    ssh fl-cloud "wsl -d Ubuntu-24.04 -- cat /home/tim/data/can-fl/outputs/s07-results.json" > s07-results.json
    python docs/reports/s07_report.py s07-results.json docs/reports/s07-results.html
"""

import json
import sys
from pathlib import Path

TEMPLATE = Path(__file__).with_name("s07-template.html")

r = json.load(open(sys.argv[1], encoding="utf-8"))
M, X = r["main"], r["x1"]
FEATS = ["F0", "F1", "F2", "F3", "F4", "F5"]
ATT = ["dos", "fuzzy", "gear", "rpm"]
ATT_NAME = {"dos": "DoS", "fuzzy": "Fuzzy", "gear": "gear", "rpm": "RPM"}
CLS = ["normal"] + ATT
CLS_NAME = {"normal": "正常", **ATT_NAME}
NAME = {
    "F0": "只用訊息數",
    "F1": "MOMENT 通道平均，整個窗口",
    "F2": "MOMENT 通道平均，整個＋最後 64 格",
    "F3": "F2＋訊息數",
    "F4": "MOMENT 每個通道分開",
    "F5": "F4＋訊息數",
}
TEACHER = r["teachers"]
STRIDE_S = 0.64  # 每 64 格 × 10 毫秒判一次


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


def feat(f, task=None):
    chip = ""
    if task and TEACHER.get(task, {}).get("feature") == f:
        chip = '<span class="chip">老師</span>'
    return f'<th scope="row"><span class="code">{f}</span> {NAME[f]}{chip}</th>'


def heat(v, text, tip="", extra=""):
    v = max(0.0, min(1.0, v))
    t = f' title="{tip}"' if tip else ""
    return f'<td class="heat{extra}" style="--v:{v:.3f}"{t}>{text}</td>'


def best(values, hi=True):
    b = max(values) if hi else min(values)
    return [v == b for v in values]


def cell(text, is_best=False):
    return f"<td><strong>{text}</strong></td>" if is_best else f"<td>{text}</td>"


def table(head, rows, cls=""):
    h = "".join(f"<th scope=\"col\">{x}</th>" for x in head)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


# 表 1：二分類
a = {f: M[f"A-{f}"] for f in FEATS}
cols = {
    "f1": [a[f]["binary"]["f1"] for f in FEATS],
    "fpr": [a[f]["binary"]["false_positive_rate"] for f in FEATS],
    "auc": [a[f]["binary"]["auroc"] for f in FEATS],
}
bf1, bfpr, bauc = best(cols["f1"]), best(cols["fpr"], hi=False), best(cols["auc"])
rows = []
for i, f in enumerate(FEATS):
    x, b = a[f], a[f]["binary"]
    secs = STRIDE_S / b["false_positive_rate"]
    rows.append(
        "<tr>" + feat(f, "A")
        + f"<td>{x['C']:g}</td><td>{max(x['cv'].values()):.3f}</td>"
        + cell(f"{b['f1']:.4f}", bf1[i])
        + f"<td>{pct(b['precision'])}</td><td>{pct(b['recall'])}</td>"
        + cell(pct(b["false_positive_rate"]), bfpr[i])
        + f"<td>約 {secs:.0f} 秒</td><td>{b['false_positives']}</td><td>{b['false_negatives']}</td>"
        + cell(f"{b['auroc']:.4f}", bauc[i])
        + "</tr>"
    )
T1 = table(
    ["特徵", "C", "交叉驗證 F1", "測試 F1", "精確率", "偵測率", "誤報率", "粗估多久誤報一次", "誤報數", "漏報數", "AUROC"],
    rows,
)
rows = []
for f in FEATS:
    d = a[f]["binary"]["detection_by_attack"]
    rows.append("<tr>" + feat(f) + "".join(heat((d[k] - 0.9) / 0.1, pct(d[k]), f"{f}：{ATT_NAME[k]} 抓到 {pct(d[k])}") for k in ATT) + "</tr>")
T1b = table(["特徵"] + [ATT_NAME[k] for k in ATT], rows, "narrow")

# 表 2：五類
b5 = {f: M[f"B-{f}"] for f in FEATS}
mf1 = [b5[f]["five"]["macro_f1"] for f in FEATS]
bm = best(mf1)
rows = []
for i, f in enumerate(FEATS):
    x, t = b5[f], b5[f]["five"]
    rows.append(
        "<tr>" + feat(f, "B")
        + f"<td>{x['dim']:,}</td><td>{x['C']:g}</td><td>{max(x['cv'].values()):.3f}</td>"
        + cell(f"{t['macro_f1']:.3f}", bm[i])
        + f"<td>{pct(t['accuracy'])}</td><td>{t['auroc_ovr']:.4f}</td><td>{pct(t['false_positive_rate'])}</td><td>{pct(t['detection_rate'])}</td></tr>"
    )
T2 = table(["特徵", "維度", "C", "交叉驗證 macro F1", "測試 macro F1", "準確率", "AUROC", "誤報率", "偵測率"], rows)
rows = []
for f in FEATS:
    t = b5[f]["five"]["f1"]
    rows.append("<tr>" + feat(f) + "".join(heat((t[c] - 0.5) / 0.5, f"{t[c]:.3f}", f"{f}：{CLS_NAME[c]} 的 F1 {t[c]:.3f}") for c in CLS) + "</tr>")
T2b = table(["特徵"] + [CLS_NAME[c] for c in CLS], rows, "narrow")

# 混淆矩陣
mats = []
for f in FEATS:
    cm = b5[f]["five"]["confusion"]
    body = []
    for i, row in enumerate(cm):
        n = sum(row)
        tds = "".join(
            heat(v / n, f"{v:,}", f"真實 {CLS_NAME[CLS[i]]} → 判成 {CLS_NAME[CLS[j]]}：{v} 個（{pct(v / n)}）", " diag" if i == j else "")
            for j, v in enumerate(row)
        )
        body.append(f'<tr><th scope="row">{CLS_NAME[CLS[i]]}</th>{tds}</tr>')
    head = "".join(f'<th scope="col">{CLS_NAME[c]}</th>' for c in CLS)
    mats.append(
        f'<figure class="cm"><figcaption><span class="code">{f}</span> {NAME[f]}'
        f'<span class="cmscore">macro F1 {b5[f]["five"]["macro_f1"]:.3f}</span></figcaption>'
        f'<div class="tw"><table><thead><tr><th scope="col"><span class="sr">真實＼判成</span></th>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div></figure>"
    )
CM = '<div class="cms">' + "".join(mats) + "</div>"


def pair(f, i, j):
    cm = b5[f]["five"]["confusion"]
    return cm[i][j] + cm[j][i]


rows = []
for f in FEATS:
    rows.append(f"<tr>{feat(f)}<td>{pair(f, 1, 2)}</td><td>{pair(f, 3, 4)}</td><td>{sum(b5[f]['five']['confusion'][0][1:])}</td></tr>")
CMsum = table(["特徵", "DoS ↔ Fuzzy 互相錯", "gear ↔ RPM 互相錯", "正常被判成攻擊"], rows, "narrow")

# 表 3：B→A
rows = []
for f in FEATS:
    bb, aa = b5[f]["binary"], a[f]["binary"]
    d = bb["f1"] - aa["f1"]
    rows.append(
        f"<tr>{feat(f)}<td>{bb['f1']:.4f}</td><td>{aa['f1']:.4f}</td><td class=\"delta\">{d:+.4f}</td>"
        f"<td>{bb['false_positives']}</td><td>{bb['false_negatives']}</td><td>{bb['auroc']:.4f}</td></tr>"
    )
T3 = table(["特徵", "五類合併成二分類 F1", "直接訓練二分類 F1", "差", "誤報數", "漏報數", "AUROC"], rows)

# 表 4：X1
rows = []
for f in FEATS:
    xs = [X[f"{f}-{k}"] for k in ATT]
    tds = ""
    for k, x in zip(ATT, xs):
        v = x["held_out_detection"]
        flag = '<span class="crit">▼ 幾乎抓不到</span>' if v < 0.5 else ""
        tds += heat(v, f"{pct(v)}<small>AUROC {x['auroc_normal_vs_held']:.3f}</small>{flag}", f"{f} 沒看過 {ATT_NAME[k]}：抓到 {pct(v)}")
    seen = sum(x["seen_detection"] for x in xs) / 4
    fpr = sum(x["false_positive_rate"] for x in xs) / 4
    rows.append(f"<tr>{feat(f)}{tds}<td>{pct(seen)}</td><td>{pct(fpr)}</td></tr>")
T4 = table(["特徵", "沒看過 DoS", "沒看過 Fuzzy", "沒看過 gear", "沒看過 RPM", "看過的攻擊（平均）", "誤報率（平均）"], rows, "x1")
rows = []
for f in FEATS:
    for k in ATT:
        x = X[f"{f}-{k}"]
        rows.append(
            f"<tr>{feat(f)}<td>{ATT_NAME[k]}</td><td>{x['C']:g}</td><td>{max(x['cv'].values()):.3f}</td>"
            f"<td><strong>{pct(x['held_out_detection'])}</strong></td><td>{x['auroc_normal_vs_held']:.3f}</td>"
            f"<td>{pct(x['seen_detection'])}</td><td>{pct(x['false_positive_rate'])}</td><td>{x['fit_s']:.0f} 秒</td></tr>"
        )
T4b = table(["特徵", "拿掉的攻擊", "C", "交叉驗證 F1", "那種攻擊抓到", "AUROC（正常 vs 那種）", "看過的攻擊抓到", "誤報率", "訓練時間"], rows)

# 表 5：挑 C
CS = ["0.001", "0.01", "0.1", "1.0", "10.0", "100.0"]
rows = []
for task in ["A", "B"]:
    for f in FEATS:
        x = M[f"{task}-{f}"]
        lo, hi = min(x["cv"].values()), max(x["cv"].values())
        tds = ""
        for c in CS:
            v = x["cv"][c]
            mark = " picked" if float(c) == x["C"] else ""
            tds += heat((v - lo) / (hi - lo) if hi > lo else 1, f"{v:.3f}", f"{task}-{f} C={float(c):g}：{v:.4f}", mark)
        rows.append(f'<tr><td class="task">{"二分類" if task == "A" else "五類"}</td>{feat(f)}{tds}</tr>')
T5 = table(["任務", "特徵"] + [f"C={float(c):g}" for c in CS], rows, "cgrid")

fit_total = (sum(x["fit_s"] for x in M.values()) + sum(x["fit_s"] for x in X.values())) / 60

V = {
    "T1": T1, "T1b": T1b, "T2": T2, "T2b": T2b, "CM": CM, "CMsum": CMsum, "T3": T3, "T4": T4, "T4b": T4b, "T5": T5,
    "FIT": f"{fit_total:.1f}",
    "F0_FPR_S": f"{STRIDE_S / a['F0']['binary']['false_positive_rate']:.0f}",
    "F2_FPR_S": f"{STRIDE_S / a['F2']['binary']['false_positive_rate']:.0f}",
}
html = TEMPLATE.read_text(encoding="utf-8")
for k, v in V.items():
    html = html.replace("{{" + k + "}}", v)
assert "{{" not in html, html[html.index("{{") : html.index("{{") + 40]
open(sys.argv[2], "w", encoding="utf-8").write(html)
print("ok", len(html))
