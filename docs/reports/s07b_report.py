"""把 S7、S7b 的結果檔做成 S7b 結果網頁（數字從結果檔算，說明文字在 s07b-template.html）。

用法（在 repo 根目錄，只用標準函式庫）：
    python docs/reports/s07b_report.py results/s07-results.json results/s07b-results.json \\
        docs/reports/s07b-results.html
"""

import json
import sys
from pathlib import Path

TEMPLATE = Path(__file__).with_name("s07b-template.html")
s07 = json.load(open(sys.argv[1], encoding="utf-8"))
r = json.load(open(sys.argv[2], encoding="utf-8"))
ATT = ["dos", "fuzzy", "gear", "rpm"]
ATT_NAME = {"dos": "DoS", "fuzzy": "Fuzzy", "gear": "gear", "rpm": "RPM"}
FEAT = {
    "F0": "只用訊息數",
    "F1": "MOMENT 通道平均，整個窗口",
    "F2": "MOMENT 通道平均",
    "F3": "F2＋訊息數",
    "F4": "MOMENT 每個通道分開",
    "F5": "F4＋訊息數",
}
LABEL = {"sup": "公開資料的攻擊標籤", "ano": "只用正常資料"}


def pct(v, d=1):
    return "—" if v is None else f"{100 * v:.1f}%"


def num(v, d=3):
    return "—" if v is None else f"{v:.{d}f}"


def heat(v, text, tip="", extra=""):
    if v is None:
        return f'<td class="na{extra}">—</td>'
    v = max(0.0, min(1.0, v))
    t = f' title="{tip}"' if tip else ""
    return f'<td class="heat{extra}" style="--v:{v:.3f}"{t}>{text}</td>'


def table(head, rows, cls=""):
    h = "".join(f'<th scope="col">{x}</th>' for x in head)
    body = "".join(rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


def g(stage, key):
    return r.get(stage, {}).get(key)


# 每種做法一列：kind="sup" 用攻擊標籤訓練（A、B、X1），kind="ano" 只用正常資料（每種攻擊都沒看過）
methods = []


def sup(group, name, a, b, x1, note=""):
    methods.append({"kind": "sup", "group": group, "name": name, "a": a, "b": b, "x1": x1, "note": note})


def ano(group, name, res, note=""):
    methods.append({"kind": "ano", "group": group, "name": name, "res": res, "note": note})


for f in ("F0", "F2", "F3", "F4"):
    x1 = {h: s07["x1"].get(f"{f}-{h}") for h in ATT}
    sup("S7 線性探測", f"{f} {FEAT[f]}", s07["main"][f"A-{f}"], s07["main"][f"B-{f}"], x1)
for f in ("F0", "F2", "F3", "F4"):
    x1 = {h: g("t1", f"{f}-x1-{h}") for h in ATT}
    sup("T1 MLP 分類頭", f"{f} {FEAT[f]}", g("t1", f"{f}-A"), g("t1", f"{f}-B"), x1)
sup(
    "T2 通道共用分類頭",
    "F4 每個通道分開",
    g("t2", "F4-A"),
    g("t2", "F4-B"),
    {h: g("t2", f"F4-x1-{h}") for h in ATT},
)
T3_NAMES = {
    "F0-gauss": "只用訊息數，整個窗口一個高斯模型",
    "F0-channel-gauss": "只用訊息數，每個通道各自一個模型",
    "F2-gauss": "MOMENT 通道平均，高斯模型",
    "F2-knn": "MOMENT 通道平均，kNN",
    "F4-channel-gauss": "MOMENT 每個通道，各自高斯模型",
    "F4-channel-knn": "MOMENT 每個通道，各自 kNN",
}
for k, name in T3_NAMES.items():
    ano("T3 異常偵測", name, g("t3", k))
T4_NAMES = {
    "full-mean": "整段重建，通道平均",
    "full-channel-max": "整段重建，最不正常的通道",
    "tail-mean": "遮住最後 64 格再補，通道平均",
    "tail-channel-max": "遮住最後 64 格再補，最不正常的通道",
}
for k, name in T4_NAMES.items():
    ano("T4 MOMENT 零樣本重建", name, g("t4", k))
for f in ("F2", "F4"):
    x1 = {h: g("t5", f"x1-{f}-{h}") for h in ATT}
    sup("T5 自監督適應後探測", f"{f} {FEAT[f]}", g("t5", f"A-{f}"), g("t5", f"B-{f}"), x1)
for k, name in T3_NAMES.items():
    if not k.startswith("F0"):
        ano("T5 自監督適應後異常偵測", name, g("t5", f"anomaly-{k}"))
for stage, group in (("t6", "T6 LoRA 監督微調"), ("t7", "T7 全參數微調")):
    sup(group, "通道平均池化", g(stage, "A"), g(stage, "B"), {h: g(stage, f"x1-{h}") for h in ATT})
for size in ("small", "base"):
    for f in ("F2", "F4"):
        x1 = {h: g("t8", f"{size}-x1-{f}-{h}") for h in ATT}
        a, b = g("t8", f"{size}-A-{f}"), g("t8", f"{size}-B-{f}")
        sup(f"T8 MOMENT-{size}", f"{f} {FEAT[f]}", a, b, x1)
for name in ("chronos-bolt-base", "chronos-2"):
    for f in ("F2", "F4"):
        x1 = {h: g("t9", f"{name}-x1-{f}-{h}") for h in ATT}
        a, b = g("t9", f"{name}-A-{f}"), g("t9", f"{name}-B-{f}")
        sup(f"T9 {name}", f"{f}（排法同 MOMENT）", a, b, x1)
    for k in ("F2-knn", "F4-channel-knn"):
        ano(f"T9 {name} 異常偵測", T3_NAMES[k], g("t9", f"{name}-anomaly-{k}"))


def row_values(m):
    """回傳 (二分類 F1, 誤報率, 五類 macro F1, {攻擊: 沒看過時抓到}, X1 平均誤報率)。"""
    if m["kind"] == "ano":
        x = m["res"]
        if not x:
            return None, None, None, {h: None for h in ATT}, None
        det = x["detection_by_attack"]
        return x["f1"], x["false_positive_rate"], None, det, x["false_positive_rate"]
    a, b, x1 = m["a"], m["b"], m["x1"]
    f1 = a["binary"]["f1"] if a else None
    fpr = a["binary"]["false_positive_rate"] if a else None
    mf1 = b["five"]["macro_f1"] if b else None
    det = {h: (x1[h]["held_out_detection"] if x1[h] else None) for h in ATT}
    fprs = [x1[h]["false_positive_rate"] for h in ATT if x1[h]]
    return f1, fpr, mf1, det, (sum(fprs) / len(fprs) if fprs else None)


rows = []
prev = None
for m in methods:
    f1, fpr, mf1, det, xfpr = row_values(m)
    if f1 is None and mf1 is None and all(v is None for v in det.values()):
        continue  # 沒跑出結果的做法不列
    grp = m["group"] if m["group"] != prev else ""
    prev = m["group"]
    kind = '<span class="chip ano">無攻擊標籤</span>' if m["kind"] == "ano" else ""
    cells = "".join(
        heat(det[h], pct(det[h]), f"{m['group']} {m['name']}：沒看過 {ATT_NAME[h]} 抓到 {pct(det[h])}")
        for h in ATT
    )
    sep = " sep" if grp else ""
    rows.append(
        f'<tr class="{sep.strip()}"><td class="grp">{grp}</td><th scope="row">{m["name"]}{kind}</th>'
        f"{heat(f1 and (f1 - 0.95) / 0.05, num(f1, 4))}<td>{pct(fpr)}</td>"
        f"{heat(mf1 and (mf1 - 0.5) / 0.5, num(mf1))}{cells}<td>{pct(xfpr)}</td></tr>"
    )
MAIN = table(
    ["做法", "特徵／設定", "二分類 F1", "誤報率", "五類 macro F1"]
    + [f"沒看過 {ATT_NAME[h]}" for h in ATT]
    + ["沒看過時的誤報率"],
    rows,
    "main",
)

# T0：公開資料上的 X1 交叉驗證
rows = []
for f in FEAT:
    xs = [g("t0", f"{f}-{h}") for h in ATT]
    if not all(xs):
        continue
    cells = "".join(heat(x["held_out_detection"], pct(x["held_out_detection"])) for x in xs)
    fpr = sum(x["false_positive_rate"] for x in xs) / 4
    spoof = (xs[2]["held_out_detection"] + xs[3]["held_out_detection"]) / 2
    rows.append(f'<tr><th scope="row"><span class="code">{f}</span> {FEAT[f]}</th>{cells}<td>{pct(spoof)}</td><td>{pct(fpr)}</td></tr>')
T0 = table(["特徵"] + [f"沒看過 {ATT_NAME[h]}" for h in ATT] + ["gear、RPM 平均", "誤報率（平均）"], rows, "narrow")

# 異常偵測的細節：AUROC
rows = []
for m in methods:
    if m["kind"] != "ano" or not m["res"]:
        continue
    x = m["res"]
    au = "".join(f"<td>{x['auroc_by_attack'][h]:.3f}</td>" for h in ATT)
    rows.append(
        f'<tr><td class="grp">{m["group"]}</td><th scope="row">{m["name"]}</th><td>{x["auroc"]:.4f}</td>{au}'
        f"<td>{x['false_positives']}</td><td>{x['fit_s'] if 'fit_s' in x else '—'}</td></tr>"
    )
ANO = table(["做法", "設定", "AUROC（全部）"] + [f"AUROC {ATT_NAME[h]}" for h in ATT] + ["誤報數", "秒"], rows)

# 微調的細節
rows = []
for stage, name in (("t6", "LoRA"), ("t7", "全參數")):
    for key in ["A", "B"] + [f"x1-{h}" for h in ATT]:
        x = g(stage, key)
        if not x:
            continue
        c = x["chosen"]
        hist = "、".join(f"{h['val']:.3f}" for h in x["cv"]["history"])
        label = {"A": "二分類", "B": "五類"}.get(key, f"二分類，拿掉 {ATT_NAME.get(key[3:], key)}")
        rows.append(
            f'<tr><td class="grp">{name}</td><th scope="row">{label}</th><td>{c["batch"]}</td>'
            f"<td>{c['train_windows']:,}</td><td>{hist}</td><td>{c['epoch']}</td>"
            f"<td>{x['cv']['peak_gib']:.1f}</td><td>{x['fit_s'] / 60:.0f}</td></tr>"
        )
FT = table(["微調", "任務", "批次", "訓練窗口數", "每輪驗證分數", "挑中第幾輪", "顯存峰值 GiB", "分鐘"], rows)

ssl = g("t5", "ssl")
SSL = ""
if ssl:
    cells = "".join(
        f"<tr><th scope=\"row\">第 {h['epoch']} 輪</th><td>{h.get('loss', '—')}</td><td>{h['val']}</td></tr>"
        for h in ssl["history"]
    )
    SSL = table(["", "訓練 loss", "驗證的重建誤差"], [cells], "narrow")

def unseen(key):
    x = g("t9", key)
    return pct(x["held_out_detection"]) if x else "—"


T9_LINE = (
    "換成另一個基礎模型家族也一樣：Chronos-2 的通道平均特徵抓到沒看過的 gear "
    f"{unseen('chronos-2-x1-F2-gear')}、RPM {unseen('chronos-2-x1-F2-rpm')}；Chronos-Bolt-base 是 "
    f"{unseen('chronos-bolt-base-x1-F2-gear')}、{unseen('chronos-bolt-base-x1-F2-rpm')}。"
    "推廣能力是時間序列基礎模型共有的特性，不是 MOMENT 獨有。"
)

html = TEMPLATE.read_text(encoding="utf-8")
parts = {"MAIN": MAIN, "T0": T0, "ANO": ANO, "FT": FT, "SSL": SSL, "T9_LINE": T9_LINE}
for k, v in parts.items():
    html = html.replace("{{" + k + "}}", v)
assert "{{" not in html, html[html.index("{{") : html.index("{{") + 40]
open(sys.argv[3], "w", encoding="utf-8", newline="\n").write(html)
print("ok", len(html))
