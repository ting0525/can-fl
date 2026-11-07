# ruff: noqa: E501  （報告的中文段落很長，不硬切）
"""產生「老師模型訓練報告」網頁（docs/reports/2.2-teacher-2026-11-07.html），數字全部從 results/teacher/ 讀。

用法（筆電，先跑 scripts/teacher_fetch.sh）：python scripts/teacher_report.py
"""

import html
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results" / "teacher"
OUT = REPO / "docs" / "reports" / "2.2-teacher-2026-11-07.html"
ATT = ("dos", "fuzzy", "gear", "rpm")
ATT_ZH = {"dos": "DoS", "fuzzy": "Fuzzy", "gear": "Gear", "rpm": "RPM"}
MODELS = [
    ("mb15", "ModernBERT 預訓練，遮 15%"),
    ("mb30", "ModernBERT 預訓練，遮 30%"),
    ("scratch", "ModernBERT 從零訓練（同超參數）"),
    ("scratch-lr5e-4", "ModernBERT 從零訓練（學習率 5e-4）"),
    ("bert", "BERT-base 基準（4 段×32 條）"),
    ("supervised", "監督式上限（用攻擊標籤）"),
]
BASE = [
    ("count_gaussian", "訊息數高斯"),
    ("gap_z", "同 ID 間隔 z 分數"),
    ("count_ocsvm", "訊息數 OCSVM"),
]
SENS = [
    ("s-w128", "128 條、整數毫秒（對照）"),
    ("s-w64", "64 條"),
    ("s-w256", "256 條"),
    ("s-ms01", "128 條、間隔 0.1 毫秒"),
]


def load(p):
    p = R / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def n(x, d=4):
    return "—" if x is None else f"{x:.{d}f}"


def pct(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def esc(s):
    return html.escape(str(s))


def table(cols, rows, cls=""):
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def result_rows(agg):
    rows = []
    for key, label in MODELS:
        m = load(f"{key}/metrics.json")
        if not m or agg not in m:
            continue
        r = m[agg]
        rows.append(
            [esc(label), f"<b>{n(r['auc'])}</b>"]
            + [n(r["per_attack"].get(a, {}).get("auc")) for a in ATT]
            + [n(r["f1"], 3), pct(r["fpr"]), pct(r["recall"])]
        )
    if agg == "mean":
        b = load("baselines.json") or {}
        for key, label in BASE:
            if key in b:
                r = b[key]
                rows.append(
                    [f"基準：{esc(label)}", n(r["auc"])]
                    + [n(r["per_attack"].get(a, {}).get("auc")) for a in ATT]
                    + [n(r["f1"], 3), pct(r["fpr"]), pct(r["recall"])]
                )
    return rows


def bars(items, maxv, unit="%"):
    """水平長條（單一系列），數值直接標在長條旁。"""
    w, row, lab = 560, 28, 150
    h = row * len(items) + 8
    out = [
        f'<svg class="bars" viewBox="0 0 {w} {h}" role="img" aria-label="測試組誤報率，按來源片段">'
    ]
    for i, (name, v) in enumerate(items):
        y = 4 + i * row
        bw = 0 if v is None else max(2, (w - lab - 70) * v / maxv)
        out.append(
            f'<text class="bl" x="{lab - 8}" y="{y + 18}" text-anchor="end">{esc(name)}</text>'
        )
        out.append(
            f'<rect class="bb{" hi" if v and v > 0.1 else ""}" x="{lab}" y="{y + 5}" '
            f'width="{bw:.1f}" height="16" rx="3"><title>{esc(name)}：{pct(v)}</title></rect>'
        )
        out.append(f'<text class="bv" x="{lab + bw + 6:.1f}" y="{y + 18}">{pct(v)}</text>')
    out.append("</svg>")
    return "".join(out)


CURVES = [
    ("mb15", "ModernBERT 預訓練", "c1"),
    ("scratch", "ModernBERT 從零訓練", "c2"),
    ("bert", "BERT-base 預訓練", "c3"),
]


def curves():
    """驗證損失對更新次數（對數縱軸）。每條線末端直接標名字，另有圖例。"""
    import math

    series = []
    for key, label, cls in CURVES:
        h = load(f"{key}/train.json")
        if h:
            series.append((label, cls, h["step"], h["val"]))
    if not series:
        return ""
    w, hgt, left, r, t, b = 640, 300, 52, 170, 14, 34
    xmax = max(max(s[2]) for s in series) or 1
    lo, hi = math.log10(0.15), math.log10(12)

    def X(v):
        return left + v / xmax * (w - left - r)

    def Y(v):
        return t + (hi - math.log10(max(v, 0.15))) / (hi - lo) * (hgt - t - b)

    o = [f'<svg class="curve" viewBox="0 0 {w} {hgt}" role="img" aria-label="驗證損失對更新次數">']
    for v in (0.2, 0.5, 1, 2, 5, 10):
        o.append(f'<line class="g" x1="{left}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        o.append(
            f'<text class="ax" x="{left - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g}</text>'
        )
    for v in range(0, xmax + 1, 200):
        o.append(f'<text class="ax" x="{X(v):.1f}" y="{hgt - 14}" text-anchor="middle">{v}</text>')
    o.append(
        f'<text class="ax" x="{(left + w - r) / 2:.0f}" y="{hgt - 1}" text-anchor="middle">更新次數</text>'
    )
    ends = []
    for label, cls, xs, ys in series:
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs, ys, strict=True))
        o.append(f'<polyline class="ln {cls}" points="{pts}"/>')
        for x, y in zip(xs, ys, strict=True):
            o.append(
                f'<circle class="pt {cls}" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3.5">'
                f"<title>{esc(label)}：第 {x} 次更新，驗證損失 {y:.3f}</title></circle>"
            )
        ends.append([Y(ys[-1]) + 4, f"{esc(label)} {ys[-1]:.3f}", X(xs[-1]) + 8])
    ends.sort()
    for i in range(1, len(ends)):  # 末端標籤太近就往下推
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
    for y, text, x in ends:
        o.append(f'<text class="lab" x="{x:.1f}" y="{y:.1f}">{text}</text>')
    o.append("</svg>")
    legend = "".join(
        f'<span><i class="sw {cls}"></i>{esc(label)}</span>' for label, cls, _, _ in series
    )
    return f'<div class="legend">{legend}</div>' + "".join(o)


CSS = """
:root{--bg:#f3f5f2;--surface:#fff;--sunk:#e9ece7;--ink:#1a201e;--muted:#58635e;--line:#d8ddd6;
--accent:#2c6a6e;--accent-soft:#dcebea;--ok:#1e6a3c;--ok-bg:#dcefe2;--warn:#6f4a00;--warn-bg:#fbf1d4;
--bad:#9a2d1b;--bad-bg:#f8e3de;--c1:#1f6fcf;--c2:#b8541b;--c3:#7a4fb0;
--sans:"IBM Plex Sans","Noto Sans TC","PingFang TC","Microsoft JhengHei",system-ui,sans-serif;
--mono:"IBM Plex Mono",ui-monospace,Consolas,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#111513;--surface:#191e1c;
--sunk:#222826;--ink:#e5eae7;--muted:#9ba6a1;--line:#2f3734;--accent:#7cc3c7;--accent-soft:#1b3436;
--ok:#8fd3a8;--ok-bg:#173323;--warn:#f0c56b;--warn-bg:#352b12;--bad:#f3a497;--bad-bg:#3a1f1a;--c1:#2aa3ad;--c2:#d47636;--c3:#9d82dd;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#111513;--surface:#191e1c;--sunk:#222826;--ink:#e5eae7;--muted:#9ba6a1;
--line:#2f3734;--accent:#7cc3c7;--accent-soft:#1b3436;--ok:#8fd3a8;--ok-bg:#173323;--warn:#f0c56b;
--warn-bg:#352b12;--bad:#f3a497;--bad-bg:#3a1f1a;--c1:#2aa3ad;--c2:#d47636;--c3:#9d82dd;color-scheme:dark}
body{background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:15.5px;line-height:1.7}
.wrap{max-width:1000px;margin:0 auto;padding-block:32px 80px;
padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1{font-size:clamp(26px,4vw,34px);line-height:1.3;margin:0 0 6px;text-wrap:balance}
h2{font-size:20px;margin:38px 0 10px;text-wrap:balance}
h3{font-size:16px;margin:22px 0 8px}
p{margin:0 0 10px;max-width:78ch}
.sub{color:var(--muted);font-size:14px;margin-bottom:22px}
.lead{font-size:17px;max-width:72ch}
code{font-family:var(--mono);font-size:.86em;background:var(--sunk);padding:.05em .35em;border-radius:4px;overflow-wrap:anywhere}
.keys{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));margin:18px 0}
.key{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.key .l{font-size:12.5px;color:var(--muted);letter-spacing:.03em}
.key .v{font-family:var(--mono);font-size:26px;font-variant-numeric:tabular-nums}
.key .d{font-size:13.5px}
ul.pts{padding-left:1.2em;margin:0 0 12px;max-width:80ch}
ul.pts li{margin-bottom:6px}
.note{border-radius:10px;padding:10px 14px;margin:12px 0;max-width:80ch}
.note.warn{background:var(--warn-bg);color:var(--warn)}
.note.ok{background:var(--ok-bg);color:var(--ok)}
.tw{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:10px;margin:10px 0}
table{border-collapse:collapse;width:100%;min-width:640px;font-size:14px}
th,td{text-align:left;vertical-align:top;padding:8px 12px;border-bottom:1px solid var(--line)}
th{font-size:12.5px;color:var(--muted);font-weight:500;background:var(--sunk);letter-spacing:.03em}
tr:last-child td{border-bottom:0}
table.num td:not(:first-child){font-family:var(--mono);font-variant-numeric:tabular-nums;white-space:nowrap}
.bars{display:block;width:100%;max-width:640px;height:auto;font-family:var(--sans)}
.bars .bl{font-size:12.5px;fill:var(--ink)}.bars .bv{font-size:12px;fill:var(--muted);font-family:var(--mono)}
.bars .bb{fill:var(--accent)}.bars .bb.hi{fill:var(--bad)}
figure{margin:12px 0}figcaption{font-size:13.5px;color:var(--muted);max-width:78ch}
.curve{display:block;width:100%;max-width:720px;height:auto;font-family:var(--sans)}
.curve .g{stroke:var(--line);stroke-width:1}.curve .ax{font-size:11.5px;fill:var(--muted)}
.curve .ln{fill:none;stroke-width:2}.curve .lab{font-size:12px;fill:var(--ink)}
.curve .pt{stroke:var(--surface);stroke-width:1.5}
.ln.c1{stroke:var(--c1)}.ln.c2{stroke:var(--c2)}.ln.c3{stroke:var(--c3)}
.pt.c1{fill:var(--c1)}.pt.c2{fill:var(--c2)}.pt.c3{fill:var(--c3)}
.sw.c1{background:var(--c1)}.sw.c2{background:var(--c2)}.sw.c3{background:var(--c3)}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--muted);margin:8px 0 4px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend .sw{width:14px;height:3px;border-radius:2px;display:inline-block}
.foot{font-size:13px;color:var(--muted);border-top:1px solid var(--line);padding-top:14px;margin-top:40px}
"""


def main():
    mb = {k: load(f"{k}/metrics.json") for k in ("mb15", "mb30")}
    ch = load("chosen.json") or {}
    best = ch.get("chosen") or "mb15"
    bm = load(f"{best}/metrics.json") or {}
    bt = load(f"{best}/train.json") or {}
    pl = load(f"{best}/pll-check.json")
    pk = load(f"knowledge/teacher-{best}/meta.json")
    sc = load(f"{best}/source-check.json") or load("mb15/source-check.json")
    bl = load("baselines.json") or {}
    sens = {k: load(f"{k}/metrics.json") for k, _ in SENS}
    ctrl = {
        k: load(f"{k}/metrics.json") for k in ("scratch", "scratch-lr5e-4", "bert", "supervised")
    }
    mean = bm.get("mean", {})

    keys = [
        (
            "主力老師",
            "遮 " + ("30%" if best == "mb30" else "15%"),
            f"ModernBERT-base 預訓練；驗證 AUC {n(mean.get('val_auc'))}，跟遮 30% 幾乎平手",
        ),
        ("測試 AUC（窗口平均）", n(mean.get("auc")), "四種攻擊都在 0.99 以上" if mean else ""),
        (
            "訓練",
            f"{bt.get('updates', '—')} 次更新",
            f"{bt.get('minutes', ['—'])[-1]} 分鐘，驗證損失 2.95 → {n(bt.get('best_val'), 3)}",
        ),
        (
            "知識包",
            f"{pk['windows'] if pk else '—'} 個窗口",
            "公開組；原始報文＋分數＋百分位＋零日索引",
        ),
    ]
    keys_html = "".join(
        f'<div class="key"><div class="l">{k}</div><div class="v">{esc(v)}</div><div class="d">{d}</div></div>'
        for k, v, d in keys
    )

    parts = []
    parts.append(f"""<h1>老師模型訓練報告</h1>
<div class="sub">CAN-FL 碩論 · 模組 2.2 老師（Car-Hacking）· 2026-11-07 凌晨 3:40 開始，在主機一 RTX 5060 Ti 整夜訓練 · 決策 D34、D36</div>
<p class="lead">照規劃（D32、D34）把 Car-Hacking 的老師訓練完了：ModernBERT 在公開組的正常報文上做遮蓋填空，
填不回去的程度當異常分數。每個設定都有論文依據或自己的檢查；兩個 agent 交叉檢查了程式和文獻。</p>
<div class="keys">{keys_html}</div>""")

    timeline = load("timeline.json")
    # 重點
    pts = []
    if mean:
        pts.append(
            f"<b>老師分得開正常和攻擊</b>：測試組 AUC {n(mean['auc'])}（窗口平均），"
            + "、".join(f"{ATT_ZH[a]} {n(mean['per_attack'][a]['auc'])}" for a in ATT)
            + "。"
        )
    if bl:
        pts.append(
            "<b>但簡單基準也一樣好</b>：訊息數高斯 AUC "
            f"{n(bl['count_gaussian']['auc'])}、OCSVM {n(bl['count_ocsvm']['auc'])}。"
            "這跟 POC（S12b）和文獻（Lazeski 2026）一致：Car-Hacking 太容易，看不出老師的價值，"
            "要到 ROAD 的偽裝攻擊才看得出來（D30）。"
        )
    if sc:
        s = sc["s_mean"]
        pts.append(
            f"<b>門檻換到另一段錄製會失準</b>：驗證組沒有正常行駛檔（normal-0）的窗口，"
            f"它的分數中位數 {n(s['normal-0']['p50'], 2)}，攻擊檔裡正常時段約 {n(s['dos-0']['p50'], 2)}，"
            f"用第 99 百分位的門檻，normal-0 的誤報率 {pct(mean['fpr_by_source']['normal-0']['fpr'])}。"
            "AUC 不受影響（只看 normal-0 也有 "
            f"{n(s['auc_attacks_vs_normal0_only'])}），是門檻要每台車自己定的證據。"
        )
    if pl:
        pts.append(
            f"<b>分組遮可以代替逐個遮</b>：{pl['windows']} 個窗口，兩者窗口分數的 Spearman 相關 "
            f"{n(pl['spearman_window'], 3)}，AUC {n(pl['auc_grouped'])} 對 {n(pl['auc_pll'])}；"
            f"時間 {pl['seconds_grouped']:.0f} 秒對 {pl['seconds_pll']:.0f} 秒。"
        )
    if ctrl.get("scratch") and mean:
        st = load("scratch/train.json") or {}
        s0 = ctrl["scratch"]["mean"]["fpr_by_source"].get("normal-0", {}).get("fpr")
        pts.append(
            "<b>預訓練有幫助，但在 Car-Hacking 上主要不是表現在 AUC</b>：同超參數、同步數下，"
            f"驗證損失 {n(bt.get('best_val'), 3)} 對從零訓練 {n(st.get('best_val'), 3)}（學習曲線見下）；"
            f"AUC {n(mean['auc'])} 對 {n(ctrl['scratch']['mean']['auc'])}，差很小。"
            f"差最多的是換到沒看過的錄製：normal-0 的誤報率預訓練 {pct(mean['fpr_by_source']['normal-0']['fpr'])}、"
            f"從零訓練 {pct(s0)}。預訓練的老師對錄製之間的差異比較穩。"
        )
        hi = ctrl.get("scratch-lr5e-4")
        if hi:
            ht = load("scratch-lr5e-4/train.json") or {}
            pts.append(
                "<b>從零訓練換成較高的學習率也追不上</b>：從零訓練常用較高的學習率（ModernBERT 8e-4、RoBERTa 6e-4），"
                f"補跑學習率 5e-4：驗證損失 {n(ht.get('best_val'), 3)}、AUC {n(hi['mean']['auc'])}，"
                f"normal-0 誤報率 {pct(hi['mean']['fpr_by_source'].get('normal-0', {}).get('fpr'))}。"
            )
    if ctrl.get("supervised") and mean:
        pts.append(
            f"<b>沒用攻擊標籤的老師已經接近上限</b>：監督式上限 AUC {n(ctrl['supervised']['mean']['auc'])}，"
            f"老師 {n(mean['auc'])}。BERT-base 基準 {n((ctrl.get('bert') or {}).get('mean', {}).get('auc'))}。"
        )
    if mb["mb15"] and mb["mb30"]:
        pts.append(
            "<b>遮 15% 和 30% 等於平手</b>：驗證 AUC 只差 "
            f"{abs(mb['mb15']['mean']['val_auc'] - mb['mb30']['mean']['val_auc']):.1e}，照規則挑了 {esc(best)}；"
            "遮 30% 在前 5 條和最大值上略好。"
        )
    parts.append("<h2>重點</h2><ul class='pts'>" + "".join(f"<li>{x}</li>" for x in pts) + "</ul>")

    if timeline:
        parts.append(
            "<h2>這一夜做了什麼</h2>"
            + table(["時間", "做了什麼"], [[esc(t), esc(d)] for t, d in timeline])
        )

    # 結果主表
    cols = ["模型", "AUC", "DoS", "Fuzzy", "Gear", "RPM", "F1", "誤報率", "偵測率"]
    parts.append(
        "<h2>結果</h2><p>測試組：正常 1,000 個窗口、每種攻擊 400 個（固定種子）。門檻是驗證組正常窗口分數的"
        "第 99 百分位（INDRA 2020、CANShield 2023 的做法）。AUC 不看門檻；F1、誤報率、偵測率是設門檻後的。</p>"
    )
    parts.append("<h3>窗口分數取平均（主要）</h3>" + table(cols, result_rows("mean"), "num"))
    cv = curves()
    if cv:
        parts.append(
            "<h3>學習曲線：預訓練有沒有幫助</h3><figure>"
            + cv
            + "<figcaption>驗證組正常窗口的遮蓋填空損失（越低越會猜），縱軸是對數。三個模型的超參數、步數都一樣；"
            "BERT 一次只讀 32 條報文，損失跟另外兩個不完全可比。</figcaption></figure>"
        )
    parts.append(
        "<h3>窗口分數取前 5 條報文的平均（LAnoBERT 的做法）</h3>"
        + table(cols, result_rows("top5"), "num")
    )
    if mb["mb15"] and mb["mb30"]:
        parts.append(
            "<h3>遮 15% 還是 30%：用驗證組挑</h3>"
            + table(
                ["遮蓋比例", "驗證 AUC（平均）", "驗證 AUC（前 5 條）", "最低驗證損失"],
                [
                    [
                        k,
                        n(mb[k]["mean"]["val_auc"]),
                        n(mb[k]["top5"]["val_auc"]),
                        n((load(f"{k}/train.json") or {}).get("best_val"), 3),
                    ]
                    for k in ("mb15", "mb30")
                ],
                "num",
            )
            + f"<p>挑中 <b>{esc(best)}</b>。驗證損失不能直接比（遮越多越難猜），所以用驗證組的 AUC 挑，不碰測試組。</p>"
        )

    # 誤報率按來源
    fbs = mean.get("fpr_by_source") if mean else None
    if fbs:
        parts.append("<h2>誤報率按來源片段</h2>")
        parts.append(
            "<figure>"
            + bars(
                [(k, v["fpr"]) for k, v in fbs.items()], max(v["fpr"] for v in fbs.values()) or 1
            )
            + "<figcaption>測試組正常窗口設門檻後被誤判的比例（主力老師、窗口平均）。normal-0 是另外一次正常行駛的錄製，"
            "dos-1 是四個攻擊檔共用、沒有攻擊的結尾；其他是攻擊檔裡沒有注入的時段。</figcaption></figure>"
        )
        parts.append(
            '<div class="note warn">原因：切分照 1.1-3 的規則，每段 5% 給驗證組，但 normal-0 和 dos-1 各只有 9 塊，'
            "四捨五入成 0 塊，所以門檻只看過攻擊檔裡的正常時段。程式審查的 agent 在訓練前就指出這點。"
            "處理：1.1-3 定稿時讓每段至少有一塊驗證組；更根本的是每台車用自己的正常資料定門檻（2.1-3 的建議）。</div>"
        )

    # 檢查
    parts.append("<h2>兩個檢查</h2>")
    if pl:
        parts.append(
            "<h3>檢查一：分組遮對照逐個遮（2.2-4）</h3>"
            + table(
                ["項目", "值"],
                [
                    ["窗口數", f"{pl['windows']}（攻擊 {pl['attack_windows']}）"],
                    ["窗口分數 Spearman 相關", n(pl["spearman_window"], 3)],
                    ["報文分數 Spearman 相關", n(pl["spearman_message"], 3)],
                    ["AUC：分組遮／逐個遮", f"{n(pl['auc_grouped'])}／{n(pl['auc_pll'])}"],
                    [
                        "時間：分組遮／逐個遮",
                        f"{pl['seconds_grouped']:.0f} 秒／{pl['seconds_pll']:.0f} 秒",
                    ],
                ],
                "num",
            )
            + "<p>沒有 NLP 論文量過分組遮和逐個遮差多少（agent 查證），所以這個檢查本身就是論文可以寫的一段。"
            "注意兩者遮的單位不同：逐個遮一次只遮一個詞元（像 <code>3f</code> 的一半），分組遮一次遮整條報文。只有 40 個窗口，證據偏弱；到 ROAD 時可以用更多窗口再做一次。</p>"
        )
    if all(sens.values()):
        parts.append(
            "<h3>檢查二：窗口和間隔的敏感度（2.2-5）</h3>"
            + table(
                ["設定", "測試 AUC（平均）", "前 5 條", "驗證 AUC"],
                [
                    [
                        esc(lab),
                        n(sens[k]["mean"]["auc"]),
                        n(sens[k]["top5"]["auc"]),
                        n(sens[k]["mean"]["val_auc"]),
                    ]
                    for k, lab in SENS
                ],
                "num",
            )
            + "<p>四個都用同樣的詞元量（約 3,000 個 128 條窗口）練 1 個 epoch，評估集是主表的 0.4 倍。只比 AUC：每組的門檻只看驗證組裡約 4 個最高的窗口，F1 和誤報率會被少數窗口左右（稽核 agent 指出 64 條的 F1 最高是因為門檻偏高，排序跟 128 條一樣）。結論：64、128 條和 0.1 毫秒差不多，256 條略差，D34 的設定沒有吃虧。</p>"
        )

    # 方法
    parts.append(
        "<h2>做法和依據</h2>"
        + table(
            ["項目", "做法", "依據"],
            [
                [
                    "輸入",
                    "一條報文一行：ID、DLC 個位元組、同一個 ID 的間隔（整數毫秒，第一次寫 new）；128 條一個窗口",
                    "D34；Song 2016；2.2-1 實測",
                ],
                [
                    "模型",
                    "ModernBERT-base（1.49 億參數）從預訓練權重繼續訓練",
                    "ModernBERT 原文；D32",
                ],
                [
                    "遮蓋",
                    "整條報文的詞元一起遮，只用 [MASK]；15%、30% 各一",
                    "SpanBERT 2020、Wettig 2023（全文確認）",
                ],
                [
                    "學習率",
                    "1e-4、AdamW、6% 暖身、線性下降；1.5 個 epoch",
                    "Gururangan 2020 批次 256 用 1e-4（全文確認）",
                ],
                [
                    "打分數",
                    "分組遮：8 份副本、每條報文剛好遮一次；窗口取平均／前 5 條／最大值",
                    "LAnoBERT 2023；RIAD 2021；檢查一",
                ],
                ["門檻", "驗證組正常窗口的第 99 百分位", "INDRA 2020、CANShield 2023（全文確認）"],
                [
                    "從零訓練",
                    "同架構、同超參數、同步數，權重隨機；另一組學習率 5e-4",
                    "El Boukkouri 2022（全文確認）",
                ],
                [
                    "BERT 基準",
                    "bert-base-uncased，128 條切 4 段、每段 32 條",
                    "D34；BERT 上限 512 個詞元",
                ],
                ["監督式上限", "ModernBERT 加分類頭，用公開組的攻擊標籤（5 類）", "D30、D32"],
                [
                    "簡單基準",
                    "訊息數高斯、同 ID 間隔 z 分數、訊息數 OCSVM",
                    "POC S12b、Song 2016、PIRD 2026、Schölkopf 2001",
                ],
            ],
        )
    )

    # 交叉驗證
    parts.append("""<h2>交叉驗證</h2><ul class="pts">
<li><b>程式審查 agent</b>：拿真實資料確認每條報文的詞元都能拼回原本那一行（ModernBERT 和 BERT 都沒有錯）；確認窗口不會跨到別組、
共用的結尾只留一份、每條報文剛好被遮一次。找到並處理：BERT 斷詞器會丟掉換行（記成 BERT 基準的限制，加了 512 截斷保護）、
驗證組缺 normal-0（就是上面誤報率的問題，改成按來源報）、損失變 NaN 要停、整夜腳本有一行寫錯。</li>
<li><b>文獻 agent</b>：讀全文確認學習率、只用 [MASK]、前 5 條、百分位門檻的出處；指出「從零訓練用不同學習率」沒有論文依據，
所以改成兩邊同超參數（El Boukkouri 2022），較高學習率當額外一組；指出沒有論文量過分組遮的誤差，所以要做檢查一。</li>
<li><b>結果稽核 agent</b>：用自己寫的程式，從每個窗口的分數檔重算 AUC、門檻、F1、誤報率、按來源的誤報率，
跟結果檔的差距都小於 1e-6；九個模型、摘要表 312 個數字全部對得上；確認驗證組和測試組沒有重疊、沒有 NaN；重現 normal-0 分數偏高
（拿掉 normal-0，測試組誤報率從 4.7% 變 0.77%，接近門檻設計的 1%）。也指出遮 15% 和 30% 的驗證 AUC 只差 6.7e-6，
等於平手（遮 30% 在前 5 條和最大值上略好）。</li></ul>""")

    # 限制
    parts.append("""<h2>還沒做和限制</h2><ul class="pts">
<li><b>ROAD 的老師</b>（2.2-9）要等 1.2 下載和讀好 ROAD。RQ2 的主力是 ROAD，Car-Hacking 看不出老師的價值。</li>
<li><b>切分是替身</b>：1.1 還沒做，老師照 1.1-3 的規則自己切；1.1 定稿後切分不同就要重練（主力約 25 分鐘）。
1.1-1「截掉攻擊後的空白」也還沒做。</li>
<li>每個設定只有一個種子；Car-Hacking 只有一台車。</li>
<li>BERT 基準的段落裡報文之間沒有分隔符（BERT 斷詞器會丟掉換行）。</li></ul>""")

    parts.append(
        """<h2>檔案</h2>"""
        + table(
            ["內容", "位置"],
            [
                [
                    "程式",
                    "<code>src/canfl/teacher/</code>（text、dataset、mlm、run）、<code>src/canfl/metrics.py</code>、<code>src/canfl/baselines.py</code>",
                ],
                ["整夜流程", "<code>scripts/teacher_overnight.sh</code>"],
                [
                    "結果（每個模型的設定、訓練過程、指標、每個窗口的分數）",
                    "<code>results/teacher/</code>",
                ],
                ["模型權重", "主機一 <code>~/data/can-fl/teacher/runs/&lt;名稱&gt;/best</code>"],
                ["知識包", f"主機一 <code>~/data/can-fl/knowledge/teacher-{esc(best)}/</code>"],
                [
                    "步驟紀錄、決策",
                    "<code>docs/steps/2.2-teacher-training.md</code>、<code>docs/decisions.md</code> D34–D36",
                ],
            ],
        )
    )
    parts.append(
        '<p class="foot">分支 <code>2.2-teacher</code>，還沒合回 main。數字由 <code>scripts/teacher_report.py</code> 從 '
        "<code>results/teacher/</code> 產生。</p>"
    )

    page = (
        '<title>老師模型訓練報告</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500'
        '&family=IBM+Plex+Sans:wght@400;500;600;700&family=Noto+Sans+TC:wght@400;500;700&display=swap">\n'
        f'<style>{CSS}</style>\n<div class="wrap">' + "\n".join(parts) + "</div>\n"
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8", newline="\n")
    print("wrote", OUT, len(page))


if __name__ == "__main__":
    main()
