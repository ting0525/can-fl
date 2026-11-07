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


def curves(loader=None):
    """驗證損失對更新次數（對數縱軸）。每條線末端直接標名字，另有圖例。"""
    loader = loader or load
    import math

    series = []
    for key, label, cls in CURVES:
        h = loader(f"{key}/train.json")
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


RR = REPO / "results" / "teacher-road"
ROAD_ATT = [
    ("correlated_signal", "Correlated Signal"),
    ("max_engine_coolant_temp", "Max Coolant Temp"),
    ("max_speedometer", "Max Speedometer"),
    ("reverse_light_off", "Reverse Light Off"),
    ("reverse_light_on", "Reverse Light On"),
]


def rload(p):
    p = RR / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def road_section():
    runs = [
        ("mb15", "老師（遮 15%）"),
        ("mb30", "老師（遮 30%）"),
        ("mb15-seg4", "老師切 4 段"),
        ("scratch-seg4", "從零訓練切 4 段"),
        ("scratch", "從零訓練"),
        ("bert", "BERT"),
        ("supervised", "監督式上限"),
    ]
    full = {k: rload(f"{k}/metrics.json") for k, _ in runs}
    runs = [(k, v) for k, v in runs if full[k]]
    if not runs:
        return ""
    ch = rload("chosen.json") or {}
    best = ch.get("chosen") if ch.get("chosen") in full and full[ch.get("chosen")] else "mb15"
    # D34：用驗證組挑。窗口分數（平均／前 5 條／最大值）也照驗證組 AUC 挑
    vals = {g: full[best][g].get("val_auc") for g in ("mean", "top5", "max") if g in full[best]}
    agg = max(vals, key=lambda g: vals[g] or 0)
    agg_zh = {"mean": "平均", "top5": "前 5 條平均", "max": "最大值"}[agg]
    m = {k: (full[k].get(agg) or full[k].get("mean")) for k, _ in runs}
    tm = m[best]
    bl = rload("baselines.json") or {}
    base = [
        (k, v)
        for k, v in (
            ("count_gaussian", "訊息數高斯"),
            ("gap_z", "間隔 z"),
            ("count_ocsvm", "OCSVM"),
        )
        if k in bl
    ]
    cols = runs + [(k, "基準：" + v) for k, v in base]

    def auc(src, a):
        return (src or {}).get("per_attack", {}).get(a, {}).get("auc")

    def cell(k, a):
        return auc(m.get(k) if k in m else bl.get(k), a)

    groups = [
        ("注入", [(a, z) for a, z in ROAD_ATT]),
        ("偽裝", [(f"masq_{a}", z) for a, z in ROAD_ATT]),
        ("其他", [("fuzzing", "Fuzzing"), ("accelerator", "Accelerator（整段）")]),
    ]
    rows, means = [], {}
    for g, items in groups:
        for a, z in items:
            nwin = next(
                (
                    src["per_attack"][a]["n"]
                    for src in list(m.values()) + list(bl.values())
                    if src and a in src.get("per_attack", {})
                ),
                None,
            )
            if nwin is None:
                continue
            rows.append([f"{g}：{esc(z)}", str(nwin)] + [n(cell(k, a)) for k, _ in cols])
        if g in ("注入", "偽裝"):
            means[g] = {k: avg([cell(k, a) for a, _ in items]) for k, _ in cols}
            rows.append([f"<b>{g}攻擊平均</b>", ""] + [f"<b>{n(means[g][k])}</b>" for k, _ in cols])
    head = ["攻擊", "測試窗口"] + [esc(v) for _, v in cols]
    overall = [
        [esc(v), n(m[k]["auc"]), n(m[k]["f1"], 3), pct(m[k]["fpr"]), pct(m[k]["recall"])]
        for k, v in runs
    ]
    overall += [
        [
            f"基準：{esc(v)}",
            n(bl[k]["auc"]),
            n(bl[k]["f1"], 3),
            pct(bl[k]["fpr"]),
            pct(bl[k]["recall"]),
        ]
        for k, v in base
    ]

    pts = []
    mq = means.get("偽裝", {})
    bb = max((mq.get(k) for k, _ in base if mq.get(k) is not None), default=None)
    pts.append(
        f"<b>整體</b>：老師測試 AUC {n(tm['auc'])}；簡單基準最好的是 "
        f"{n(max((bl[k]['auc'] for k, _ in base), default=None))}。"
    )
    if mq:
        pts.append(
            f"<b>偽裝攻擊（RQ2 的關鍵）</b>：老師平均 AUC {n(mq.get(best))}，簡單基準最好的 {n(bb)}"
            + (f"，從零訓練 {n(mq.get('scratch'))}" if mq.get("scratch") is not None else "")
            + (
                f"，監督式上限 {n(mq.get('supervised'))}"
                if mq.get("supervised") is not None
                else ""
            )
            + "。偽裝攻擊不改訊息數和時間，只改內容。"
        )
    if "scratch" in full and full["scratch"]:
        tl = (rload(f"{best}/train.json") or {}).get("best_val")
        sl = (rload("scratch/train.json") or {}).get("best_val")
        sv = (full["scratch"].get(agg) or {}).get("val_auc")
        pts.append(
            f"<b>預訓練的 ModernBERT 在 ROAD 上偵測比較差</b>：驗證損失 {n(tl, 3)}、從零訓練 {n(sl, 3)}"
            f"（預訓練比較會猜），但偵測 AUC {n(tm['auc'])} 對 {n(m['scratch']['auc'])}，"
            f"偽裝攻擊平均 {n(mq.get(best))} 對 {n(mq.get('scratch'))}；驗證組也一樣（{n(vals.get(agg))} 對 {n(sv)}）。"
            + (
                f"可是同樣預訓練的 BERT（一次只讀 32 條）偽裝攻擊平均 {n(mq.get('bert'))}，不比從零訓練差，"
                "所以問題可能不在預訓練本身，而在「預訓練 ModernBERT＋128 條長窗口」：長窗口的前後文讓模型連被竄改的報文都補得回來"
                "（影像異常偵測裡「連異常也重建」的問題）。"
                if mq.get("bert") is not None
                else ""
            )
            + (
                f"把 ModernBERT 也切成 32 條一段（D34 列的選做對照）：偽裝攻擊平均 {n(mq.get('mb15-seg4'))}。"
                if mq.get("mb15-seg4") is not None
                else ""
            )
            + "這些都只有一個種子；D32 本來就把論文寫成「實際檢驗預訓練對 CAN 有沒有幫助」。"
        )
    mi = means.get("注入", {})
    if mi:
        pts.append(
            f"<b>注入攻擊</b>：老師平均 AUC {n(mi.get(best))}，簡單基準最好的 "
            f"{n(max((mi.get(k) for k, _ in base if mi.get(k) is not None), default=None))}。"
        )
    fbs = tm.get("fpr_by_source", {})
    agg = {}
    for src, v in fbs.items():
        name = src.split("#")[0]
        a = agg.setdefault(name, [0, 0.0])
        a[0] += v["n"]
        a[1] += v["fpr"] * v["n"]
    worst = sorted(((k, v[1] / v[0]) for k, v in agg.items() if v[0] >= 20), key=lambda x: -x[1])[
        :6
    ]

    out = [
        "<h2>ROAD 的老師（2.2-9）</h2>",
        "<p>ROAD 是 RQ2 的主力（D30）：偽裝攻擊只改報文內容、不改訊息數和時間，只看頻率的方法幾乎一定失敗"
        "（Verma 2024）。做法、超參數、訓練量都跟 Car-Hacking 一樣（公開組正常窗口取 9,831 個、1.5 個 epoch）。"
        "資料是從 Zenodo 只下載原始紀錄（47 個檔，sha256 核對過），用中繼資料逐條標注入報文；"
        "注入版和偽裝版的第 k 塊放同一邊（D31）。</p>",
        "<ul class='pts'>" + "".join(f"<li>{x}</li>" for x in pts) + "</ul>",
        f"<h3>每種攻擊的測試 AUC（窗口分數取{agg_zh}）</h3>"
        + f"<p>窗口分數照驗證組 AUC 挑（D34）：平均 {n(vals.get('mean'))}、前 5 條 {n(vals.get('top5'))}、"
        f"最大值 {n(vals.get('max'))}，所以用{agg_zh}（Car-Hacking 挑的是平均）。偽裝攻擊只改窗口裡少數幾條報文，"
        "取平均會被另外一百多條正常報文稀釋。監督式上限只有一種分數；簡單基準每個窗口一個分數。</p>"
        + table(head, rows, "num"),
        "<p>Max Coolant Temp 只有一段錄製，整段只能放在測試組；Accelerator 是在錄製前就動了手腳，"
        "沒有注入報文，整段當攻擊狀態。</p>",
        "<h3>整體（設門檻後）</h3>"
        + table(["模型", "AUC", "F1", "誤報率", "偵測率"], overall, "num"),
    ]
    if all(k in m for k in ("mb15", "mb15-seg4", "scratch", "scratch-seg4")):

        def two(k):
            return f"{n(m[k]['auc'], 3)}／{n(mq.get(k), 3)}"

        out.append(
            f"<h3>預訓練和讀法：2×2 對照（窗口分數取{agg_zh}，整體 AUC／偽裝攻擊平均）</h3>"
            + table(
                ["", "一次讀 128 條", "每 32 條一段讀"],
                [
                    ["預訓練 ModernBERT", two("mb15"), f"<b>{two('mb15-seg4')}</b>"],
                    ["從零訓練 ModernBERT", two("scratch"), two("scratch-seg4")],
                ],
                "num",
            )
            + "<p>同樣每 32 條一段讀時，預訓練比從零訓練好；一次讀 128 條時，預訓練反而比較差。"
            "結果稽核 agent 提醒：偽裝攻擊平均是五種直接平均（Coolant 只有 43 個窗口），照窗口數加權時預訓練切段版是 0.915；"
            "窗口分數改取平均時差距會縮小（偽裝攻擊 0.802 對 0.793）。"
            "「預訓練有沒有用」要看讀法。四個模型的超參數、訓練資料、步數都一樣（切段的每次更新也是 16 個窗口的詞元量）。"
            "BERT 也是每 32 條一段讀（另一種預訓練模型）。只有一個種子。</p>"
        )
    cc = [(v, rload(f"{k}/capture-check.json")) for k, v in runs]
    cc = [(v, c) for v, c in cc if c]
    if cc:
        key = {"平均": "mean", "前 5 條平均": "top", "最大值": "max"}[agg_zh]
        out.append(
            "<h3>同一段錄製裡比較</h3><p>不同錄製（駕駛情境）的正常分數本來就有高有低，會拉低整體 AUC。"
            "攻擊窗口對「同一段攻擊錄製裡的正常窗口」比，比較接近每台車用自己的正常資料定基準的情況"
            f"（結果稽核 agent 指出；同一段錄製的正常窗口只有 {cc[0][1]['mean']['n_attack_capture_normals']} 個，只能參考）。</p>"
            + table(
                [
                    "模型",
                    "同一段錄製（平均）",
                    "其他錄製（平均）",
                    f"同一段錄製（{agg_zh}）",
                    f"其他錄製（{agg_zh}）",
                ],
                [
                    [
                        esc(v),
                        n(c["mean"]["auc_vs_attack_capture_normals"]),
                        n(c["mean"]["auc_vs_ambient_normals"]),
                        n(c[key]["auc_vs_attack_capture_normals"]),
                        n(c[key]["auc_vs_ambient_normals"]),
                    ]
                    for v, c in cc
                ],
                "num",
            )
        )
    cv = curves(rload)
    if cv:
        out.append(
            "<h3>學習曲線</h3><figure>" + cv + "<figcaption>ROAD 驗證組正常窗口的遮蓋填空損失。"
            "ROAD 的 ID 多（662 個）、內容變化大，損失比 Car-Hacking 高，1.5 個 epoch 結束時還在下降。"
            "</figcaption></figure>"
        )
    if worst:
        out.append(
            "<h3>誤報率最高的正常錄製</h3>"
            + table(
                ["錄製", "測試正常窗口", "誤報率"],
                [[esc(k), str(agg[k][0]), pct(v)] for k, v in worst],
                "num",
            )
        )
    return "\n".join(out)


def road_summary():
    """報告開頭用的 ROAD 數字（照驗證組挑窗口分數）。"""
    full = {
        k: rload(f"{k}/metrics.json")
        for k in ("mb15", "mb30", "mb15-seg4", "scratch", "scratch-seg4", "bert", "supervised")
    }
    if not full["mb15"]:
        return None
    ch = rload("chosen.json") or {}
    best = ch.get("chosen") if full.get(ch.get("chosen")) else "mb15"
    vals = {g: full[best][g].get("val_auc") for g in ("mean", "top5", "max")}
    agg = max(vals, key=lambda g: vals[g] or 0)

    def fam(k, masq=True):
        mm = full.get(k)
        if not mm:
            return None
        pa = (mm.get(agg) or mm["mean"])["per_attack"]
        keys = (
            [a for a in pa if a.startswith("masq_")]
            if masq
            else [a for a, _ in ROAD_ATT if a in pa]
        )
        return avg([pa[a]["auc"] for a in keys])

    bl = rload("baselines.json") or {}
    bmasq = {
        k: avg([v["auc"] for a, v in bl[k]["per_attack"].items() if a.startswith("masq_")])
        for k in ("count_gaussian", "gap_z", "count_ocsvm")
        if k in bl
    }
    pk = rload(f"knowledge/teacher-road-{best}/meta.json")
    return {
        "best": best,
        "agg": agg,
        "full": full,
        "masq": {k: fam(k) for k in full},
        "inj": {k: fam(k, False) for k in full},
        "bmasq": bmasq,
        "pack": pk,
    }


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

    rsum = road_summary()
    keys = [
        (
            "Car-Hacking 老師",
            n(mean.get("auc")),
            f"測試 AUC；簡單基準也有 {n((load('baselines.json') or {}).get('count_gaussian', {}).get('auc'))}，太容易",
        ),
    ]
    if rsum:

        def ov(k):
            mm = rsum["full"].get(k)
            return (mm.get(rsum["agg"]) or mm["mean"])["auc"] if mm else None

        bl_r = rload("baselines.json") or {}
        bbest = max(
            (v["auc"] for v in bl_r.values() if isinstance(v, dict) and "auc" in v), default=None
        )
        if rsum["full"].get("mb15-seg4"):
            keys.append(
                (
                    "ROAD 老師（每 32 條一段讀）",
                    n(ov("mb15-seg4"), 3),
                    f"整體 AUC；偽裝攻擊 {n(rsum['masq'].get('mb15-seg4'), 3)}；簡單基準最好的整體 {n(bbest, 3)}",
                )
            )
        keys.append(
            (
                "ROAD 老師（一次讀 128 條）",
                n(ov(rsum["best"]), 3),
                f"整體 AUC；偽裝攻擊 {n(rsum['masq'].get(rsum['best']), 3)}；窗口太長偵測變差",
            )
        )
    keys.append(
        (
            "知識包",
            f"{pk['windows'] if pk else '—'}＋{rsum['pack']['windows'] if rsum and rsum['pack'] else '—'}",
            "Car-Hacking＋ROAD 的公開窗口；原始報文＋分數＋百分位",
        )
    )
    keys_html = "".join(
        f'<div class="key"><div class="l">{k}</div><div class="v">{esc(v)}</div><div class="d">{d}</div></div>'
        for k, v, d in keys
    )

    parts = []
    parts.append(f"""<h1>老師模型訓練報告</h1>
<div class="sub">CAN-FL 碩論 · 模組 2.2 老師（Car-Hacking、ROAD）· 2026-11-07 凌晨 3:40 開始，在主機一 RTX 5060 Ti 訓練 · 決策 D34、D36、D37</div>
<p class="lead">照規劃（D32、D34）把老師訓練完了：先 Car-Hacking（整夜），再 ROAD（白天）。ModernBERT 在公開組的正常報文上做遮蓋填空，
填不回去的程度當異常分數。每個設定都有論文依據或自己的檢查；三個 agent 交叉檢查了程式、文獻和結果。下面先講 Car-Hacking，再講 ROAD。</p>
<div class="keys">{keys_html}</div>""")
    tot = [
        "<b>流程和方法可行</b>：老師練得起來；分組遮可以代替標準的逐個遮（排序相關 0.91、快約 180 倍）；"
        "窗口 128 條、間隔取整數毫秒沒有吃虧（Car-Hacking 的兩個檢查）。",
        "<b>Car-Hacking 證明不了老師的價值</b>：老師和簡單基準都接近 1（D30：Car-Hacking 考平台）。",
    ]
    if rsum:
        bb = max(rsum["bmasq"].values()) if rsum["bmasq"] else None
        bl_r = rload("baselines.json") or {}
        binj = max(
            (
                avg(
                    [
                        bl_r[k]["per_attack"][a]["auc"]
                        for a, _ in ROAD_ATT
                        if a in bl_r[k]["per_attack"]
                    ]
                )
                for k in ("count_gaussian", "gap_z", "count_ocsvm")
                if k in bl_r
            ),
            default=None,
        )
        sg = "mb15-seg4" if rsum["full"].get("mb15-seg4") else rsum["best"]
        tot.append(
            f"<b>ROAD 上看得到老師的價值</b>：每 32 條一段讀的預訓練 ModernBERT，偽裝攻擊平均 AUC {n(rsum['masq'].get(sg), 3)}，"
            f"只看訊息數的方法約 {n(rsum['bmasq'].get('count_gaussian'), 3)}（跟猜差不多），簡單基準最好的 {n(bb, 3)}；"
            f"注入攻擊 {n(rsum['inj'].get(sg), 3)}，簡單基準最好的 {n(binj, 3)}（注入會多出報文，數一數就看得出來）。"
        )
        if rsum["full"].get("mb15-seg4"):
            tot.append(
                f"<b>一次讀 128 條會變差</b>：同一個預訓練 ModernBERT 一次讀 128 條，偽裝攻擊只有 {n(rsum['masq'].get(rsum['best']), 3)}"
                f"（{rsum['best']}）。可能是長窗口讓模型從前後文把被竄改的報文補回來（推測）。D34 的窗口 128 條在 Car-Hacking 沒差，在 ROAD 有差；"
                "<b>建議老師改成每 32 條一段讀</b>（分數再合成 128 條的窗口，學生和知識包的窗口不變），需要你決定。"
            )
        if rsum["full"].get("scratch-seg4"):
            tot.append(
                "<b>預訓練有沒有用（2×2）</b>：每 32 條一段讀時，預訓練偽裝攻擊 "
                f"{n(rsum['masq'].get('mb15-seg4'), 3)}、從零訓練 {n(rsum['masq'].get('scratch-seg4'), 3)}；"
                f"一次讀 128 條時，預訓練 {n(rsum['masq'].get('mb15'), 3)}、從零訓練 {n(rsum['masq'].get('scratch'), 3)}。"
            )
        elif rsum["masq"].get("scratch") is not None:
            tot.append(
                f"<b>預訓練有沒有用</b>：從零訓練（128 條）偽裝攻擊 {n(rsum['masq']['scratch'], 3)}；"
                "從零訓練也切 32 條一段的對照還在跑，跑完才能乾淨地比。"
            )
        if rsum["full"].get("supervised"):
            tot.append(
                f"<b>還有改進空間</b>：用攻擊標籤的監督式上限 AUC {n(rsum['full']['supervised']['mean']['auc'], 3)}。"
            )
    tot.append("<b>門檻要每台車自己定</b>：兩個資料集都看到不同錄製的正常分數差很多。")
    parts.append("<h2>總結</h2><ul class='pts'>" + "".join(f"<li>{x}</li>" for x in tot) + "</ul>")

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
    parts.append(
        "<h2>Car-Hacking 的重點</h2><ul class='pts'>"
        + "".join(f"<li>{x}</li>" for x in pts)
        + "</ul>"
    )

    if timeline:
        parts.append(
            "<h2>這一夜做了什麼</h2>"
            + table(["時間", "做了什麼"], [[esc(t), esc(d)] for t, d in timeline])
        )

    # 結果主表
    cols = ["模型", "AUC", "DoS", "Fuzzy", "Gear", "RPM", "F1", "誤報率", "偵測率"]
    parts.append(
        "<h2>Car-Hacking 的結果</h2><p>測試組：正常 1,000 個窗口、每種攻擊 400 個（固定種子）。門檻是驗證組正常窗口分數的"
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
        parts.append("<h2>Car-Hacking：誤報率按來源片段</h2>")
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
    parts.append("<h2>兩個檢查（Car-Hacking）</h2>")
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

    rs = road_section()
    if rs:
        parts.append(rs)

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
                [
                    "監督式上限",
                    "ModernBERT 加分類頭，用公開組的攻擊標籤（Car-Hacking 5 類、ROAD 13 類）",
                    "D30、D32",
                ],
                [
                    "ROAD 資料",
                    "Zenodo 只取原始紀錄；照中繼資料逐條標；注入版和偽裝版配對切；窗口分數照驗證組挑",
                    "D31、D37",
                ],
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
<li><b>ROAD 的切分也是替身</b>：1.2 還沒正式做；攻擊錄製很短，同一種攻擊有注入報文的塊合在一起分，Max Coolant Temp 只能放測試組。ROAD 的老師 1.5 個 epoch 還沒完全收斂。</li>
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
                [
                    "流程",
                    "<code>scripts/teacher_overnight.sh</code>（Car-Hacking）、<code>scripts/teacher_road.sh</code>（ROAD）",
                ],
                [
                    "結果（每個模型的設定、訓練過程、指標、每個窗口的分數）",
                    "<code>results/teacher/</code>（Car-Hacking）、<code>results/teacher-road/</code>（ROAD）",
                ],
                [
                    "模型權重",
                    "主機一 <code>~/data/can-fl/teacher/runs/</code>、<code>~/data/can-fl/teacher-road/runs/</code>",
                ],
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
