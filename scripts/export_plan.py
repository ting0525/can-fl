"""把 docs/plan.html（「CAN-FL 規劃與進度」看板）裡的資料匯出成 docs/implementation-plan.md。

看板的資料在頁面的 <script type="application/json" id="plan-data">。使用者在線上版勾步驟、改狀態、
按儲存，存的是 claude.ai 上那一版；Claude 同步時把最新版抄回 docs/plan.html，再跑：

    python scripts/export_plan.py

只用標準函式庫，筆電直接跑。
"""

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "plan.html"
OUT = ROOT / "docs" / "implementation-plan.md"

INTRO = (
    "> 這份是使用者「CAN-FL 規劃與進度」看板（claude.ai 私人連結，代理打不開）的文字版，"
    "看板最後儲存於 {updated}。資料在 `docs/plan.html` 的 `plan-data` JSON；"
    "**不要直接改這份，也不要改 `docs/plan.html`**：使用者在線上版改，Claude 同步回 repo 後"
    "跑 `python scripts/export_plan.py` 重新產生。線上版可能比這份新。"
)
INTRO2 = "> 決策在 `docs/decisions.md`（{decisions}）。模組化的做法看 D33；老師、學生、輸入看 D32。"
STATUS_NOTE = (
    "狀態：先放著＝還不能做（待討論、等你、等前面、擱置）；可以開工＝用假的對方就能做，"
    "不用等別的模組；進行中；完成＝驗收通過；已組合＝已經接進組合線。"
)
PLAN_ST = {"done": "已決定", "tent": "暫定", "sugg": "建議", "open": "待討論"}
IFC_ST = {"ok": "可以用", "update": "要更新", "hold": "先放著"}


def md(t):
    t = re.sub(r"<code>(.*?)</code>", r"`\1`", str(t))
    t = re.sub(r"<sub>(.*?)</sub>", r"_\1", t)
    t = re.sub(r"</?b>", "**", t)
    t = re.sub(r"<[^>]+>", "", t)
    return html.unescape(t).replace("|", "／").replace("\n", " ")


def table(cols, rows):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(md(c) for c in r) + " |" for r in rows]
    return out


def prog(m):
    return sum(s["done"] for s in m["steps"]), len(m["steps"])


def main():
    page = PAGE.read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="plan-data">(.*?)</script>', page, re.S)
    D = json.loads(m.group(1))
    mods = {x["id"]: x for x in D["MODULES"]}
    groups = {g["id"]: g["name"] for g in D["GROUPS"]}

    def parked(x):
        return x["status"] == "hold" and x["hold"] == "parked"

    def blocking(x):
        return [t for t in D["TOPICS"] if not t["done"] and t["blocks"] and x["id"] in t["mods"]]

    def st(x):
        if x["status"] != "hold":
            return D["STATUS"][x["status"]]
        why = D["HOLD"][x["hold"]]
        if x["hold"] == "discuss":
            why += f"（{len(blocking(x))} 個主題）"
        elif x.get("holdNote"):
            why = x["holdNote"]
        return "先放著：" + why

    active = [x for x in D["MODULES"] if not parked(x)]
    sd = sum(prog(x)[0] for x in active)
    stot = sum(prog(x)[1] for x in active)
    td = sum(t["done"] for t in D["TOPICS"])
    ready = [x for x in active if x["status"] == "ready"]
    doing = [x for x in active if x["status"] == "doing"]
    fin = [x for x in active if x["status"] in ("done", "merged")]
    nxt = next((t for t in D["TOPICS"] if t["next"] and not t["done"]), None)
    held = [x for x in active if x["status"] == "hold" and x["hold"] == "discuss"]
    merged_combos = [
        c for c in D["COMBOS"] if all(mods[i]["status"] == "merged" for i in c["mods"])
    ]
    R = D["REPORT"]

    def names(xs):
        return "、".join(f"{x['id']} {x['name']}" for x in xs) or "沒有"

    L = [
        "# 規劃與進度（文字版）",
        "",
        INTRO.format(**D["META"]),
        INTRO2.format(**D["META"]),
        "",
        "## 四個問題",
        "",
    ]
    L += table(
        ["問題", "答案"],
        [
            [
                "討論到哪了",
                f"{td}／{len(D['TOPICS'])} 個主題定了；下一個："
                + (nxt["t"] if nxt else "—")
                + "；還沒討論、先放著："
                + (
                    "、".join(f"{x['id']} {x['name']}（{len(blocking(x))} 個）" for x in held)
                    or "沒有"
                ),
            ],
            ["可以開始實作了嗎", (f"可以，{len(ready)} 個：" if ready else "") + names(ready)],
            [
                "實作進度",
                f"{sd}／{stot} 步；進行中：{names(doing)}；完成 {len(fin)}／{len(active)} 個模組；"
                f"組合接好 {len(merged_combos)}／{len(D['COMBOS'])}",
            ],
            [
                "可以跟教授報告了嗎",
                f"方向可以報告 {len(R['ready'])} 項；要請教授確認 {len(R['confirm'])} 件"
                f"（{sum(c['done'] for c in R['confirm'])} 件確認了）；實驗結果："
                + (names(fin) if fin else "還沒有"),
            ],
        ],
    )

    L += ["", "## 模組", "", STATUS_NOTE, ""]
    rows = []
    for x in D["MODULES"]:
        d, t = prog(x)
        plan = x.get("plan") or {}
        when = f"{plan['s']}–{plan['e']}" + ("（粗估）" if plan.get("est") else "") if plan else "—"
        rows.append(
            [
                x["id"],
                x["name"],
                groups[x["group"]],
                st(x),
                f"{d}/{t}",
                x["inText"],
                x["outText"],
                x["fake"],
                x["accept"],
                x["who"],
                when,
            ]
        )
    L += table(
        ["模組", "名稱", "組", "狀態", "步驟", "吃進", "交出", "假的對方", "驗收", "誰做", "預計"],
        rows,
    )

    L += ["", "## 介面", "", "模組之間只靠這 7 個介面溝通，細節見 `docs/interfaces.md`。", ""]
    L += table(
        ["介面", "名稱", "誰產生", "誰用", "狀態", "說明"],
        [
            [
                i["id"],
                i["name"],
                "、".join(i["from"]),
                "、".join(i["to"]),
                IFC_ST[i["status"]],
                i["note"],
            ]
            for i in D["INTERFACES"]
        ],
    )

    L += ["", "## 拓樸（文字版）", ""]
    for e in D["TOPO"]["edges"]:
        if e.get("noarrow"):
            continue
        a, b = e["ends"]
        arrow = "↔" if e.get("both") else "→"
        L.append(f"- {a} {mods[a]['name']} {arrow} {b} {mods[b]['name']}：{e.get('lab', '')}")
    L += ["- 1.2 的報文檔也走 §1 給 2.2、2.3（跟 1.1 一樣）"]

    L += ["", "## 組合", ""]
    for c in D["COMBOS"]:
        done = sum(mods[i]["status"] in ("done", "merged") for i in c["mods"])
        need = f"；要先接好組合 {'、'.join(c['needs'])}" if c["needs"] else ""
        L += [
            f"### 組合 {c['id']} {c['name']}（完成 {done}／{len(c['mods'])}）",
            "",
            f"- 模組：{names([mods[i] for i in c['mods']])}{need}",
            f"- 接好代表：{c['means']}",
            f"- 組合時要做：{c['task']}",
            f"- 接好之後：{names([mods[i] for i in c['then']])}",
            "",
        ]
        L += table(["要換掉的假對方", "換成"], c["swaps"]) + [""]

    L += ["## 待討論", "", "一次討論一個主題。「擋開工」的定了，掛的模組才能改成可以開工。", ""]
    rows = []
    for k, label in D["TKIND"].items():
        for t in D["TOPICS"]:
            if t["k"] == k:
                state = (
                    ("定了 " + t["date"])
                    if t["done"]
                    else ("還沒定" + ("，擋開工" if t["blocks"] else ""))
                )
                if t["next"] and not t["done"]:
                    state += "，建議下一個"
                rows.append(
                    [
                        label,
                        t["t"],
                        state,
                        "、".join(t["mods"]) or "論文整體",
                        t["d"],
                        t["r"],
                        t["concl"] or "—",
                    ]
                )
    L += table(["類型", "主題", "狀態", "模組", "說明", "建議", "結論"], rows)

    L += ["", "## 教授", "", "### 可以報告的", ""]
    L += table(["項目", "內容", "依據"], [[r["t"], r["d"], r["basis"]] for r in R["ready"]])
    L += ["", "### 要請教授確認", ""]
    L += table(
        ["項目", "確認了嗎", "教授的回答"],
        [[c["t"], "是" if c["done"] else "還沒", c["ans"] or "—"] for c in R["confirm"]],
    )
    L += ["", "### 會議紀錄", ""]
    if R["meetings"]:
        L += table(
            ["日期", "教授說了什麼", "要改什麼"],
            [[x["d"], x["said"], x["change"] or "—"] for x in R["meetings"]],
        )
    else:
        L.append("還沒有。")

    L += ["", "## 每個模組的步驟", ""]
    for g in D["GROUPS"]:
        L += [f"### {g['name']}", ""]
        for x in sorted((y for y in D["MODULES"] if y["group"] == g["id"]), key=lambda y: y["id"]):
            d, t = prog(x)
            act = x["act"]
            L += [
                f"#### {x['id']} {x['name']}",
                "",
                f"- 狀態：{st(x)}；步驟 {d}/{t}；在哪做：{md(x['where'])}；誰做：{x['who']}"
                + (f"；組合 {x['combo']}" if x["combo"] else ""),
                f"- 吃進：{md(x['inText'])}；交出：{md(x['outText'])}",
                f"- 假的對方：{md(x['fake'])}；驗收：{md(x['accept'])}",
            ]
            if act.get("s"):
                L.append(
                    f"- 實際：開始 {act['s']}" + (f"，完成 {act['e']}" if act.get("e") else "")
                )
            if x.get("note"):
                L.append(f"- 注意：{md(x['note'])}")
            if x.get("memo"):
                L.append(f"- 使用者備註：{md(x['memo'])}")
            L.append("")
            for i, s in enumerate(x["steps"]):
                box = "x" if s["done"] else " "
                tail = f"（組合 {s['combo']} 時做）" if s.get("combo") else ""
                L.append(
                    f"{i + 1}. [{box}] **{x['id']}-{i + 1} {md(s['t'])}**：{md(s['d'])}"
                    f"（產出：{md(s['out'])}）{tail}"
                )
                q = s.get("q")
                if q:
                    L.append(
                        f"   - 待討論（{D['QKIND'][q['k']]}）：{md(q['t'])}。建議：{md(q['r'])}"
                    )
            L.append("")

    L += [
        "## 規劃",
        "",
        "狀態：已決定＝使用者定的；暫定＝方向定了；建議＝Claude 的建議；待討論。",
        "",
    ]
    for sec in D["PLAN"]:
        rows = [
            r["c"] + [(r.get("l") or PLAN_ST[r["s"]]) + (f"（{r['n']}）" if r.get("n") else "")]
            for r in sec["rows"]
        ]
        L += (
            [f"### {sec['title']}", ""]
            + table([c or "　" for c in sec["cols"]] + ["狀態"], rows)
            + [""]
        )
    L += ["### 不做的事", ""] + table(["項目", "理由"], D["NOTDO"]) + [""]
    L += ["## 實測（2026-11-06，Car-Hacking 正常資料）", ""]
    L += table(["項目", "結果", "代表什麼"], D["MEASURE"]) + [""]
    L += [
        "## 文獻",
        "",
        "「已讀」是看過摘要或內文；「憑記憶」和「網路找到」的，正式引用前要查。",
        "",
    ]
    L += table(["用在哪", "文獻", "查證"], D["EVIDENCE"]) + [""]
    L += ["## 風險", ""] + table(["風險", "對策"], D["RISKS"]) + [""]
    L += ["## 決策清單", ""] + table(
        ["編號", "決策", "日期"], [[d["id"], d["t"], d["date"]] for d in D["DECISIONS"]]
    )
    L += ["", "## 紀錄", ""]
    L += table(
        ["階段", "時間", "狀態", "說明"], [[s["t"], s["when"], s["l"], s["d"]] for s in D["STAGES"]]
    )
    L += [""] + table(["日期", "做了什麼", "決策"], D["TIMELINE"])
    L += ["", "## 進度紀錄（每次儲存一筆）", ""]
    L += table(
        ["日期", "完成步數", "定了的主題", "完成的模組"],
        [[h["d"], h["steps"], h["topics"], h["mods"]] for h in D["HISTORY"]],
    )
    L.append("")
    OUT.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(ROOT), len(L), "lines")


if __name__ == "__main__":
    main()
