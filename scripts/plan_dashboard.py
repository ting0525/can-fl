# ruff: noqa: E501  （這個檔案大多是 HTML、SVG 字串，斷行反而難讀）
"""從 Markplane 的任務檔產生規劃儀表板（單一 HTML 檔，不用網路）。

用法：python scripts/plan_dashboard.py [--out docs/plan-dashboard.html] [--open]

內容：等使用者處理的事、各 Part 的關係圖和各自的小項、可以展開的小項依賴圖。
大項（Part）＝Markplane 的 Epic（標題「1 資料」這種格式），小項＝任務（標題「2.3 單機聯邦模擬」這種格式）。
只讀 .markplane/，任務有變動就重跑一次。
"""

import argparse
import datetime as dt
import html
import json
import re
import sys
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MARKPLANE_URL = "http://127.0.0.1:4200"

STATES = {
    "done": "完成",
    "doing": "進行中",
    "ready": "可開工",
    "user": "等你處理",
    "blocked": "被擋住",
    "later": "之後再做",
    "parked": "擱置",
}


# ---------- 讀資料 ----------


def front_matter(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    head, body = (m.group(1), text[m.end() :]) if m else ("", text)
    data, key = {}, None
    for line in head.splitlines():
        item = re.match(r"^\s*-\s+(.*)$", line)
        if item and key:
            data.setdefault(key, []).append(item.group(1).strip().strip("'\""))
            continue
        kv = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if kv:
            key, val = kv.group(1), kv.group(2).strip()
            if val in ("", "[]"):
                data[key] = []
            elif val.startswith("[") and val.endswith("]"):
                data[key] = [v.strip().strip("'\"") for v in val[1:-1].split(",") if v.strip()]
            else:
                data[key] = None if val == "null" else val.strip("'\"")
    return data, body


def section(body: str, name: str) -> str:
    m = re.search(rf"^## {name}\s*\n\n(.*?)(?=\n## |\Z)", body, re.S | re.M)
    return m.group(1).strip() if m else ""


def load(repo: Path):
    tasks, epics = {}, {}
    for p in sorted((repo / ".markplane" / "backlog" / "items").glob("*.md")):
        d, body = front_matter(p)
        title = d.get("title") or p.stem
        m = re.match(r"^(\d+\.\d+)\s+(.*)$", title)
        tasks[d["id"]] = {
            "id": d["id"],
            "code": m.group(1) if m else "",
            "name": m.group(2) if m else title,
            "status": d.get("status") or "",
            "epic": d.get("epic"),
            "deps": d.get("depends_on") or [],
            "tags": d.get("tags") or [],
            "desc": section(body, "Description"),
        }
    for p in sorted((repo / ".markplane" / "roadmap" / "items").glob("*.md")):
        d, body = front_matter(p)
        m = re.match(r"^(?:區塊 )?(\d+) (.*)$", d.get("title") or "")
        epics[d["id"]] = {
            "id": d["id"],
            "num": int(m.group(1)) if m else 99,
            "name": m.group(2) if m else d.get("title"),
            "goal": section(body, "做什麼").split("\n\n")[0].replace("**", ""),
            "out": section(body, "交出什麼"),
            # 「要先完成」寫的大項編號，例如「2 平台、3 偵測模型」→ [2, 3]
            "before": [int(n) for n in re.findall(r"(?<![\d.])(\d+) ", section(body, "要先完成"))],
        }
    return tasks, epics


# ---------- 計算 ----------


def code_key(code: str):
    return [int(x) for x in code.split(".")] if code else [999]


def closed(t) -> bool:
    return t["status"] in ("done", "cancelled")


def state(t, tasks) -> str:
    if t["status"] == "done":
        return "done"
    if t["status"] == "in-progress":
        return "doing"
    if t["status"] == "draft":
        return "parked"
    if t["status"] == "backlog":
        return "later"
    if any(d in tasks and not closed(tasks[d]) for d in t["deps"]):
        return "blocked"
    return "user" if "user" in t["tags"] else "ready"


def group_state(states: list) -> str:
    if not states:
        return "later"
    if all(s == "done" for s in states):
        return "done"
    if all(s == "parked" for s in states):
        return "parked"
    if any(s in ("doing", "done") for s in states):
        return "doing"
    if any(s in ("ready", "user") for s in states):
        return "ready"
    if all(s in ("later", "parked") for s in states):
        return "later"
    return "blocked"


def reduce_edges(nodes: list, edges: set) -> list:
    """遞移化簡：A→B、B→C 時拿掉 A→C。"""
    succ = {n: {b for a, b in edges if a == n} for n in nodes}

    def reach(a, skip):
        seen, stack = set(), [b for b in succ[a] if (a, b) != skip]
        while stack:
            n = stack.pop()
            if n not in seen:
                seen.add(n)
                stack.extend(succ[n])
        return seen

    return sorted(e for e in edges if e[1] not in reach(e[0], e))


def levels(nodes: list, edges: list) -> dict:
    parents = {n: [a for a, b in edges if b == n] for n in nodes}
    memo = {}

    def lv(n):
        if n not in memo:
            memo[n] = 1 + max((lv(p) for p in parents[n]), default=0)
        return memo[n]

    return {n: lv(n) for n in nodes}


# ---------- 畫面 ----------

ICON = {
    "done": '<circle cx="8" cy="8" r="7" fill="var(--good)"/><path d="M4.5 8.2l2.3 2.3 4.7-4.9" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
    "doing": '<circle cx="8" cy="8" r="7" fill="var(--doing)"/><circle cx="8" cy="8" r="2.6" fill="#fff"/>',
    "ready": '<circle cx="8" cy="8" r="6.2" fill="none" stroke="var(--doing)" stroke-width="1.8"/><path d="M6.6 5.2l4 2.8-4 2.8z" fill="var(--doing)"/>',
    "user": '<circle cx="8" cy="8" r="7" fill="var(--user)"/><path d="M8 4.2v4.6" stroke="#1a1a19" stroke-width="1.9" stroke-linecap="round"/><circle cx="8" cy="11.4" r="1.1" fill="#1a1a19"/>',
    "blocked": '<circle cx="8" cy="8" r="6.2" fill="none" stroke="var(--blocked)" stroke-width="1.8"/><path d="M5.6 8h4.8" stroke="var(--blocked)" stroke-width="1.8" stroke-linecap="round"/>',
    "later": '<circle cx="8" cy="8" r="6.2" fill="none" stroke="var(--later-ink)" stroke-width="1.6"/>',
    "parked": '<circle cx="8" cy="8" r="6.2" fill="none" stroke="var(--later-ink)" stroke-width="1.6" stroke-dasharray="2.2 2"/>',
}
ARROWS = (
    '<defs><marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="var(--edge)"/></marker>'
    '<marker id="arr-hi" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="var(--doing)"/></marker></defs>'
)


def icon(s: str, size: int = 16) -> str:
    return f'<svg class="ico" width="{size}" height="{size}" viewBox="0 0 16 16" aria-hidden="true">{ICON[s]}</svg>'


def badge(s: str) -> str:
    return f'<span class="badge st-{s}">{icon(s, 14)}{STATES[s]}</span>'


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def wrap(text: str, width: float = 10.5, lines: int = 2) -> list:
    out, cur, used = [], "", 0.0
    for tok in re.findall(r"[A-Za-z0-9.%+\-/]+|.", text):
        w = len(tok) * 0.56 if tok.isascii() else len(tok)
        if used + w > width and cur.strip():
            out.append(cur.strip())
            cur, used = "", 0.0
            if len(out) == lines:
                break
        cur += tok
        used += w
    if len(out) < lines and cur.strip():
        out.append(cur.strip())
    if len("".join(out)) < len(text.replace(" ", "")) and out:
        out[-1] = out[-1][:-1] + "…"
    return out


def curve(x1, y1, x2, y2) -> str:
    dx = max(24, (x2 - x1) / 2)
    return f"M{x1},{y1} C{x1 + dx},{y1} {x2 - dx},{y2} {x2 - 2},{y2}"


def overview_svg(groups, gstate, counts, edges, lv) -> str:
    """7 大項的關係圖：左到右，同一欄可以同時做。"""
    W, H, GX, GY, PAD = 230, 82, 64, 18, 14
    cols = {}
    for g in groups:
        cols.setdefault(lv[g["id"]], []).append(g["id"])
    row = {}
    for c in sorted(cols):

        def bary(e):
            ps = [row[a] for a, b in edges if b == e and a in row]
            return sum(ps) / len(ps) if ps else 99

        cols[c].sort(key=lambda e: (bary(e), next(g["num"] for g in groups if g["id"] == e)))
        for i, e in enumerate(cols[c]):
            row[e] = i
    width = PAD * 2 + len(cols) * W + (len(cols) - 1) * GX
    height = PAD * 2 + max(len(v) for v in cols.values()) * (H + GY) - GY
    pos = {
        g["id"]: (PAD + (lv[g["id"]] - 1) * (W + GX), PAD + row[g["id"]] * (H + GY)) for g in groups
    }
    parts = [
        f'<svg class="overview" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{len(groups)} 個大項的關係">',
        ARROWS,
    ]
    for a, b in edges:
        parts.append(
            f'<path class="edge" d="{curve(pos[a][0] + W, pos[a][1] + H / 2, pos[b][0], pos[b][1] + H / 2)}" marker-end="url(#arr)"/>'
        )
    for g in groups:
        (x, y), s = pos[g["id"]], gstate[g["id"]]
        done, total = counts[g["id"]]
        before = (
            "、".join(
                str(next(h["num"] for h in groups if h["id"] == a))
                for a, b in edges
                if b == g["id"]
            )
            or "無"
        )
        tip = f"{g['num']} {g['name']}｜{g['goal']}｜交出：{g['out']}｜要先有：{before}"
        bar_w = W - 28
        meta = f"{done} / {total} 小項・{STATES[s]}" if total else "先不展開"
        parts.append(
            f'<g class="ms n-{s}" data-tip="{esc(tip)}" tabindex="0">'
            f'<rect x="{x}" y="{y}" width="{W}" height="{H}" rx="10"/>'
            f'<g transform="translate({x + 14},{y + 13})"><svg width="16" height="16" viewBox="0 0 16 16">{ICON[s]}</svg></g>'
            f'<text class="ms-id" x="{x + 38}" y="{y + 26}">{g["num"]}</text>'
            f'<text class="ms-name" x="{x + 56}" y="{y + 26}">{esc(g["name"])}</text>'
            f'<text class="ms-meta" x="{x + 14}" y="{y + 50}">{meta}</text>'
            f'<rect class="track" x="{x + 14}" y="{y + 62}" width="{bar_w}" height="7" rx="3.5"/>'
            f'<rect class="fill" x="{x + 14}" y="{y + 62}" width="{bar_w * done / total if total else 0:.1f}" height="7" rx="3.5"/>'
            "</g>"
        )
    parts.append("</svg>")
    return "".join(parts)


def steps_svg(lanes, tasks, st) -> str:
    """小項依賴圖：每個大項一欄，欄內由上往下照依賴排。"""
    W, H, GX, GY, PAD, TOP = 150, 54, 34, 12, 12, 34
    pos, rows = {}, {}
    shown = {tid for _, ids in lanes for tid in ids}
    for ci, (_label, ids) in enumerate(lanes):
        local = {}

        def depth(tid, ids=ids, local=local):
            if tid not in local:
                local[tid] = 1 + max((depth(d) for d in tasks[tid]["deps"] if d in ids), default=0)
            return local[tid]

        for ri, tid in enumerate(sorted(ids, key=lambda t: (depth(t), code_key(tasks[t]["code"])))):
            pos[tid] = (PAD + ci * (W + GX), TOP + ri * (H + GY))
            rows[tid] = (ci, ri)
    width = PAD * 2 + len(lanes) * (W + GX) - GX
    height = TOP + PAD + max(len(ids) for _, ids in lanes) * (H + GY)
    parts = [
        f'<svg class="graph" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="小項的依賴圖">',
        ARROWS,
    ]
    for ci, (label, _ids) in enumerate(lanes):
        parts.append(
            f'<text class="wave-label" x="{PAD + ci * (W + GX)}" y="20">{esc(label)}</text>'
        )
    for tid in shown:
        for d in tasks[tid]["deps"]:
            if d not in shown:
                continue
            (c1, r1), (c2, r2) = rows[d], rows[tid]
            (x1, y1), (x2, y2) = pos[d], pos[tid]
            if c1 == c2 and r2 == r1 + 1:
                path = f"M{x1 + W / 2},{y1 + H} L{x2 + W / 2},{y2 - 2}"
            elif c1 == c2:
                bend = x1 + W + 16
                path = f"M{x1 + W},{y1 + H / 2} C{bend},{y1 + H / 2} {bend},{y2 + H / 2} {x2 + W + 2},{y2 + H / 2}"
            elif c1 < c2:
                path = curve(x1 + W, y1 + H / 2, x2, y2 + H / 2)
            else:
                path = curve(x2 + W, y2 + H / 2, x1, y1 + H / 2)
            parts.append(
                f'<path class="edge" data-from="{d}" data-to="{tid}" d="{path}" marker-end="url(#arr)"/>'
            )
    for tid in shown:
        t, (x, y), s = tasks[tid], pos[tid], st[tid]
        lines = "".join(
            f'<text class="n-name" x="{x + 10}" y="{y + 34 + i * 14}">{esc(n)}</text>'
            for i, n in enumerate(wrap(t["name"]))
        )
        parts.append(
            f'<a href="{MARKPLANE_URL}/graph?focus={tid}" target="_blank" rel="noopener">'
            f'<g class="node n-{s}" data-id="{tid}" tabindex="0">'
            f'<rect x="{x}" y="{y}" width="{W}" height="{H}" rx="7"/>'
            f'<g transform="translate({x + 9},{y + 7})"><svg width="14" height="14" viewBox="0 0 16 16">{ICON[s]}</svg></g>'
            f'<text class="n-code" x="{x + 28}" y="{y + 18}">{esc(t["code"])}</text>{lines}</g></a>'
        )
    parts.append("</svg>")
    return "".join(parts)


def build(repo: Path) -> str:
    tasks, epics = load(repo)
    st = {tid: state(t, tasks) for tid, t in tasks.items()}
    blocks = {tid: [] for tid in tasks}
    for tid, t in tasks.items():
        for d in t["deps"]:
            if d in blocks:
                blocks[d].append(tid)

    def by_code(ids):
        return sorted(ids, key=lambda i: code_key(tasks[i]["code"]))

    def codes(ids):
        return "、".join(tasks[i]["code"] for i in by_code(i for i in ids if i in tasks)) or "—"

    def open_deps(tid):
        return [d for d in tasks[tid]["deps"] if d in tasks and not closed(tasks[d])]

    groups = sorted(epics.values(), key=lambda e: e["num"])
    members = {
        g["id"]: by_code(tid for tid, t in tasks.items() if t["epic"] == g["id"]) for g in groups
    }
    gids = [g["id"] for g in groups]
    # 大項之間的先後：Epic 的「要先完成」，加上跨大項的任務依賴（現在沒有，留著相容）
    by_num = {g["num"]: g["id"] for g in groups}
    raw = {
        (by_num[n], g["id"])
        for g in groups
        for n in g["before"]
        if n in by_num and by_num[n] != g["id"]
    }
    raw |= {
        (tasks[d]["epic"], g)
        for g in gids
        for tid in members[g]
        for d in tasks[tid]["deps"]
        if d in tasks and tasks[d]["epic"] != g and tasks[d]["epic"] in members
    }
    g_edges = reduce_edges(gids, raw)
    lv = levels(gids, g_edges)
    gstate = {g: group_state([st[i] for i in members[g]]) for g in gids}
    counts = {g: (sum(closed(tasks[i]) for i in members[g]), len(members[g])) for g in gids}

    # 摘要
    ready = [tid for tid in tasks if st[tid] == "ready"]
    users = by_code(tid for tid in tasks if "user" in tasks[tid]["tags"] and not closed(tasks[tid]))
    tiles = [
        ("Part", f"{len(groups)}<small> 個</small>", "見下面的關係圖"),
        (
            "小項",
            f"{sum(closed(t) for t in tasks.values())}<small> / {len(tasks)} 完成</small>",
            "含等你處理的事",
        ),
        ("現在可以開工", f"{len(ready)}<small> 項</small>", "依賴都完成、還沒開始"),
        ("等你處理", f"{len(users)}<small> 件</small>", "見下一節"),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="t-label">{a}</div><div class="t-value">{b}</div><div class="t-note">{c}</div></div>'
        for a, b, c in tiles
    )

    # 等你處理
    user_rows = []
    for tid in users:
        t, waiting = tasks[tid], open_deps(tid)
        note = f"要先等 {codes(waiting)} 完成" if waiting else "現在就可以處理"
        user_rows.append(
            f"<tr><td class='code'>{esc(t['code'])}</td><td><b>{esc(t['name'])}</b><div class='sub'>{esc(t['desc'])}</div></td>"
            f"<td>{badge(st[tid])}<div class='sub'>{note}</div></td><td>{esc(codes(blocks[tid]))}</td></tr>"
        )
    user_html = (
        "<table><thead><tr><th>小項</th><th>要做什麼</th><th>狀態</th><th>卡住哪些小項</th></tr></thead><tbody>"
        + "".join(user_rows)
        + "</tbody></table>"
        if user_rows
        else "<p class='empty'>目前沒有等你處理的事。</p>"
    )

    # 大項卡片
    def step_li(tid):
        t, waiting = tasks[tid], open_deps(tid)
        wait = (
            f"<span class='wait'>等 {esc(codes(waiting))}</span>"
            if waiting and st[tid] == "blocked"
            else ""
        )
        return f"<li class='st-{st[tid]}'>{icon(st[tid], 14)}<b>{esc(t['code'])}</b><span class='nm'>{esc(t['name'])}</span>{wait}</li>"

    cards = []
    for g in groups:
        done, total = counts[g["id"]]
        items = (
            "".join(step_li(i) for i in members[g["id"]])
            or "<li class='st-later'><span class='nm'>還沒有小項</span></li>"
        )
        cards.append(
            f"<div class='ms-card'><div class='ms-head'>{icon(gstate[g['id']], 16)}<b>{g['num']} {esc(g['name'])}</b>"
            f"<span class='sub'>{done} / {total}</span></div><div class='goal'>{esc(g['goal'])}</div>"
            f"<ul class='steps'>{items}</ul></div>"
        )
    road_html = (
        overview_svg(groups, gstate, counts, g_edges, lv)
        + f"<div class='ms-grid'>{''.join(cards)}</div>"
    )

    lanes = [(f"{g['num']} {g['name']}", members[g["id"]]) for g in groups if members[g["id"]]]
    shown = {tid for _, ids in lanes for tid in ids}
    node_data = {
        tid: {
            "code": tasks[tid]["code"],
            "name": tasks[tid]["name"],
            "state": STATES[st[tid]],
            "deps": [d for d in tasks[tid]["deps"] if d in shown],
            "blocks": [b for b in blocks[tid] if b in shown],
            "waiting": codes(open_deps(tid)),
            "next": codes(blocks[tid]),
        }
        for tid in shown
    }
    legend = "".join(
        f'<span class="lg">{icon(s, 14)}{STATES[s]}</span>'
        for s in ("done", "doing", "ready", "user", "blocked", "later", "parked")
    )

    return (
        TEMPLATE.replace("__TILES__", tiles_html)
        .replace("__USER__", user_html)
        .replace("__ROAD__", road_html)
        .replace("__GRAPH__", steps_svg(lanes, tasks, st))
        .replace("__LEGEND__", legend)
        .replace("__NODES__", json.dumps(node_data, ensure_ascii=False))
        .replace("__GENERATED__", dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
        .replace("__NG__", str(len(groups)))
        .replace("__NT__", str(len(shown)))
        .replace("__MP__", MARKPLANE_URL)
    )


TEMPLATE = """<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CAN-FL 規劃儀表板</title>
<style>
:root{color-scheme:light;--bg:#f4f3ef;--surface:#fcfcfb;--surface-2:#f0efec;--border:#e1dfd8;--text:#0b0b0b;--text-2:#52514e;--muted:#76756f;
--good:#0ca30c;--good-soft:#e2f3e2;--doing:#2a78d6;--doing-soft:#dcebfb;--user:#fab219;--user-soft:#fff2d3;
--blocked:#8f8d86;--later:#dcdad3;--later-ink:#a19f98;--edge:#bdbbb3;--focus:#2a78d6}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#121211;--surface:#1a1a19;--surface-2:#232321;--border:#33322f;--text:#f0efec;--text-2:#c3c2b7;--muted:#9a998f;
--good-soft:#16301a;--doing:#3987e5;--doing-soft:#162c48;--user-soft:#3a2e10;--blocked:#8a897f;--later:#3a3936;--later-ink:#6f6e68;--edge:#4f4e49}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 "Segoe UI","Microsoft JhengHei","Noto Sans TC",system-ui,sans-serif}
main{max-width:1500px;margin:0 auto;padding:24px 20px 48px}
header{display:flex;flex-wrap:wrap;align-items:baseline;gap:8px 20px;margin-bottom:16px}
h1{font-size:24px;margin:0}
.meta{color:var(--muted);font-size:13px}
.meta a{color:var(--doing)}
h2{font-size:18px;margin:0 0 4px}
.lead{color:var(--text-2);font-size:13.5px;margin:0 0 12px}
section{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:18px 20px;margin-top:16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.t-label{color:var(--text-2);font-size:13px}
.t-value{font-size:30px;font-weight:650;line-height:1.25;font-variant-numeric:tabular-nums}
.t-value small{font-size:14px;font-weight:500;color:var(--text-2)}
.t-note{color:var(--muted);font-size:12.5px}
table{width:100%;border-collapse:collapse}
th,td{text-align:left;vertical-align:top;padding:8px 10px;border-bottom:1px solid var(--border)}
th{color:var(--text-2);font-weight:600;font-size:13px}
tbody tr:last-child td{border-bottom:none}
.code{font-variant-numeric:tabular-nums;color:var(--text-2);white-space:nowrap;width:1%}
.sub{color:var(--muted);font-size:12.5px;margin-top:2px}
.empty{color:var(--muted)}
.ico{vertical-align:-3px;flex:none}
.badge{display:inline-flex;align-items:center;gap:5px;white-space:nowrap;font-size:13px;padding:1px 9px 1px 6px;border-radius:99px;border:1px solid var(--border);background:var(--surface-2)}
.badge.st-user{background:var(--user-soft);border-color:var(--user)}
.badge.st-ready{border-color:var(--doing)}
.badge.st-doing{background:var(--doing-soft);border-color:var(--doing)}
.badge.st-done{background:var(--good-soft);border-color:var(--good)}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;margin:4px 0 10px;font-size:13px;color:var(--text-2)}
.lg{display:inline-flex;align-items:center;gap:6px}
.scroll{overflow-x:auto}
.overview{display:block;margin:4px 0 16px}
.ms{cursor:default;outline:none}
.ms rect:first-child{fill:var(--surface-2);stroke:var(--border);stroke-width:1.5}
.ms:focus-visible rect:first-child{stroke:var(--focus);stroke-width:3}
.ms.n-ready rect:first-child{fill:var(--surface);stroke:var(--doing);stroke-width:2}
.ms.n-doing rect:first-child{fill:var(--doing-soft);stroke:var(--doing);stroke-width:2}
.ms.n-done rect:first-child{fill:var(--good-soft);stroke:var(--good);stroke-width:2}
.ms.n-parked rect:first-child,.ms.n-later rect:first-child{stroke-dasharray:5 4}
.ms-id{font-size:15px;font-weight:700;fill:var(--text-2)}
.ms-name{font-size:15px;font-weight:700;fill:var(--text)}
.ms-meta{font-size:12.5px;fill:var(--text-2)}
.track{fill:var(--later)}
.fill{fill:var(--good)}
.ms-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.ms-card{border:1px solid var(--border);border-radius:10px;padding:12px 14px;background:var(--surface)}
.ms-head{display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.ms-head .sub{margin:0 0 0 auto}
.goal{color:var(--text-2);font-size:13px;margin:4px 0 6px}
.steps{list-style:none;margin:0;padding:0}
.steps li{display:flex;align-items:baseline;gap:6px;padding:4px 0;border-top:1px dashed var(--border);font-size:13.5px}
.steps li .ico{align-self:center}
.steps li b{font-variant-numeric:tabular-nums;min-width:30px}
.steps .nm{flex:1}
.steps .wait{color:var(--muted);font-size:12px;white-space:nowrap}
.steps li.st-blocked .nm,.steps li.st-parked .nm,.steps li.st-later .nm{color:var(--text-2)}
details{margin-top:16px;background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 20px}
summary{cursor:pointer;font-weight:600;font-size:16px}
.graph-wrap{overflow-x:auto;margin-top:10px}
.graph{display:block}
.wave-label{font-size:12.5px;fill:var(--text-2);font-weight:700}
.edge{fill:none;stroke:var(--edge);stroke-width:1.5;transition:opacity .15s}
.edge.hi{stroke:var(--doing);stroke-width:2.2;marker-end:url(#arr-hi)}
.graph.focus .edge:not(.hi){opacity:.15}
.graph.focus .node:not(.hi){opacity:.35}
.node rect{fill:var(--surface-2);stroke:var(--border);stroke-width:1.2}
.node{cursor:pointer;outline:none}
.node:focus-visible rect{stroke:var(--focus);stroke-width:3}
.n-done rect{fill:var(--good-soft);stroke:var(--good)}
.n-doing rect{fill:var(--doing-soft);stroke:var(--doing);stroke-width:2}
.n-ready rect{fill:var(--surface);stroke:var(--doing);stroke-width:2}
.n-user rect{fill:var(--user-soft);stroke:var(--user);stroke-width:2}
.n-blocked rect{stroke:var(--blocked)}
.n-parked rect,.n-later rect{stroke-dasharray:4 3}
.n-code{font-size:13px;font-weight:700;fill:var(--text)}
.n-name{font-size:12px;fill:var(--text-2)}
#tip{position:fixed;z-index:9;pointer-events:none;max-width:380px;background:var(--surface);color:var(--text);border:1px solid var(--border);
box-shadow:0 6px 20px rgba(0,0,0,.18);border-radius:8px;padding:8px 11px;font-size:13px;line-height:1.5;display:none}
footer{color:var(--muted);font-size:12.5px;margin-top:18px}
code{font-family:Consolas,"Cascadia Mono",monospace;font-size:12.5px;background:var(--surface-2);padding:1px 5px;border-radius:4px}
</style></head><body><main>
<header><h1>CAN-FL 碩論規劃</h1><span class="meta">產生於 __GENERATED__・資料來源 Markplane（<code>.markplane/</code>）・<a href="__MP__/roadmap" target="_blank" rel="noopener">開啟 Markplane</a>・提案見 <code>docs/proposal.md</code></span></header>
<div class="tiles">__TILES__</div>
<section id="user"><h2>等你處理</h2><p class="lead">這些事要你決定或提供；卡住的小項寫在最右欄。</p>__USER__</section>
<section id="road"><h2>__NG__ 個 Part</h2><p class="lead">由左到右，同一欄可以同時做；箭頭表示前一項做完，後一項才開始（寫在每個大項的「要先完成」）。滑過大項看它要做什麼。先在單機把模型練對（1、2），再接平台（4）；5 車隊環境有空就做。</p>
<div class="legend">__LEGEND__</div><div class="scroll">__ROAD__</div></section>
<details id="graph"><summary>展開 __NT__ 個小項的依賴圖（按 Part 分欄）</summary>
<p class="lead">滑過或用 Tab 選一個小項，會標出它的上下游；點一下在 Markplane 打開（要先開 Markplane）。</p>
<div class="legend">__LEGEND__</div><div class="graph-wrap">__GRAPH__</div></details>
<footer>任務有變動時，在 repo 資料夾執行 <code>python scripts/plan_dashboard.py --open</code> 重新產生。狀態以 Markplane 為準，這頁不會自動更新。</footer>
</main><div id="tip" role="tooltip"></div>
<script>
const NODES = __NODES__;
const tip = document.getElementById('tip');
function showTip(html, x, y){tip.innerHTML = html; tip.style.display = 'block';
  const r = tip.getBoundingClientRect(); let nx = x + 14, ny = y + 14;
  if (nx + r.width > innerWidth - 8) nx = x - r.width - 14; if (ny + r.height > innerHeight - 8) ny = y - r.height - 14;
  tip.style.left = nx + 'px'; tip.style.top = ny + 'px';}
function hideTip(){tip.style.display = 'none';}
function tipHtml(s){return s.split('｜').map((p, i) => i ? p : '<b>' + p + '</b>').join('<br>');}
document.querySelectorAll('[data-tip]').forEach(el => {
  el.addEventListener('mousemove', e => showTip(tipHtml(el.dataset.tip), e.clientX, e.clientY));
  el.addEventListener('mouseleave', hideTip);
  el.addEventListener('focus', () => {const r = el.getBoundingClientRect(); showTip(tipHtml(el.dataset.tip), r.right, r.top);});
  el.addEventListener('blur', hideTip);
});
const svg = document.querySelector('svg.graph');
function chain(id, key, seen){(NODES[id][key] || []).forEach(n => {if (!seen.has(n)) {seen.add(n); chain(n, key, seen);}}); return seen;}
function focusNode(id, x, y){
  const up = chain(id, 'deps', new Set()), down = chain(id, 'blocks', new Set()), all = new Set([id, ...up, ...down]);
  svg.classList.add('focus');
  svg.querySelectorAll('.node').forEach(n => n.classList.toggle('hi', all.has(n.dataset.id)));
  svg.querySelectorAll('.edge').forEach(e => e.classList.toggle('hi', all.has(e.dataset.from) && all.has(e.dataset.to) && (up.has(e.dataset.from) || e.dataset.from === id || down.has(e.dataset.to))));
  const n = NODES[id];
  showTip('<b>' + n.code + ' ' + n.name + '</b><br>狀態：' + n.state + '<br>還在等：' + n.waiting + '<br>完成後可以開始：' + n.next, x, y);
}
function clearFocus(){svg.classList.remove('focus'); svg.querySelectorAll('.hi').forEach(e => e.classList.remove('hi')); hideTip();}
svg.querySelectorAll('.node').forEach(g => {
  g.addEventListener('mousemove', e => focusNode(g.dataset.id, e.clientX, e.clientY));
  g.addEventListener('mouseleave', clearFocus);
  g.addEventListener('focus', () => {const r = g.getBoundingClientRect(); focusNode(g.dataset.id, r.right, r.top);});
  g.addEventListener('blur', clearFocus);
});
</script></body></html>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "plan-dashboard.html")
    ap.add_argument("--open", action="store_true", help="產生後用瀏覽器打開")
    args = ap.parse_args(argv)
    args.out.write_text(build(args.repo), encoding="utf-8")
    print(f"儀表板在 {args.out}")
    if args.open:
        webbrowser.open(args.out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
