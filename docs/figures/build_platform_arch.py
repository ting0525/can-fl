"""產生平台架構圖的 draw.io XML。

用法：python build_platform_arch.py platform-architecture.drawio
再用 draw.io 匯出成 PNG（指令見 docs/architecture.md）。
"""
import html
import sys

OUT = sys.argv[1]

cells = []


def esc(s):
    return html.escape(s, quote=True)


def lines(title, *rest, bold=True):
    head = f"<b>{title}</b>" if bold else title
    return "<br>".join([head, *rest])


C_STYLE = ("swimlane;startSize=30;html=1;whiteSpace=wrap;fontStyle=1;fontSize=14;rounded=1;arcSize=2;"
           "fillColor={hdr};swimlaneFillColor={body};strokeColor={stroke};strokeWidth=1.5;align=left;spacingLeft=10;")
NEW = "rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F5E9;strokeColor=#2E7D32;strokeWidth=2;fontSize=12;arcSize=8;"
OLD = "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#757575;fontSize=12;arcSize=8;"
IOT = "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFF3E0;strokeColor=#E07B00;strokeWidth=2;fontSize=12;arcSize=8;"
TEXT = "text;html=1;whiteSpace=wrap;align=left;verticalAlign=top;fontSize=11;fontColor=#555555;"

E_BASE = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;fontSize=11;labelBackgroundColor=#FFFFFF;"
E_CTRL = E_BASE + "strokeColor=#E07B00;strokeWidth=2;fontColor=#B35F00;endArrow=block;endFill=1;"
E_HTTP = E_BASE + "strokeColor=#1F6FD1;strokeWidth=2;fontColor=#1F5FB0;endArrow=block;endFill=1;"
E_DATA = E_BASE + "strokeColor=#9E9E9E;strokeWidth=2;dashed=1;fontColor=#616161;endArrow=open;"
E_FAULT = E_BASE + "strokeColor=#C62828;strokeWidth=1.5;dashed=1;fontColor=#C62828;endArrow=open;"
E_INNER = E_BASE + "strokeColor=#424242;strokeWidth=1;fontColor=#424242;endArrow=block;endFill=1;"
BOTH = "startArrow=block;startFill=1;"

boxes = {}


def vertex(id_, x, y, w, h, value, style):
    boxes[id_] = (x, y, w, h)
    cells.append(f'<mxCell id="{id_}" value="{esc(value)}" style="{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def container(id_, x, y, w, h, title, hdr, body, stroke):
    vertex(id_, x, y, w, h, title, C_STYLE.format(hdr=hdr, body=body, stroke=stroke))


def anchor(id_, px, py):
    x, y, w, h = boxes[id_]
    return round((px - x) / w, 3), round((py - y) / h, 3)


def edge(id_, src, dst, style, label="", exit_pt=None, entry_pt=None, points=(), lx=None):
    s = style
    if exit_pt:
        ex, ey = anchor(src, *exit_pt)
        s += f"exitX={ex};exitY={ey};exitDx=0;exitDy=0;"
    if entry_pt:
        nx, ny = anchor(dst, *entry_pt)
        s += f"entryX={nx};entryY={ny};entryDx=0;entryDy=0;"
    pts = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points)
    arr = f'<Array as="points">{pts}</Array>' if points else ""
    pos = f' x="{lx}"' if lx is not None else ""
    cells.append(f'<mxCell id="{id_}" value="{esc(label)}" style="{s}" edge="1" parent="1" source="{src}" target="{dst}">'
                 f'<mxGeometry{pos} relative="1" as="geometry">{arr}</mxGeometry></mxCell>')


def legend_line(id_, y, style, text):
    cells.append(f'<mxCell id="{id_}" value="" style="{style}" edge="1" parent="1">'
                 f'<mxGeometry relative="1" as="geometry"><mxPoint x="1220" y="{y}" as="sourcePoint"/>'
                 f'<mxPoint x="1266" y="{y}" as="targetPoint"/></mxGeometry></mxCell>')
    vertex(id_ + "_t", 1276, y - 12, 390, 24, text, TEXT + "verticalAlign=middle;fontSize=12;fontColor=#333333;")


vertex("title", 20, 8, 1660, 40,
       "車用 CAN 入侵偵測聯邦學習平台：系統架構（草案，2026-10-20）",
       "text;html=1;align=left;verticalAlign=middle;fontSize=20;fontStyle=1;fontColor=#212121;")

container("c_carla", 20, 60, 330, 380, "主機三 fl-carla｜資料產生（離線）", "#E8E8E8", "#FAFAFA", "#9E9E9E")
container("c_cloud", 400, 60, 760, 360, "主機一 fl-cloud｜雲端（Windows、RTX 5060 Ti 16GB）", "#DCE8FB", "#F5F9FF", "#5B8DEF")
container("c_legend", 1200, 60, 480, 240, "圖例", "#EEEEEE", "#FFFFFF", "#9E9E9E")
container("c_fleet", 20, 650, 1240, 350, "主機二 fl-fleet｜K3s 模擬車隊（每台車一個 Pod，只用 CPU）", "#FCE9CF", "#FFFAF2", "#E0A030")
container("c_tools", 40, 700, 320, 280, "實驗工具", "#DFF0E0", "#FFFFFF", "#2E7D32")
container("c_pod1", 620, 700, 620, 280, "車輛 Pod 1（每台車結構相同）", "#FFF1DC", "#FFFFFF", "#E0A030")
container("c_phys", 1300, 650, 380, 350, "實體設備（第二階段購入）", "#EDE3F6", "#FBF8FE", "#8E6CBF")

vertex("n_carla", 40, 100, 290, 48, lines("CARLA 0.9.16 駕駛情境", "無渲染模式，只取車輛狀態"), OLD)
vertex("n_dbc", 40, 168, 290, 48, lines("DBC 編碼", "車速、轉向等狀態 → CAN 幀"), OLD)
vertex("n_attack", 40, 236, 290, 48, lines("注入攻擊", "DoS、偽裝、重放"), OLD)
vertex("n_log", 40, 304, 290, 48, lines("CAN 日誌", "帶時間戳與標註"), OLD)
vertex("t_carla", 40, 364, 290, 66, "第三階段才建這條流程；POC 先用 HCRL Car-Hacking 公開資料集。", TEXT)
edge("e_c1", "n_carla", "n_dbc", E_INNER)
edge("e_c2", "n_dbc", "n_attack", E_INNER)
edge("e_c3", "n_attack", "n_log", E_INNER)

vertex("n_agg", 560, 100, 220, 70, lines("聚合器", "FedAvg（沿用 POC 程式）"), OLD)
vertex("n_teacher", 960, 95, 190, 80, lines("老師服務", "MOMENT 微調、產生知識包", "離線批次執行"), OLD)
vertex("n_coord", 430, 270, 460, 110,
       lines("FL 協調器（新做，論文核心）",
             "發布輪次狀態：第幾輪、基礎版本、截止時間、參加名單",
             "心跳與上下線判斷｜更新收件規則｜觸發聚合"), NEW)
vertex("n_repo", 960, 270, 190, 110,
       lines("模型倉庫（新做）", "HTTP 下載與上傳", "全域模型、知識包、學生更新", "都帶版本號"), NEW)
edge("e_teacher_repo", "n_teacher", "n_repo", E_HTTP, "知識包", (1055, 175), (1055, 270))
edge("e_agg_repo", "n_agg", "n_repo", E_HTTP + BOTH, "讀更新、寫入新版本",
     (780, 135), (960, 300), [(930, 135), (930, 300)], lx=-0.55)
edge("e_coord_agg", "n_coord", "n_agg", E_INNER, "截止時觸發聚合", (670, 270), (670, 170))
edge("e_coord_repo", "n_coord", "n_repo", E_INNER, "核對版本", (890, 350), (960, 350))

vertex("n_dash", 380, 500, 180, 90, lines("監控儀表板", "IoTtalk 輸出裝置", "警報、車隊狀態、輪次進度"), OLD)
vertex("n_iot", 590, 500, 420, 90,
       lines("IoTtalk 伺服器（控制面，沿用）",
             "輪次狀態｜車輛狀態與心跳｜偵測警報",
             "POC：實驗室共用 140.114.77.93；正式實驗：自架（待定）"), IOT)
edge("e_coord_iot", "n_coord", "n_iot", E_CTRL + BOTH, "輪次狀態 ↓　車隊狀態 ↑", (700, 380), (700, 500))
edge("e_iot_dash", "n_iot", "n_dash", E_CTRL, "警報", (590, 545), (560, 545))

vertex("n_fault", 60, 740, 280, 110,
       lines("故障注入（新做）", "砍 Pod 模擬斷線", "限制 CPU、記憶體", "用 tc 加延遲與掉包"), NEW)
vertex("n_measure", 60, 865, 280, 100,
       lines("量測（新做）", "延遲、通訊量、資源使用", "收斂輪數、F1、誤報率"), NEW)

vertex("n_pod2", 390, 700, 200, 56, "<b>車輛 Pod 2</b>", OLD)
vertex("n_pod3", 390, 770, 200, 56, "<b>車輛 Pod 3</b>", OLD)
vertex("n_podn", 390, 840, 200, 56, lines("⋯ 車輛 Pod N", "約 10 台"), OLD)
vertex("t_pods", 390, 905, 200, 60, "結構和 Pod 1 相同，各自分到不同駕駛情境與攻擊（Non-IID）。", TEXT)

vertex("n_agent", 640, 740, 580, 64,
       lines("車端代理（新做）",
             "IoTtalk 裝置（DAN）＋ HTTP 客戶端：回報心跳、讀輪次狀態、下載模型、上傳更新、熱切換模型"), NEW)
vertex("n_replay", 640, 870, 170, 70, lines("CAN 重播器", "依時間戳重播日誌"), OLD)
vertex("n_detect", 850, 870, 170, 70, lines("偵測器", "學生模型即時偵測"), OLD)
vertex("n_train", 1050, 870, 170, 70, lines("本地訓練器", "背景訓練，與偵測隔離資源"), OLD)

edge("e_iot_agent", "n_iot", "n_agent", E_CTRL + BOTH, "輪次狀態 ↓　心跳、狀態、警報 ↑", (850, 590), (850, 740), lx=-0.6)
edge("e_iot_pods", "n_iot", "n_pod2", E_CTRL + BOTH, "", (620, 590), (540, 700), [(620, 672), (540, 672)])
edge("e_repo_agent", "n_repo", "n_agent", E_HTTP + BOTH, "HTTP<br>下載全域模型、知識包 ↓<br>上傳更新 ↑",
     (1150, 330), (1180, 740), [(1180, 330)])
vertex("t_data", 30, 560, 325, 40, "CAN 日誌依 Non-IID 分給各 Pod<br>（離線複製）", TEXT + "align=right;fontColor=#616161;")
edge("e_data", "n_log", "n_pod2", E_DATA, "",
     (330, 328), (440, 700), [(365, 328), (365, 625), (440, 625)])
edge("e_fault", "n_fault", "n_pod2", E_FAULT, "", (340, 770), (390, 728), [(365, 770), (365, 728)])

edge("e_rd", "n_replay", "n_detect", E_INNER, "", (810, 905), (850, 905))
edge("e_rt", "n_replay", "n_train", E_INNER, "本地資料", (725, 940), (1135, 940), [(725, 962), (1135, 962)])
edge("e_da", "n_detect", "n_agent", E_INNER + BOTH, "警報 ↑　新模型 ↓", (935, 870), (935, 804))
edge("e_ta", "n_train", "n_agent", E_INNER + BOTH, "更新 ↑　模型、知識包 ↓", (1135, 870), (1135, 804))

vertex("n_jetson", 1330, 700, 320, 60, lines("Jetson Orin Nano", "有 GPU"), OLD)
vertex("n_rpi", 1330, 780, 320, 60, lines("樹莓派 5", "只有 CPU"), OLD)
vertex("t_phys", 1330, 860, 320, 120,
       "跑同一套車端程式，連線方式和 Pod 1 相同。<br>跟模擬 Pod 一起參加訓練（混合部署）。<br>用來量真實的推理延遲與資源使用。", TEXT + "fontSize=12;")
edge("e_phys", "c_pod1", "c_phys", E_DATA.replace("#9E9E9E", "#8E6CBF") + "endArrow=none;", "同一套程式",
     (1240, 840), (1300, 840))

vertex("lg_new", 1220, 98, 46, 24, "", NEW)
vertex("lg_new_t", 1276, 98, 150, 24, "新做（平台貢獻）", TEXT + "verticalAlign=middle;fontSize=12;fontColor=#333333;")
vertex("lg_old", 1440, 98, 46, 24, "", OLD)
vertex("lg_old_t", 1496, 98, 170, 24, "沿用或 POC 已有", TEXT + "verticalAlign=middle;fontSize=12;fontColor=#333333;")
legend_line("lg_ctrl", 148, E_CTRL, "控制：經 IoTtalk（小筆資料，只留最新一筆）")
legend_line("lg_http", 178, E_HTTP, "模型與更新：HTTP")
legend_line("lg_data", 208, E_DATA, "離線資料：CAN 日誌分配到各 Pod")
legend_line("lg_fault", 238, E_FAULT, "故障注入")
legend_line("lg_inner", 268, E_INNER, "元件之間（同一台機器內）")

vertex("n_rules", 1200, 320, 480, 125,
       "<b>設計原則</b><br>"
       "• 指令是「狀態」不是「事件」：協調器持續發布最新輪次狀態，斷線回來的車直接讀最新狀態就能跟上<br>"
       "• 大檔案不走 IoTtalk：模型、知識包、更新都走 HTTP<br>"
       "• 原始 CAN 資料不離開車<br>"
       "• <font color=\"#C62828\">待驗證：多台車同時寫入 IoTtalk 時只留最新一筆，狀態和警報可能互相覆蓋</font>",
       "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFDE7;strokeColor=#F9A825;fontSize=12;align=left;"
       "verticalAlign=top;spacing=10;arcSize=4;")

xml = ('<mxfile host="drawio"><diagram name="平台架構" id="arch">'
       '<mxGraphModel dx="1700" dy="1020" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
       'fold="1" page="1" pageScale="1" pageWidth="1700" pageHeight="1020" math="0" shadow="0" adaptiveColors="auto">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + '</root></mxGraphModel></diagram></mxfile>')

with open(OUT, "w", encoding="utf-8") as f:
    f.write(xml)
print("wrote", OUT, len(cells), "cells")
