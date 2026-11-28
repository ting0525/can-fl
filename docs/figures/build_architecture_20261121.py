"""Build an editable draw.io architecture and matching PNG previews (no data required)."""
from pathlib import Path
import html
import math
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
FONT = "C:/Windows/Fonts/msjh.ttc"
BOLD = "C:/Windows/Fonts/msjhbd.ttc"
pages = []


def page(name, height=1180):
    p = {"name": name, "w": 1680, "h": height, "items": []}
    pages.append(p)
    return p


def box(p, id, xy, title, body=(), color="blue", planned=False, group=False):
    palette = {
        "blue": ("#EDF4FE", "#3B6BA5"),
        "green": ("#EAF6F0", "#34745C"),
        "orange": ("#FFF4E6", "#B9782E"),
        "purple": ("#F3EEFA", "#8063A1"),
        "gray": ("#F4F6F8", "#7A8795"),
    }
    fill, stroke = palette[color]
    p["items"].append(dict(kind="box", id=id, xy=xy, title=title, body=list(body),
                           fill=fill, stroke=stroke, planned=planned, group=group))


def text(p, id, xy, lines, size=22, color="#24364B", bold=False):
    p["items"].append(dict(kind="text", id=id, xy=xy, lines=lines, size=size,
                           color=color, bold=bold))


def edge(p, id, source, target, points, label="", at=None, color="#3B6BA5", both=False):
    p["items"].append(dict(kind="edge", id=id, source=source, target=target,
                           points=points, label=label, at=at, color=color, both=both))


p = page("01 整體系統架構")
text(p, "title", (40, 22, 1600, 52), ["車用 CAN 入侵偵測聯邦學習平台"], 34, bold=True)
text(p, "subtitle", (40, 82, 1600, 38), ["系統目標架構｜以 2026-11-21 快照為準｜RQ1 平台韌性 · RQ2 知識傳遞 · RQ3 車端持續偵測"], 21)
box(p, "dataarea", (40, 150, 300, 400), "研究資料｜ROAD", color="gray", group=True)
box(p, "public", (60, 225, 260, 145), "雲端公開資料", ["正常窗口：訓練老師", "正常＋攻擊：知識包", "真實攻擊標籤僅供", "選設定、評估與上限對照"], "gray")
text(p, "data_note", (60, 402, 260, 115), ["輸入：ID＋8 bytes", "＋同 ID 時間間隔", "不解碼訊號／不需 DBC"], 21)
box(p, "cloud", (390, 150, 1250, 400), "雲端服務｜主機一 fl-cloud（部署目標）", group=True)
box(p, "teacher", (430, 225, 300, 130), "ModernBERT 老師", ["僅以正常報文做 MLM 適應", "輸出連續異常分數", "已完成多組老師實驗"], "green")
box(p, "pack", (430, 425, 300, 100), "知識包", ["公開窗口＋老師分數＋版本", "新老師的產包方式待定"], "green", planned=True)
box(p, "global", (835, 225, 280, 130), "全域學生模型 v(t)", ["初始模型 v0", "聚合後保留每個版本", "供車隊下載與事後評估"], planned=True)
box(p, "store", (835, 425, 280, 100), "模型／知識包倉庫", ["版本號 · SHA-256", "模型、知識包、各車更新"], planned=True)
box(p, "coord", (1220, 225, 380, 130), "聯邦協調器｜RQ1", ["輪次、截止時間、心跳", "版本檢查／拒收過時更新", "弱設備依剩餘時間減少工作"], "orange", planned=True)
box(p, "agg", (1220, 425, 380, 100), "FedAvg 聚合", ["依各車持有的本地樣本數加權", "本輪無更新：版本保持不變"], "orange", planned=True)
edge(p, "d_teacher", "public", "teacher", [(320, 280), (430, 280)], "正常資料", (375, 250))
edge(p, "teacher_pack", "teacher", "pack", [(580, 355), (580, 425)], "離線打分", (580, 390), "#34745C")
edge(p, "pack_store", "pack", "store", [(730, 467), (835, 467)])
edge(p, "global_store", "global", "store", [(975, 355), (975, 425)], "保存版本", (975, 390))
edge(p, "coord_agg", "coord", "agg", [(1410, 355), (1410, 425)], "截止／收齊後聚合", (1410, 390), "#B9782E")
edge(p, "agg_global", "agg", "global", [(1250, 425), (1250, 370), (1080, 370), (1080, 355)], "產生 v(t+1)", (1165, 370))
edge(p, "store_agg", "store", "agg", [(1115, 475), (1220, 475)], "各車更新", (1167, 505))

box(p, "evalarea", (40, 660, 300, 380), "實驗與驗證", color="purple", group=True)
text(p, "evaltext", (62, 733, 256, 265), ["RQ1｜斷線、晚到、加入", "達標時間／追上時間", "車隊平均 F1", "", "RQ2｜有／無蒸餾", "資料少、Non-IID、未見攻擊", "", "RQ3｜背景訓練、換模型", "延遲／吞吐／漏窗／告警"], 20)
box(p, "fleet", (390, 660, 1250, 380), "車隊｜主機二 fl-fleet · K8s 模擬 10 台車（規劃中）", color="orange", group=True)
box(p, "replay", (430, 740, 300, 105), "車端 CAN 流量", ["實驗時依時間戳重播 ROAD", "正式流程持續接收報文"], "gray", planned=True)
box(p, "agent", (835, 740, 280, 105), "車端代理", ["心跳／讀狀態／下載／上傳", "校驗檔案與快取知識包"], "orange", planned=True)
box(p, "train", (1220, 740, 380, 105), "本地訓練｜小 Transformer", ["正常資料自監督＋模仿老師分數", "只上傳學生權重與訓練統計"], "orange", planned=True)
box(p, "detect", (835, 910, 280, 90), "持續偵測｜RQ3", ["窗口 → 分數 → 告警", "背景載入新模型後切換"], "purple", planned=True)
box(p, "local", (1220, 910, 380, 90), "每台車自己的正常資料", ["本地資料不出車", "假設資料來自可信的正常期間"], "gray", planned=True)
text(p, "replaynote", (430, 905, 300, 95), ["各車結構相同", "CPU 配額：1／0.5／0.25", "學生設計與延遲目標待定"], 20)
edge(p, "download", "store", "agent", [(975, 525), (975, 740)], "HTTP：下載模型／知識包；上傳模型更新", (975, 625), both=True)
edge(p, "control", "coord", "agent", [(1540, 355), (1540, 590), (1155, 590), (1155, 775), (1115, 775)], "HTTP 控制：心跳／輪次狀態", (1330, 590), "#B9782E", both=True)
edge(p, "agent_train", "agent", "train", [(1115, 820), (1220, 820)], "模型、知識包／訓練更新", (1167, 857), "#B9782E", both=True)
edge(p, "local_train", "local", "train", [(1410, 910), (1410, 845)], "本地學習", (1410, 880), "#7A8795")
edge(p, "agent_detect", "agent", "detect", [(975, 845), (975, 910)], "切換新模型", (975, 878), "#8063A1")
edge(p, "stream", "replay", "detect", [(730, 790), (780, 790), (780, 955), (835, 955)], "報文窗口", (780, 885), "#8063A1")
text(p, "legend", (40, 1070, 1600, 35), ["圖例｜實線框：已有實驗或既有資料　虛線框：規劃／待定稿　藍線：模型與檔案　橙線：聯邦控制　紫線：偵測"], 20)
text(p, "limits", (40, 1114, 1600, 35), ["範圍｜先做 HTTP；IoTtalk 後接。只主張原始 CAN 資料不出車；尚未證明整體蒸餾、平台韌性或車端即時性。"], 20)

p = page("02 老師與知識包流程", 1210)
text(p, "title", (40, 22, 1600, 52), ["老師模型：資料、訓練、評分與知識包"], 34, bold=True)
text(p, "subtitle", (40, 82, 1600, 38), ["僅以正常資料更新老師參數；含攻擊的開發集仍用於選設定｜新老師 scr-data 尚待正式採用與產包定稿"], 21)
box(p, "source", (40, 150, 1600, 240), "① ROAD 前處理與 v2 切分", color="gray", group=True)
box(p, "raw", (65, 220, 300, 125), "原始 CAN 紀錄", ["candump ＋ capture metadata", "時間／ID／payload → 報文表", "依區間、ID、payload 標攻擊"], "gray")
box(p, "segments", (435, 220, 300, 125), "切片段與計算間隔", ["超過 1 秒空檔切開", "同 ID 間隔只依過去報文", "分組後才切 128 條窗口"], "gray")
box(p, "split", (805, 220, 365, 125), "正常錄製：15 秒塊分組", ["公開 15%／驗證 5%", "本地 60%／測試 20%", "依片段取整後分配；同錄製內留出"], "gray")
box(p, "paired", (1240, 220, 375, 125), "攻擊錄製：整檔分組", ["公開／驗證／測試", "注入與偽裝版配對同組", "冷卻液僅有一組，只進測試"], "gray")
edge(p, "raw_seg", "raw", "segments", [(365, 282), (435, 282)])
edge(p, "seg_split", "segments", "split", [(735, 282), (805, 282)])
edge(p, "seg_attacks", "segments", "paired", [(585, 345), (585, 368), (1427, 368), (1427, 345)], "攻擊錄製及其偽裝版", (1030, 368), "#7A8795")

box(p, "training", (40, 440, 760, 305), "② 老師訓練｜已實作", color="green", group=True)
box(p, "normal", (65, 515, 300, 125), "公開組正常錄製", ["scr-data：28,909 個窗口", "僅正常 CAN 更新模型參數", "攻擊窗口不進 MLM 訓練"], "green")
box(p, "mlm", (435, 515, 335, 125), "ModernBERT-base 適應", ["原 tokenizer／預訓練權重", "128 條拆 4 段，各讀 32 條", "整條報文遮蓋約 15%"], "green")
text(p, "train_cfg", (65, 675, 705, 40), ["1.5 epoch · AdamW · lr 1e-4 · batch 16 × 累積 4"], 20)
edge(p, "normal_mlm", "normal", "mlm", [(365, 577), (435, 577)], "MLM", (400, 550), "#34745C")

box(p, "scoring", (850, 440, 790, 305), "③ 推論與異常分數｜已實作", color="blue", group=True)
box(p, "mask", (875, 515, 330, 125), "分組遮蓋 × 8", ["每次遮報文編號的一組", "每條報文都被評分一次", "四段分開讀，跨段無 attention"], "blue")
box(p, "nll", (1275, 515, 335, 125), "報文 NLL → 窗口分數", ["每條報文：詞元 NLL 平均", "窗口：最高 5 條報文平均", "分數越高越可疑；不是機率"], "blue")
text(p, "score_input", (875, 675, 735, 40), ["文字格式：0350 05 28 84 66 6d 00 00 a2 10（末欄為間隔 ms）"], 19)
edge(p, "mlm_mask", "mlm", "mask", [(770, 577), (875, 577)], "老師權重", (822, 550))
edge(p, "mask_nll", "mask", "nll", [(1205, 577), (1275, 577)])

box(p, "validation", (40, 800, 760, 305), "④ 評估分工｜三份資料用途不同", color="purple", group=True)
text(p, "valdetails", (65, 870, 705, 200), ["開發集：1,000 正常＋760 攻擊 → 選設定", "校準集：其餘 8,334 正常 → 設定凍結後取 q99", "測試集：1,000 正常＋2,090 攻擊 → 報最終結果", "", "三種子 AUROC 0.948 ± 0.002；校準門檻測試 FPR 2.1%", "低誤報率診斷點與實際校準門檻結果分開報告"], 21)
box(p, "knowledge", (850, 800, 790, 305), "⑤ 知識包 → 車端學生｜新方案待定稿", color="orange", group=True)
box(p, "pack", (875, 875, 330, 125), "公開窗口＋老師分數", ["保留原始報文及來源版本", "一般蒸餾不提供真實攻擊標籤", "標籤僅供研究評估／上限對照"], "orange", planned=True)
box(p, "student", (1275, 875, 335, 125), "車端小 Transformer", ["本地正常資料：自監督", "公開知識包：模仿老師分數", "分數回歸／排序等方式待定"], "orange", planned=True)
edge(p, "nll_pack", "nll", "pack", [(1442, 640), (1442, 775), (1040, 775), (1040, 875)], "對公開窗口打分；新老師需討論交叉擬合", (1240, 775), "#34745C")
edge(p, "pack_student", "pack", "student", [(1205, 937), (1275, 937)])
text(p, "packnote", (875, 1030, 735, 48), ["交叉擬合：每組正常窗口由未用它訓練的老師打分；K 值與產包流程待定。"], 19)
text(p, "footer", (40, 1140, 1600, 45), ["注意｜本圖描述目前研究設計；現有 pack 程式尚未實作新老師的交叉擬合。學生、蒸餾與聯邦平台尚未完成。"], 20)


def drawio():
    root = ET.Element("mxfile", host="app.diagrams.net", agent="CAN-FL architecture", version="24.7.17")
    for n, p in enumerate(pages):
        diagram = ET.SubElement(root, "diagram", id=f"canfl-{n}", name=p["name"])
        model = ET.SubElement(diagram, "mxGraphModel", dx="1680", dy=str(p["h"]), grid="1", gridSize="10", guides="1", tooltips="1", connect="1", arrows="1", fold="1", page="1", pageScale="1", pageWidth="1680", pageHeight=str(p["h"]), math="0", shadow="0")
        cells = ET.SubElement(model, "root")
        ET.SubElement(cells, "mxCell", id="0")
        ET.SubElement(cells, "mxCell", id="1", parent="0")
        lookup = {i["id"]: i for i in p["items"] if i["kind"] != "edge"}
        # Edges come after containers but before foreground cards in the preview;
        # in draw.io connections remain attached to cards and manually routed.
        for i in p["items"]:
            if i["kind"] == "edge":
                pts = i["points"]
                s, t = lookup[i["source"]]["xy"], lookup[i["target"]]["xy"]
                ex, ey = (pts[0][0]-s[0])/s[2], (pts[0][1]-s[1])/s[3]
                ix, iy = (pts[-1][0]-t[0])/t[2], (pts[-1][1]-t[1])/t[3]
                style = f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor={i['color']};strokeWidth=2;endArrow=block;endFill=1;exitX={ex};exitY={ey};entryX={ix};entryY={iy};exitPerimeter=0;entryPerimeter=0;"
                if i["both"]:
                    style += "startArrow=block;startFill=1;"
                c = ET.SubElement(cells, "mxCell", id=i["id"], value="", style=style, edge="1", parent="1", source=i["source"], target=i["target"])
                geom = ET.SubElement(c, "mxGeometry", relative="1", **{"as":"geometry"})
                if len(pts) > 2:
                    arr = ET.SubElement(geom, "Array", **{"as":"points"})
                    for x,y in pts[1:-1]:
                        ET.SubElement(arr, "mxPoint", x=str(x), y=str(y))
                if i["label"]:
                    x,y = i["at"]
                    labelw = ImageFont.truetype(FONT, 17).getlength(i["label"]) + 12
                    textcell(cells, i["id"]+"_label", (x-labelw/2,y-17,labelw,34), [i["label"]], 17, i["color"], False, background=True)
            elif i["kind"] == "text":
                textcell(cells, i["id"], i["xy"], i["lines"], i["size"], i["color"], i["bold"])
            else:
                style = f"rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor={i['fill']};strokeColor={i['stroke']};strokeWidth=2;fontFamily=Microsoft JhengHei;fontColor=#24364B;fontSize=19;"
                if i["planned"]:
                    style += "dashed=1;dashPattern=6 4;"
                if i["group"]:
                    style += "verticalAlign=top;align=left;spacingTop=18;spacingLeft=20;fontStyle=1;fontSize=23;"
                    val = html.escape(i["title"])
                else:
                    val = '<b style="font-size:23px">'+html.escape(i["title"])+"</b>" + ''.join('<br>'+html.escape(z) for z in i["body"])
                c=ET.SubElement(cells,"mxCell",id=i["id"],value=val,style=style,vertex="1",parent="1")
                x,y,w,h=i["xy"]
                ET.SubElement(c,"mxGeometry",x=str(x),y=str(y),width=str(w),height=str(h),**{"as":"geometry"})
    path = OUT / "can-fl-architecture-20261121.drawio"
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def textcell(root, id, xy, lines, size, color, bold, background=False):
    style=f"text;html=1;whiteSpace=wrap;align={'center' if background else 'left'};verticalAlign=middle;fontFamily=Microsoft JhengHei;fontSize={size};fontColor={color};fontStyle={1 if bold else 0};"
    if background:
        style += "fillColor=#FFFFFF;strokeColor=none;"
    c=ET.SubElement(root,"mxCell",id=id,value="<br>".join(html.escape(z) for z in lines),style=style,vertex="1",parent="1")
    x,y,w,h=xy
    ET.SubElement(c,"mxGeometry",x=str(x),y=str(y),width=str(w),height=str(h),**{"as":"geometry"})


def render(p, n):
    scale=2
    im=Image.new("RGB", (p["w"]*scale,p["h"]*scale),"white")
    d=ImageDraw.Draw(im)
    def font(size,bold=False): return ImageFont.truetype(BOLD if bold else FONT,int(size*scale))
    def line(points, color, width=2): d.line([(int(x*scale),int(y*scale)) for x,y in points],fill=color,width=width*scale)
    def words(lines, xy, size, color="#24364B", bold=False, center=False):
        x,y,w,h=xy
        step=size*1.47
        top=y+(h-step*len(lines))/2
        for k,s in enumerate(lines):
            f=font(size,bold)
            xx=x+(w-d.textlength(s,font=f)/scale)/2 if center else x
            d.text((int(xx*scale),int((top+k*step)*scale)),s,font=f,fill=color)
    for i in p["items"]:
        if i["kind"] != "box": continue
        x,y,w,h=i["xy"]
        d.rounded_rectangle((x*scale,y*scale,(x+w)*scale,(y+h)*scale),radius=12*scale,fill=i["fill"],outline=i["stroke"] if not i["planned"] else None,width=2*scale)
        if i["planned"]:
            for a,b in [((x+10,y),(x+w-10,y)),((x+10,y+h),(x+w-10,y+h)),((x,y+10),(x,y+h-10)),((x+w,y+10),(x+w,y+h-10))]:
                length=math.dist(a,b)
                for v in range(0,int(length),14):
                    pts=[(a[0]+(b[0]-a[0])*t/length,a[1]+(b[1]-a[1])*t/length) for t in (v,min(v+8,length))]
                    line(pts,i["stroke"])
        if i["group"]:
            words([i["title"]],(x+20,y+12,w-35,40),23,bold=True)
        else:
            total=34+len(i["body"])*28
            yy=y+(h-total)/2
            words([i["title"]],(x+10,yy,w-20,34),23,bold=True,center=True)
            words(i["body"],(x+10,yy+36,w-20,len(i["body"])*28),19,center=True)
    for i in p["items"]:
        if i["kind"] != "edge": continue
        pts=i["points"]
        line(pts,i["color"])
        for a,b in [(pts[-2],pts[-1])]+([(pts[1],pts[0])] if i["both"] else []):
            angle=math.atan2(b[1]-a[1],b[0]-a[0])
            tri=[b,(b[0]-12*math.cos(angle-.5),b[1]-12*math.sin(angle-.5)),(b[0]-12*math.cos(angle+.5),b[1]-12*math.sin(angle+.5))]
            d.polygon([(int(x*scale),int(y*scale)) for x,y in tri],fill=i["color"])
        if i["label"]:
            x,y=i["at"]
            f=font(17)
            tw=d.textlength(i["label"],font=f)/scale
            d.rectangle(((x-tw/2-5)*scale,(y-15)*scale,(x+tw/2+5)*scale,(y+15)*scale),fill="white")
            words([i["label"]],(x-tw/2,y-16,tw,32),17,i["color"],center=True)
    for i in p["items"]:
        if i["kind"]=="text": words(i["lines"],i["xy"],i["size"],i["color"],i["bold"])
    path=OUT/f"can-fl-architecture-20261121-{n+1}.png"
    im.save(path)
    return path


if __name__ == "__main__":
    result = drawio()
    tree = ET.parse(result)
    diagrams = tree.getroot().findall("diagram")
    assert len(diagrams) == 2
    for diagram in diagrams:
        cells = diagram.findall(".//mxCell")
        ids = [c.get("id") for c in cells]
        assert len(ids) == len(set(ids))
        for cell in cells:
            if cell.get("edge") == "1":
                assert cell.get("source") in ids and cell.get("target") in ids
    print(result)
    print("Validated: 2 pages, unique IDs, valid connectors.")
    for n,p in enumerate(pages): print(render(p,n))
