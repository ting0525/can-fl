"""Editable draw.io architecture: Cloud / FL Server / Edge (2026-11-26)."""
from pathlib import Path
import xml.etree.ElementTree as E
import html, json, math

OUT=Path(__file__).resolve().parent
NAME='can-fl-cloud-flserver-edge-20261126'
W,H=1800,1970
items=[]; boxes={}; parents={'1':(0,0)}
COL={'cloud':('#edf5ff','#517caf'),'server':('#f0edfa','#8060ac'),
     'edge':('#edf6f2','#4c8b75'),'neutral':('#ffffff','#8797a8'),
     'teacher':('#e0f1e9','#277855'),'train':('#fff4e5','#c58c3d'),
     'infer':('#e8f0ff','#527caf')}
BLUE='#2867ad';ORANGE='#bc6528';PURPLE='#8965aa';INK='#21364c'

def node(id,x,y,w,h,title,body=(),theme='neutral',parent='1',planned=False,group=False,fs=21):
    fill,stroke=COL[theme]
    items.append(dict(kind='node',id=id,x=x,y=y,w=w,h=h,title=title,body=list(body),
        fill=fill,stroke=stroke,parent=parent,planned=planned,group=group,fs=fs))
    boxes[id]=(x,y,w,h);parents[id]=(x,y)

def text(id,x,y,w,h,lines,fs=21,color=INK,bold=False,align='left',bg=None):
    items.append(dict(kind='text',id=id,x=x,y=y,w=w,h=h,lines=lines if isinstance(lines,list) else [lines],
        fs=fs,color=color,bold=bold,align=align,bg=bg))

def edge(id,src,dst,points,color='#65788c',both=False,dashed=False,width=2.5,arrow=True):
    items.append(dict(kind='edge',id=id,src=src,dst=dst,points=points,color=color,
        both=both,dashed=dashed,width=width,arrow=arrow))

text('title',60,30,1680,60,'以 ModernBERT 知識引導之車用 CAN 聯邦入侵偵測系統',34,bold=True)
text('subtitle',60,96,1680,34,'系統目標架構｜Cloud 產生知識 → FL Server 協調共同學習 → Edge 本地訓練與持續偵測',23,color='#5d7187')

node('cloud',60,160,1680,300,'01  雲端 Cloud｜Teacher 與知識產生',theme='cloud',group=True,fs=26)
node('public',95,250,280,115,'公開 CAN 資料',['正常窗口：供 Teacher 訓練','公開窗口：供知識產生'],parent='cloud',fs=20)
node('prep',440,250,260,115,'前處理與窗口',['ID＋bytes＋同 ID 間隔','128 筆窗口 → 4 × 32 筆'],parent='cloud',fs=21)
node('teacher',765,235,380,145,'ModernBERT Teacher',['正常報文 MLM 適應訓練','公開窗口分組遮蓋評分','已有實作與實驗'],theme='teacher',parent='cloud',fs=21)
node('pack',1210,235,490,145,'Teacher 知識包',['公開報文窗口＋異常分數','Teacher／資料版本資訊','新候選模型的產包方式待定'],parent='cloud',planned=True,fs=21)
edge('cloud1','public','prep',[(375,307),(440,307)])
edge('cloud2','prep','teacher',[(700,307),(765,307)])
edge('cloud3','teacher','pack',[(1145,307),(1210,307)],color='#277855')
text('cloudnote',95,405,1560,28,'Teacher 留在雲端；只用正常錄製更新參數。Teacher 本身不參與 FedAvg。',20,color='#47647e')

node('server',60,555,1680,425,'02  FL Server｜知識分發、聯邦協調與全域學生模型管理',theme='server',group=True,fs=26)
node('packrepo',95,650,350,140,'知識包管理',['接收雲端 Teacher 知識包','提供各 Edge 下載','版本號與完整性檢查'],parent='server',planned=True,fs=21)
node('coordinator',650,650,470,140,'聯邦協調器',['輪次／截止時間／心跳','接收更新、檢查基底版本','依剩餘時間安排本地工作'],parent='server',planned=True,fs=21)
node('fedavg',1320,650,380,140,'FedAvg 聚合器',['聚合各 Edge 學生參數','依本地樣本數加權','本輪無更新：保持版本'],parent='server',planned=True,fs=21)
node('global',1320,850,380,90,'全域學生模型倉庫',['保存 v₀、v₁、… 並提供下載'],parent='server',planned=True,fs=21)
text('srvnote',600,850,570,75,['只聚合小型 Transformer 學生參數。','Teacher 分數透過知識包傳遞。'],21,color='#66577d')
edge('packupload','pack','packrepo',[(1455,380),(1455,505),(1720,505),(1720,625),(270,625),(270,650)],BLUE)
text('packupload-label',1100,477,320,36,'① Teacher 知識包',22,BLUE,bg='#ffffff',align='center')
edge('accepted','coordinator','fedavg',[(1120,720),(1320,720)],ORANGE)
text('accepted-label',1130,675,180,36,'接受的學生更新',19,ORANGE,align='center')
edge('newglobal','fedavg','global',[(1510,790),(1510,850)],BLUE)
text('newglobal-label',1535,805,170,30,'產生 v(t+1)',19,BLUE,bg='#f0edfa')

# Shared communication trunks; the junction points are explicit editable nodes.
for id,x,y in [('download-left',270,1040),('download-end',1510,1040),('upload-left',495,1100),('upload-right',1580,1100)]:
    node(id,x-3,y-3,6,6,'',theme='neutral',fs=1)
edge('packdown','packrepo','download-left',[(270,790),(270,1040)],BLUE,arrow=False)
edge('modeldown','global','download-end',[(1510,940),(1510,1040)],BLUE,arrow=False)
edge('downbus','download-left','download-end',[(270,1040),(1510,1040)],BLUE,arrow=False)
edge('upbus','upload-left','upload-right',[(495,1100),(1580,1100)],ORANGE,arrow=False)
edge('upserver','upload-right','coordinator',[(1580,1100),(1190,1100),(1190,755),(1120,755)],ORANGE)
text('down-label',350,991,840,36,'② 下發：知識包＋全域學生模型',22,BLUE,bg='#ffffff')
text('up-label',605,1063,815,36,'③ 上傳：學生參數＋訓練摘要（原始 CAN 不上傳）',21,ORANGE,bg='#ffffff')

node('edge',60,1170,1680,650,'03  Edge 端',theme='edge',group=True,fs=26)
node('car1',90,1255,760,520,'車輛 1｜展開內部流程',theme='edge',parent='edge',group=True,fs=23)
node('agent1',120,1320,700,65,'Edge Agent｜同步輪次、下載、上傳、訓練安排與版本管理',parent='car1',planned=True,fs=20)
node('local1',120,1435,205,85,'本地 CAN 報文',['訓練資料僅正常流量'],parent='car1',fs=19)
node('pre1',400,1435,200,85,'前處理／窗口',['ID＋bytes＋間隔'],parent='car1',planned=True,fs=19)
node('infer1',150,1580,300,95,'線上異常偵測',['目前使用的學生模型','小型 Transformer'],theme='infer',parent='car1',planned=True,fs=20)
node('train1',510,1580,300,95,'背景本地訓練',['本地正常資料自監督','＋模仿 Teacher 分數'],theme='train',parent='car1',planned=True,fs=20)
node('alert1',150,1720,300,40,'異常分數／警示',parent='car1',planned=True,fs=19)
node('switch1',510,1720,300,40,'新模型載入與切換',parent='car1',planned=True,fs=19)
edge('can-pre','local1','pre1',[(325,1477),(400,1477)])
edge('pre-infer','pre1','infer1',[(460,1520),(460,1550),(300,1550),(300,1580)])
edge('pre-train','pre1','train1',[(600,1477),(660,1477),(660,1580)])
text('infer-input',145,1522,240,27,'線上報文窗口',18,color='#486d9a',bg='#edf6f2')
text('train-input',670,1500,155,54,['正常訓練','窗口'],17,color='#996e2d',bg='#edf6f2')
edge('infer-alert','infer1','alert1',[(300,1675),(300,1720)],BLUE)
edge('agenttrain','agent1','train1',[(760,1385),(760,1580)],BLUE)
text('agenttrain-label',644,1400,180,27,'知識包／起始權重',16,BLUE,bg='#edf6f2')
edge('train-agent','train1','agent1',[(810,1627),(830,1627),(830,1410),(800,1410),(800,1385)],ORANGE)
text('upload-local-label',787,1490,50,75,['參','數','↑'],17,ORANGE,bg='#edf6f2',align='center')
edge('agent-switch','agent1','switch1',[(820,1352),(845,1352),(845,1740),(810,1740)],BLUE,dashed=True)
edge('switch-infer','switch1','infer1',[(510,1740),(480,1740),(480,1627),(450,1627)],BLUE,dashed=True)

for k,x,title in [(2,920,'車輛 2'),(3,1370,'車輛 N')]:
    p=f'car{k}';node(p,x,1255,340,520,title,theme='edge',parent='edge',group=True,fs=23)
    node(f'agent{k}',x+20,1320,300,65,'Edge Agent',parent=p,planned=True,fs=21)
    node(f'local{k}',x+20,1435,300,85,'本地 CAN 資料',['原始資料保留在車端'],parent=p,fs=20)
    node(f'student{k}',x+20,1580,300,95,'小型 Transformer',['背景訓練 ∥ 線上偵測'],parent=p,planned=True,fs=20)
    node(f'alert{k}',x+20,1720,300,40,'異常分數／警示',parent=p,planned=True,fs=19)
    edge(f'data{k}',f'local{k}',f'student{k}',[(x+170,1520),(x+170,1580)])
    edge(f'alertflow{k}',f'student{k}',f'alert{k}',[(x+170,1675),(x+170,1720)],BLUE)
    edge(f'agentloop{k}',f'agent{k}',f'student{k}',[(x+315,1385),(x+325,1385),(x+325,1627),(x+320,1627)],PURPLE,both=True,dashed=True)

text('ellipsis',1270,1490,90,60,'…',40,color='#678474',align='center')
for k,down,up,p in [(1,425,495,'car1'),(2,1055,1125,'car2'),(3,1510,1580,'car3')]:
    edge(f'download{k}',None,p,[(down,1040),(down,1255)],BLUE)
    edge(f'upload{k}',p,None,[(up,1255),(up,1100)],ORANGE)

# Separate control path shown once; it applies to every Edge Agent.
edge('control','coordinator','agent1',[(650,760),(565,760),(565,1150),(875,1150),(875,1352),(820,1352)],PURPLE,both=True,dashed=True)
text('control-label',580,1120,815,32,'④ 控制／狀態：輪次、版本、截止時間、心跳（適用所有 Edge）',19,PURPLE,bg='#ffffff')
text('privacy',90,1850,1670,36,'資料邊界：本地原始 CAN 不離開車端；公開報文可隨知識包下發。線上偵測與背景訓練使用分離的工作路徑。',22,bold=True)
text('legend',90,1898,1660,60,['圖例：藍色＝知識／模型傳遞（藍色虛線：模型載入與切換）　橘色＝學生參數上傳　紫色虛線＝控制／狀態',
    '虛線框＝規劃／待定模組；此圖為目標架構，不表示學生與平台已完成。三個區域為邏輯角色，不限定三台實體主機。'],18,color='#5e7185')

# Native mxGraph file. Every box, text label and connector is editable.
mx=E.Element('mxfile',host='app.diagrams.net',agent='CAN-FL architecture generator',version='26.0.0')
dg=E.SubElement(mx,'diagram',id='cloud-flserver-edge',name='Cloud・FL Server・Edge')
model=E.SubElement(dg,'mxGraphModel',dx='1800',dy='1940',grid='1',gridSize='10',guides='1',tooltips='1',connect='1',arrows='1',fold='1',page='1',pageScale='1',pageWidth=str(W),pageHeight=str(H),math='0',shadow='0')
rt=E.SubElement(model,'root');E.SubElement(rt,'mxCell',id='0');E.SubElement(rt,'mxCell',id='1',parent='0')
for o in items:
    if o['kind']=='node':
        style=f'rounded=1;arcSize=8;whiteSpace=wrap;html=1;fontFamily=Microsoft JhengHei;fontSize={o["fs"]};fontColor={INK};strokeColor={o["stroke"]};fillColor={o["fill"]};strokeWidth=1.6;spacing=10;'
        if o['group']: style+='shape=swimlane;startSize=64;horizontal=1;align=left;spacingLeft=20;verticalAlign=middle;fontStyle=1;collapsible=0;'
        if o['planned']: style+='dashed=1;dashPattern=6 4;'
        val='<b>'+html.escape(o['title'])+'</b>'
        if o['body']:val+='<br>'+'<br>'.join(html.escape(s) for s in o['body'])
        c=E.SubElement(rt,'mxCell',id=o['id'],value=val,style=style,vertex='1',parent=o['parent'])
        px,py=parents[o['parent']]
        E.SubElement(c,'mxGeometry',x=str(o['x']-px),y=str(o['y']-py),width=str(o['w']),height=str(o['h']),attrib={'as':'geometry'})
    elif o['kind']=='text':
        val='<br>'.join(html.escape(s) for s in o['lines'])
        style=f'shape=label;strokeColor=none;fillColor=none;html=1;whiteSpace=wrap;align={o["align"]};verticalAlign=middle;fontFamily=Microsoft JhengHei;fontSize={o["fs"]};fontColor={o["color"]};fontStyle={1 if o["bold"] else 0};spacing=2;'
        if o['bg']:style+='fillColor='+o['bg']+';'
        c=E.SubElement(rt,'mxCell',id=o['id'],value=val,style=style,vertex='1',parent='1')
        E.SubElement(c,'mxGeometry',x=str(o['x']),y=str(o['y']),width=str(o['w']),height=str(o['h']),attrib={'as':'geometry'})
    else:
        style=f'edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor={o["color"]};strokeWidth={o["width"]};endArrow={"block" if o["arrow"] else "none"};endFill=1;jumpStyle=arc;jumpSize=8;'
        if o['both']:style+='startArrow=block;startFill=1;'
        if o['dashed']:style+='dashed=1;dashPattern=6 4;'
        attrs=dict(id=o['id'],style=style,edge='1',parent='1')
        for ref,point,key in [(o['src'],o['points'][0],'exit'),(o['dst'],o['points'][-1],'entry')]:
            if ref:
                attrs['source' if key=='exit' else 'target']=ref
                x,y,w,h=boxes[ref];style+=f'{key}X={(point[0]-x)/w};{key}Y={(point[1]-y)/h};{key}Dx=0;{key}Dy=0;{key}Perimeter=0;'
        attrs['style']=style;c=E.SubElement(rt,'mxCell',**attrs)
        g=E.SubElement(c,'mxGeometry',relative='1',attrib={'as':'geometry'})
        E.SubElement(g,'mxPoint',x=str(o['points'][0][0]),y=str(o['points'][0][1]),attrib={'as':'sourcePoint'})
        E.SubElement(g,'mxPoint',x=str(o['points'][-1][0]),y=str(o['points'][-1][1]),attrib={'as':'targetPoint'})
        if len(o['points'])>2:
            a=E.SubElement(g,'Array',attrib={'as':'points'})
            for x,y in o['points'][1:-1]:E.SubElement(a,'mxPoint',x=str(x),y=str(y))

# Validate references and geometry before writing.
ids=[c.attrib['id'] for c in rt];assert len(ids)==len(set(ids)),'Duplicate mxCell ID'
for c in rt:
    for a in ['parent','source','target']:
        if a in c.attrib:assert c.attrib[a] in ids,(c.attrib['id'],a)
E.indent(mx);E.ElementTree(mx).write(OUT/(NAME+'.drawio'),encoding='utf-8',xml_declaration=True)
(OUT/(NAME+'-layout.json')).write_text(json.dumps(dict(width=W,height=H,items=items),ensure_ascii=False,indent=2),encoding='utf-8')
print(OUT/(NAME+'.drawio'))
