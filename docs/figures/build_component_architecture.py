"""Simplified component view; separate from the detailed process architecture."""
from pathlib import Path
import xml.etree.ElementTree as E
import html,json

P=Path(__file__).resolve().parent
NAME='can-fl-component-architecture-20261126'
W,H=1600,1220
mx=E.Element('mxfile',host='app.diagrams.net',version='26.0.0')
d=E.SubElement(mx,'diagram',id='component-view',name='系統設計｜Component View')
m=E.SubElement(d,'mxGraphModel',page='1',pageScale='1',pageWidth=str(W),pageHeight=str(H),grid='1',gridSize='10',guides='1',connect='1',arrows='1')
r=E.SubElement(m,'root');E.SubElement(r,'mxCell',id='0');E.SubElement(r,'mxCell',id='1',parent='0')
boxes={};items=[]
INK='#22384e';BLUE='#3b6ea6';GRAY='#61768b'
def v(id,x,y,w,h,value,style,parent='1'):
    boxes[id]=(x,y,w,h)
    px,py=boxes.get(parent,(0,0,0,0))[:2]
    c=E.SubElement(r,'mxCell',id=id,value=value,style=style,vertex='1',parent=parent)
    E.SubElement(c,'mxGeometry',x=str(x-px),y=str(y-py),width=str(w),height=str(h),attrib={'as':'geometry'})
    return c

def text(id,x,y,w,h,value,fs=21,color=INK,bold=False,align='left',bg=None):
    s=f'shape=label;fillColor={bg or "none"};strokeColor=none;html=1;whiteSpace=wrap;align={align};fontFamily=Microsoft JhengHei;fontColor={color};fontSize={fs};fontStyle={1 if bold else 0};spacing=2;'
    v(id,x,y,w,h,html.escape(value),s)

def group(id,x,y,w,h,title,fill,stroke):
    s=f'shape=swimlane;rounded=1;arcSize=5;startSize=48;horizontal=1;collapsible=0;html=1;whiteSpace=wrap;align=left;spacingLeft=20;fillColor={fill};strokeColor={stroke};strokeWidth=1.7;fontColor={INK};fontSize=25;fontStyle=1;fontFamily=Microsoft JhengHei;'
    v(id,x,y,w,h,html.escape(title),s)

def component(id,x,y,w,h,title,desc,parent,store=False):
    stereotype='repository' if store else 'component'
    value=f'<font style="font-size:13px;color:#718296">«{stereotype}»</font><br><b>{html.escape(title)}</b><br><font style="font-size:18px">{html.escape(desc)}</font>'
    style=f'shape={"cylinder" if store else "rectangle"};rounded=0;html=1;whiteSpace=wrap;fillColor=#ffffff;strokeColor=#8da0b2;strokeWidth=1.5;fontColor={INK};fontSize=22;fontFamily=Microsoft JhengHei;spacing=10;'
    v(id,x,y,w,h,value,style,parent)
    if not store:
        # Familiar component icon; all three rectangles remain editable.
        for suffix,xx,yy,ww,hh in [('outline',x+w-29,y+12,17,22),('tab1',x+w-34,y+15,10,6),('tab2',x+w-34,y+25,10,6)]:
            v(id+'-'+suffix,xx,yy,ww,hh,'','fillColor=#ffffff;strokeColor=#8da0b2;strokeWidth=1;shape=rectangle;',parent)

def edge(id,src,dst,pts,label='',both=False,dashed=False,color=GRAY):
    style=f'edgeStyle=orthogonalEdgeStyle;html=1;rounded=0;strokeColor={color};strokeWidth=2;endArrow=block;endFill=1;jumpStyle=arc;'
    if both:style+='startArrow=block;startFill=1;'
    if dashed:style+='dashed=1;dashPattern=6 4;'
    for ref,point,key in [(src,pts[0],'exit'),(dst,pts[-1],'entry')]:
        x,y,w,h=boxes[ref];style+=f'{key}X={(point[0]-x)/w};{key}Y={(point[1]-y)/h};{key}Perimeter=0;'
    c=E.SubElement(r,'mxCell',id=id,source=src,target=dst,edge='1',parent='1',style=style)
    g=E.SubElement(c,'mxGeometry',relative='1',attrib={'as':'geometry'})
    if len(pts)>2:
        a=E.SubElement(g,'Array',attrib={'as':'points'})
        for x,y in pts[1:-1]:E.SubElement(a,'mxPoint',x=str(x),y=str(y))

text('title',40,25,1520,52,'CAN 聯邦入侵偵測系統｜元件架構圖',32,bold=True)
text('subtitle',40,85,1520,32,'Component View：呈現服務責任、儲存元件與介面關係；省略資料前處理與模型訓練步驟。',20,color='#61758b')

group('cloud',40,145,1520,195,'Cloud｜知識產生','#edf4fc','#6686ae')
component('teacher',100,215,430,95,'Teacher Service','ModernBERT 適應訓練與公開窗口評分','cloud')
component('builder',1080,215,430,95,'Knowledge Builder','產生公開窗口＋Teacher 分數知識包','cloud')
edge('teacher-builder','teacher','builder',[(530,262),(1080,262)],color=BLUE)
text('teacher-score-label',655,220,310,30,'Teacher 評分結果',19,BLUE,align='center')

group('fl',40,425,1520,280,'FL Server｜聯邦學習管理','#f2eef9','#8d73ac')
component('api',90,505,300,100,'Federation API','Edge 通訊介面','fl')
component('coord',470,505,300,100,'FL Coordinator','輪次／版本／截止時間','fl')
component('agg',850,505,300,100,'Model Aggregator','FedAvg 學生參數聚合','fl')
component('repo',1230,505,300,100,'Artifact Repository','全域學生模型／知識包','fl',store=True)
edge('publish','builder','repo',[(1295,310),(1295,505)],color=BLUE)
text('publish-label',1320,357,230,40,'發佈知識包',19,BLUE,bg='#ffffff')
edge('api-coord','api','coord',[(390,555),(470,555)],both=True)
edge('coord-agg','coord','agg',[(770,555),(850,555)])
edge('agg-repo','agg','repo',[(1150,555),(1230,555)])
edge('api-repo','api','repo',[(300,605),(300,660),(1380,660),(1380,605)])
text('repo-label',640,668,440,27,'讀取模型／知識包',18,color=GRAY,align='center')

group('edge',40,835,1520,280,'Edge','#edf6f2','#5d907a')
text('edge-repeat',850,842,680,33,'車輛 1 … N（每台結構相同）',21,color='#456959',align='right')
component('agent',90,910,300,100,'Edge Agent','同步／下載／上傳與訓練安排','edge')
component('trainer',470,910,300,100,'Local Trainer','正常自監督＋Teacher 分數蒸餾','edge')
component('data',850,910,240,100,'Local CAN Store','本地 CAN 資料','edge',store=True)
component('infer',1170,910,300,100,'Inference Engine','學生模型推論與異常警示','edge')
edge('edge-api','api','agent',[(240,605),(240,910)],both=True,color=BLUE)
text('http-label',275,741,1160,40,'HTTP API：輪次／心跳、學生更新上傳、全域模型與知識包下載',21,BLUE,bg='#ffffff')
edge('train-control','agent','trainer',[(390,960),(470,960)],both=True)
edge('data-train','data','trainer',[(850,960),(770,960)])
edge('data-infer','data','infer',[(1090,960),(1170,960)])
edge('deploy','agent','infer',[(240,1010),(240,1070),(1320,1070),(1320,1010)],dashed=True,color=BLUE)
text('deploy-label',595,1076,455,28,'載入／切換學生模型',19,BLUE,align='center')

text('boundary',50,1140,1500,34,'資料邊界：本地原始 CAN 留在 Edge；FL Server 接收學生參數與狀態。Teacher 不參與 FedAvg。',20,bold=True)
text('note',50,1183,1500,28,'目標系統設計，非實作完成度圖。實線＝元件互動／資料交換；藍色虛線＝模型部署。背景訓練與線上推論為獨立元件。',17,color='#667b90')

ids=[c.get('id') for c in r];assert len(ids)==len(set(ids))
for c in r:
    for k in ['parent','source','target']:
        if c.get(k):assert c.get(k) in ids
E.indent(mx);E.ElementTree(mx).write(P/(NAME+'.drawio'),encoding='utf-8',xml_declaration=True)
print(P/(NAME+'.drawio'))
