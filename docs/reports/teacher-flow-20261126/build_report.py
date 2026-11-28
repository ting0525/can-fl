"""Build the self-contained HTML report from measured evidence and source code."""
from pathlib import Path
import json, hashlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
d=json.loads((HERE/'evidence.json').read_text(encoding='utf-8'))
spans={
 'read':('teacher/road.py',54,81), 'split':('teacher/road.py',159,169),
 'blocks':('teacher/road.py',218,232), 'windows':('teacher/dataset.py',31,42),
 'window_lines':('teacher/dataset.py',45,49), 'text':('teacher/text.py',64,84),
 'encode':('teacher/mlm.py',59,87), 'char':('teacher/mlm.py',35,42),
 'tokenmap':('teacher/mlm.py',45,56), 'teacher':('teacher/mlm.py',111,132),
 'mask':('teacher/mlm.py',90,100), 'pad':('teacher/mlm.py',103,108),
 'forward':('teacher/mlm.py',134,153), 'train':('teacher/mlm.py',249,279),
 'val':('teacher/mlm.py',190,247), 'score':('teacher/mlm.py',288,315),
 'top5':('teacher/run.py',322,325),'metrics':('metrics.py',11,37),
}
d['code']={}
for key,(f,a,b) in spans.items():
    ls=(ROOT/'src/canfl'/f).read_text(encoding='utf-8').splitlines()
    d['code'][key]={'file':'src/canfl/'+f,'start':a,
        'text':'\n'.join(f'{i:>3}  {ls[i-1]}' for i in range(a,b+1))}
d['report']={'scope':'ROAD v2 / ModernBERT seg4 / 2026-11-21 snapshot',
 'inference':'CPU FP32 evaluation of existing historical v1 mb15-seg4; no training or optimizer update',
 'real_outputs':['original source lines','read_log arrays','v2 block assignment','128-row window',
 'message_text','4 segments','tokenizer IDs and offsets','character/message map','fixed-seed masks',
 'PAD/attention','historical checkpoint forward probabilities/NLL','8-group message scores/top5'],
 'teaching_only':['gradient-update animation','validation-loss example','threshold slider and ROC/AUC 4-window example']}
data=json.dumps(d,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
template=(HERE/'report-template.html').read_text(encoding='utf-8')
out=template.replace('__EVIDENCE_DATA__',data)
(HERE/'index.html').write_text(out,encoding='utf-8')
print('Built',HERE/'index.html',len(out.encode('utf-8')),'bytes')
