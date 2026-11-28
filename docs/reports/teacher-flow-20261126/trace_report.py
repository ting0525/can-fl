"""Generate reproducible, read-only CAN examples for the HTML report. No training."""
from pathlib import Path
import sys, json, hashlib, platform, types, time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from canfl.teacher import road, dataset, mlm, text

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def clean(x):
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    return x

raw=Path.home()/'data/can-fl/raw/road/road/ambient/ambient_dyno_drive_basic_long.log'
checkpoint=Path.home()/'data/can-fl/teacher-road/runs/mb15-seg4/best'
print('Reading original capture',flush=True)
frames=road.read_log(raw)
segs=road._split(frames,raw.stem,'normal','')
# This is the first ambient recording in sorted order. Prefix RNG draws match
# full v2 processing; subsequent recordings cannot change this one's assignment.
blocks=road._make_blocks_v2(segs,seed=0)
windows=dataset.make_windows(segs,blocks,128,labels=road.LABELS)
wi=next(i for i,w in enumerate(windows) if w['part']=='public')
w=windows[wi]; si=int(w['seg']); start=int(w['start']); s=segs[si]
bi=next(i for i,b in enumerate(blocks) if b['seg']==si and b['start']<=start<b['end'])
rows=dataset.window_lines(segs,si,start,128)
print('Loading existing historical checkpoint on CPU; no optimizer',flush=True)
torch.set_num_threads(6)
t=mlm.Teacher('modernbert',path=str(checkpoint),device='cpu')
t.model.eval()
seqs=mlm.encode(t.tok,[rows],'modernbert',4)
rng=np.random.default_rng(0)
masked=[mlm.mask_messages(q,.15,rng,t.mask_id) for q in seqs]
chosen=[np.unique(q.msg[lab!=-100]).tolist() for q,(_,lab) in zip(seqs,masked)]
ids32=s.frames.can_id[start:start+32]
pairs=[(a,b) for a in range(32) for b in range(a+1,32)
       if ids32[a]==ids32[b] and ((a in chosen[0]) != (b in chosen[0]))]
selected=list(pairs[0]) if pairs else [0,chosen[0][0]]
rawlines=raw.read_text(encoding='ascii').splitlines()
# Locate frame offsets without rewriting or retimestamping original lines.
segbase=sum(len(z.frames) for z in segs[:si])
details=[]
for m in selected:
    ix=start+m; j=segbase+ix; aid=int(s.frames.can_id[ix])
    prev=np.flatnonzero(s.frames.can_id[:ix]==aid)
    details.append(dict(msg=m,line=j+1,raw=rawlines[j],ts=float(s.frames.ts[ix]),
        can_id=aid,can_hex=f'{aid:04x}',dlc=int(s.frames.dlc[ix]),
        payload=s.frames.data[ix].tolist(),gap=float(s.gaps[ix]),text=rows[m],
        previous_line=segbase+int(prev[-1])+1 if len(prev) else None,
        previous_ts=float(s.frames.ts[prev[-1]]) if len(prev) else None,
        masked=m in chosen[0]))

def cpu_nll(self,inp,labels):
    ids=torch.from_numpy(inp).to('cpu'); lab=torch.from_numpy(labels).to('cpu')
    att=(ids!=self.pad_id).long(); sel=lab!=-100
    h=self.hidden(ids,att); z=self.logits(h[sel])
    nll=torch.nn.functional.cross_entropy(z.float(),lab[sel],reduction='none')
    return nll,sel
t.masked_nll=types.MethodType(cpu_nll,t)
inp=mlm.pad([x[0] for x in masked],t.pad_id)
lab=mlm.pad([x[1] for x in masked],-100)
print('Forward 4 segments, CPU FP32; fixed mask seed 0',flush=True)
with torch.inference_mode():
    h=t.hidden(torch.from_numpy(inp),(torch.from_numpy(inp)!=t.pad_id).long())
    sel=torch.from_numpy(lab)!=-100
    logits=t.logits(h[sel]); lp=logits.log_softmax(-1)
    target=torch.from_numpy(lab)[sel]
    nll=-lp[torch.arange(len(target)),target]
    nz=np.argwhere(sel.numpy()); tok_records=[]
    topv,topi=lp.topk(3,dim=-1)
    for r,((segidx,ti),truth) in enumerate(zip(nz,target.tolist())):
        tok_records.append(dict(segment=int(segidx),token_index=int(ti),
            msg=int(seqs[segidx].msg[ti]),target=truth,token=t.tok.convert_ids_to_tokens(truth),
            probability=float(lp[r,truth].exp()),nll=float(nll[r]),
            hidden_preview=h[segidx,ti,:8].tolist(),
            top3=[dict(id=int(k),token=t.tok.convert_ids_to_tokens(int(k)),p=float(v.exp()))
                  for k,v in zip(topi[r],topv[r])]))
    loss=float(nll.mean())
    forward=dict(input_shape=list(inp.shape),hidden_shape=list(h.shape),
        selected_shape=[int(sel.sum()),h.shape[-1]],logits_shape=list(logits.shape),
        nll=nll.tolist(),loss=loss,tokens=tok_records)
    print('Grouped scoring all 128 messages, CPU FP32',flush=True)
    scores=mlm.score_grouped(t,seqs,1,128,seqs_per_batch=1)[0]

segment_traces=[]
for j,(q,(mi,la)) in enumerate(zip(seqs,masked)):
    joined='\n'.join(rows[j*32:(j+1)*32])
    enc=t.tok(joined,return_offsets_mapping=True,add_special_tokens=True)
    segment_traces.append(dict(index=j,text=joined,char_map=mlm.char_msg_map(rows[j*32:(j+1)*32]),
        ids=q.ids,msg=q.msg,offsets=enc['offset_mapping'],
        tokens=t.tok.convert_ids_to_tokens(q.ids.tolist()),masked_input=mi,labels=la,
        chosen=chosen[j],win=q.win))
block_summary=[]
for part in ['public','val','local','test']:
    bs=[b for b in blocks if b['part']==part]
    block_summary.append(dict(part=part,blocks=len(bs),frames=sum(b['end']-b['start'] for b in bs),
        windows=int((windows['part']==part).sum())))
top=np.argsort(scores)[-5:][::-1]
evidence=dict(
    generated=time.strftime('%Y-%m-%d %H:%M:%S'),
    provenance=dict(raw_path=str(raw),raw_sha256=sha(raw),raw_bytes=raw.stat().st_size,
        checkpoint=str(checkpoint),checkpoint_name='mb15-seg4',checkpoint_role='historical_v1',
        model_sha256=sha(checkpoint/'model.safetensors'),tokenizer_sha256=sha(checkpoint/'tokenizer.json'),
        checkpoint_config=json.loads((checkpoint.parent/'config.json').read_text()),
        model_config=json.loads((checkpoint/'config.json').read_text()),
        source_hashes={x:sha(ROOT/'src/canfl'/x) for x in
            ['teacher/road.py','teacher/dataset.py','teacher/text.py','teacher/mlm.py','teacher/run.py','metrics.py']},
        python=platform.python_version(),torch=torch.__version__,device='cpu',dtype='float32',
        note='Existing historical checkpoint, eval/no_grad FP32. Not scr-data and not a replay of training.'),
    capture=dict(count=len(frames),segments=[dict(name=z.name,count=len(z.frames)) for z in segs],
        block_summary=block_summary),
    window=dict(index=wi,segment=si,start=start,size=128,block_index=bi,block=blocks[bi],part=str(w['part']),
        first_line=segbase+start+1,last_line=segbase+start+128,rows=rows,
        ts=s.frames.ts[start:start+128],can_id=s.frames.can_id[start:start+128],
        dlc=s.frames.dlc[start:start+128],data=s.frames.data[start:start+128],
        injected=s.frames.injected[start:start+128],gaps=s.gaps[start:start+128]),
    selected=details,segments=segment_traces,padded=dict(input=inp,labels=lab,attention=(inp!=t.pad_id).astype(int)),
    forward=forward,score=dict(messages=scores,top5_indices=top,top5=scores[top],window=float(scores[top].mean())),
    special=dict(mask=t.mask_id,pad=t.pad_id,cls=t.tok.cls_token_id,sep=t.tok.sep_token_id),
    blocks=blocks)
HERE.joinpath('evidence.json').write_text(json.dumps(clean(evidence),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(clean(dict(selected=details,window=evidence['window']['block'],loss=loss,
      shapes=forward['logits_shape'],score=evidence['score'])),ensure_ascii=True),flush=True)
