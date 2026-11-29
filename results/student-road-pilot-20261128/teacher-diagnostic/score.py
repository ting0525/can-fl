import json
from pathlib import Path
import sys

import numpy as np
import torch

from canfl.teacher import road, run, mlm, screen
from sklearn.metrics import roc_auc_score

root = Path(sys.argv[1])
name = sys.argv[2]
dest = root/'teacher-diagnostic'
with np.load(root/'test-scores.npz') as z:
    idx = z['idx']
    label = z['label']
    rec = z['recording']
    fold = z['teacher']
is_normal = label == 0
if name == 'compare':
    scores = {'scr-fold-s0': fold}
    for other in ('scr-base-s0','scr-data-s0','scr-data-ep3-s0-20261127'):
        with np.load(dest/f'{other}.npz') as f:
            np.testing.assert_array_equal(idx, f['idx'])
            scores[other] = f['score']
    output = {}
    for key, s in scores.items():
        result = {
            'pooled_auc': float(roc_auc_score(~is_normal, s)),
            'rows': {},
        }
        for source in np.unique(rec[is_normal]):
            mask = (~is_normal) | (rec == source)
            result['rows'][source] = float(roc_auc_score((~is_normal)[mask],s[mask]))
        result['classes'] = {
            v:screen._auc(s[is_normal],s[label == k]) for k,v in road.ATTACKS.items() if (label == k).any()
        }
        result['median_normal'] = {source: float(np.median(s[is_normal & (rec == source)])) for source in np.unique(rec[is_normal])}
        result['median_attack'] = float(np.median(s[~is_normal]))
        output[key] = result
    with (dest/'comparison.json').open('x') as f:
        json.dump(output,f,indent=2)
    print('Diagnostics complete.',flush=True)
    raise SystemExit(0)
model_dir = run.RUNS/name
cfg = json.loads((model_dir/'config.json').read_text())
assert (cfg['split'],cfg['window'],cfg['segments'],cfg['fields'],cfg['decimals']) == ('v2',128,4,'ibg',0)
attack_idx = []
attack_label = []
attack_scores = []
paths = ([model_dir/f'msgscores-ep3-test-part{i}.npz' for i in range(3)]
         if name == 'scr-data-ep3-s0-20261127' else [model_dir/'msgscores-final.npz'])
for p in paths:
    with np.load(p) as z:
        select = z['test_label']>0
        attack_idx.append(z['test_idx'][select])
        attack_label.append(z['test_label'][select])
        attack_scores.append(screen.window_scores(z['test_nll'][select],k=5))
np.testing.assert_array_equal(np.concatenate(attack_idx),idx[~is_normal])
np.testing.assert_array_equal(np.concatenate(attack_label),label[~is_normal])
segs,_,windows = run.load(128, 'v2')
normal_idx = idx[is_normal]
torch.cuda.set_per_process_memory_fraction(run.GPU_FRACTION)
teacher = mlm.Teacher(cfg['kind'], path=str(model_dir/'best'))
normal = []
for start in range(0,len(normal_idx),128):
    chosen = normal_idx[start:start+128]
    seqs = mlm.encode(teacher.tok,run.texts(segs,windows,chosen,128,0,'ibg'),'modernbert',4)
    raw,_ = mlm.score_grouped_stats(teacher,seqs,len(chosen),128,seqs_per_batch=8)
    normal.append(screen.window_scores(raw.astype(np.float32),k=5))
    print(f'{name} normals {min(start+128,len(normal_idx))}/{len(normal_idx)}',flush=True)
s = np.empty(len(label))
s[is_normal],s[~is_normal] = np.concatenate(normal),np.concatenate(attack_scores)
assert np.all(np.isfinite(s))
np.savez_compressed(dest/f'{name}.npz',idx=idx,score=s)
