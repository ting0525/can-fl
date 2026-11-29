import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from canfl.teacher import mlm, road, run, screen, text

stage, destination, pilot_dir = sys.argv[1:4]
root, pilot_dir = Path(destination), Path(pilot_dir)
shard = int(sys.argv[4]) if len(sys.argv) == 5 else None
sys.argv[1] = str(pilot_dir)
sys.path.insert(0, str(pilot_dir))
import pilot

teacher = run.RUNS/'scr-fold-s0'
cfg = json.loads((teacher/'config.json').read_text())
pilot.CONFIG = cfg
test_recordings = (
    'ambient_dyno_drive_benign_anomaly',
    'ambient_dyno_drive_extended_short',
    'ambient_highway_street_driving_long',
)
excluded = (*test_recordings, 'ambient_dyno_drive_extended_long')
assert set(cfg['holdout'].split(',')) == set(excluded)
assert (cfg['split'], cfg['window'], cfg['train_source'], cfg['segments'], cfg['seed'], cfg['max_train'], cfg['ckpt_val']) == ('v2',128,'ambient',4,0,9831,'strat')
segs, _, wins = run.load(128, 'v2')
rec = np.array([screen.recording(s.name) for s in segs])[wins['seg']]
group = np.array([s.group or screen.recording(s.name) for s in segs])[wins['seg']]
ambient = run.normal_ok(segs, wins, 'v2')
is_normal = wins['label'] == 0
allowed = ~np.isin(rec, excluded)
val, official_test = run.eval_sets(wins, ok=ambient)
test_attack = official_test[~is_normal[official_test]]


def check_pairwise(train, test):
    assert not np.intersect1d(train, test).size
    assert not set(rec[train]) & set(rec[test])
    assert not set(group[train]) & set(group[test])


def make_manifest():
    public = wins['part'] == 'public'
    teacher_train = np.random.default_rng(0).permutation(np.flatnonzero(public & is_normal & ambient & allowed))[:cfg['max_train']]
    valid = val[allowed[val]]
    teacher_checkpoint = screen.strat_pick(valid, rec[valid], cfg['n_val'])
    assert len(teacher_train) == cfg['train_windows'] and len(teacher_checkpoint) == cfg['val_windows']
    with np.load(pilot_dir/'alignment.npz') as orig:
        old = orig['window_idx']
    assert np.all(public[old])
    student_attack = old[~is_normal[old]]
    keep_normal = old[is_normal[old] & allowed[old]]
    dyno = np.array([getattr(s,'dyno',None) is True for s in segs])[wins['seg']]
    pool = public & ambient & is_normal & allowed
    pool[old] = False
    rng = np.random.default_rng(431)
    replacements = []
    for kind in (False, True):
        count = int((is_normal[old] & ~allowed[old] & (dyno[old] == kind)).sum())
        replacements.append(rng.choice(np.flatnonzero(pool & (dyno == kind)), count, replace=False))
    student_train = np.sort(np.concatenate([student_attack, keep_normal, *replacements]))
    assert len(student_train) == len(np.unique(student_train)) == 1248
    assert is_normal[student_train].sum() == 768 and allowed[student_train].all()
    assert (public[student_train]).all()
    test_normals = []
    with np.load(teacher/'msgscores-fold.npz') as previous:
        for recording in test_recordings:
            avail = np.flatnonzero((rec == recording) & ambient & is_normal & (wins['part'] == 'test'))
            avail = np.setdiff1d(avail, previous[f'rec_{recording}_idx'])
            test_normals.append(np.sort(rng.choice(avail, 256, replace=False)))
    test = np.concatenate([*test_normals, test_attack])
    assert len(np.unique(test)) == len(test) == 2858 and (wins['part'][test] == 'test').all()
    for idx in (teacher_train, teacher_checkpoint, student_train):
        check_pairwise(idx, test)
    assert not np.intersect1d(run.val_attacks(wins), test).size
    ordered = np.concatenate([student_train, test])
    assert len(ordered) % 2 == 0
    manifest = {
        'teacher': teacher.name, 'teacher_config': cfg,
        'teacher_train_windows': len(teacher_train),
        'teacher_checkpoint_windows': len(teacher_checkpoint),
        'student_train_windows': len(student_train), 'student_train_normals': 768,
        'student_train_attacks': 480, 'test_normal_windows': 768,
        'test_normal_recordings': {key:256 for key in test_recordings},
        'test_attack_windows': len(test_attack), 'test_attack_recordings': len(set(rec[test_attack])),
        'test_attack_groups': len(set(group[test_attack])),
        'test_window_recording_group_overlap': 0, 'previous_fold_test_normal_windows_excluded': True,
        'student_seed': 0, 'primary_epoch': 4, 'secondary_epoch': 24, 'selection_seed': 431,
    }
    print(json.dumps(manifest), flush=True)
    with (root/'manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2)
    np.savez_compressed(root/'split-alignment.npz', teacher_train=teacher_train,
                        teacher_checkpoint=teacher_checkpoint, student_train=student_train,
                        test=test, ordered=ordered, test_rec=rec[test], test_label=wins['label'][test],
                        test_group=group[test])


def score_part():
    with np.load(root/'split-alignment.npz') as a:
        full = a['ordered']
    # 1370, 1368, and 1368 preserve complete scoring batches (2 windows each).
    indices = full[(0,1370,2738)[shard]:(1370,2738,4106)[shard]]
    torch.cuda.set_per_process_memory_fraction(run.GPU_FRACTION)
    model = mlm.Teacher(cfg['kind'], path=str(teacher/'best'))
    all_scores = []
    for i in range(0, len(indices), 128):
        batch = indices[i:i + 128]
        all_scores.append(pilot.score_teacher(model, run.texts(segs, wins, batch, 128,
                                            cfg['decimals'], cfg['fields'])))
        print(f'GPU shard {shard}: {min(i+128,len(indices))}/{len(indices)} scored', flush=True)
    np.savez_compressed(root/f'teacher-shard{shard}.npz', idx=indices, score=np.concatenate(all_scores))


def fit_and_evaluate():
    all_idx, all_scores = [], []
    for i in range(3):
        with np.load(root/f'teacher-shard{i}.npz') as p:
            all_idx.append(p['idx'])
            all_scores.append(p['score'])
    with np.load(root/'split-alignment.npz') as m:
        ordered, tr, te, label = (m[k] for k in ('ordered','student_train','test','test_label'))
    np.testing.assert_array_equal(np.concatenate(all_idx), ordered)
    merged = np.concatenate(all_scores)
    assert np.all(np.isfinite(merged))
    targets, test_teacher = merged[:len(tr)], merged[len(tr):]
    train = pilot.raw_windows(segs, wins, tr)
    np.savez_compressed(root/'pack.npz', **train, score_top5=targets)
    with np.load(root/'pack.npz') as pack:
        assert set(pack.files) == {'ts', 'can_id', 'dlc', 'data', 'score_top5'}
        train = {k: pack[k] for k in ('ts','can_id','dlc','data')}
        targets = pack['score_top5']
    rng = np.random.default_rng(607)
    verify = rng.choice(len(tr), 8, replace=False)
    verify_rows = []
    for pos in verify:
        w = wins[tr[pos]]
        start = int(w['start'])
        segment = segs[int(w['seg'])]
        frames = text.Frames(train['ts'][pos], train['can_id'][pos], train['dlc'][pos],
                             train['data'][pos], np.zeros(128, dtype=bool))
        verify_rows.append(text.lines(frames, segment.gaps[start:start+128], cfg['decimals'], fields=cfg['fields']))
    assert verify_rows == run.texts(segs, wins, tr[verify], 128, cfg['decimals'], cfg['fields'])
    teacher_model = mlm.Teacher(cfg['kind'], path=str(teacher/'best'))
    verified = pilot.score_teacher(teacher_model, verify_rows)
    error = float(np.max(np.abs(verified-targets[verify])))
    assert error <= 0.0005
    del teacher_model
    torch.cuda.empty_cache()
    torch.manual_seed(0)
    ids = np.unique(train['can_id'])
    x = pilot.encode(train, ids)
    center, std = float(targets.mean()), float(targets.std())
    y = torch.as_tensor((targets-center)/std, device='cuda')
    model = pilot.Student(len(ids)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_fn = nn.MSELoss()
    for epoch in range(1,25):
        model.train()
        losses = []
        for idx in torch.randperm(len(y), device='cuda').split(32):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(*(value[idx] for value in x)), y[idx])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.detach())
        if epoch in (4,24):
            print(f'Frozen Student epoch {epoch}, train MSE {torch.stack(losses).mean().item():.5f}', flush=True)
            torch.save({'model_state': {k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'can_id_vocab': ids.tolist(), 'target_mean': center, 'target_std': std,
                        'architecture': {'width':64, 'heads':4, 'layers':2, 'window':128}},
                       root/f'student-ep{epoch}.pt')
    test_data = pilot.encode(pilot.raw_windows(segs, wins, te), ids)
    scores = {'teacher': test_teacher}
    for epoch in (4,24):
        frozen = torch.load(root/f'student-ep{epoch}.pt', weights_only=True, map_location='cpu')
        model.load_state_dict(frozen['model_state'])
        scores[f'student_ep{epoch}'] = pilot.predict(model,test_data)*std + center
    results = {}
    for name, score in scores.items():
        assert np.all(np.isfinite(score))
        res = pilot.evaluate(score, label)
        res['per_normal_recording_auc'] = {
            item:pilot.evaluate(score[(label>0) | (rec[te]==item)], label[(label>0) | (rec[te]==item)])['pooled_auc']
            for item in test_recordings
        }
        if name != 'teacher':
            res['spearman'] = float(spearmanr(score,test_teacher).statistic)
            res['normal_spearman'] = float(spearmanr(score[label==0],test_teacher[label==0]).statistic)
            res['attack_spearman'] = float(spearmanr(score[label>0],test_teacher[label>0]).statistic)
        results[name] = res
    np.savez_compressed(root/'test-scores.npz', idx=te, label=label, recording=rec[te], **scores)
    output = {'teacher':teacher.name, 'primary_student':'student_ep4', 'secondary':'student_ep24',
              'normal_windows':int((label==0).sum()), 'attack_windows':int((label>0).sum()),
              'student_params':sum(p.numel() for p in model.parameters()), 'audit_max_score_error':error, 'results':results}
    with (root/'test-metrics.json').open('x') as f:
        json.dump(output, f, indent=2)
    print('Final test scoring complete.', flush=True)


if stage == 'manifest':
    make_manifest()
elif stage == 'score':
    score_part()
elif stage == 'fit':
    fit_and_evaluate()
