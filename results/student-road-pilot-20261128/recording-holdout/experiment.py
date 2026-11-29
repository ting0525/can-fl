import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from canfl.teacher import mlm, run, screen

dest, fold, pilot_path = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
sys.argv[1] = str(pilot_path)
sys.path.insert(0, str(pilot_path))
import pilot


FOLDS = {
    1: (
        'ambient_dyno_drive_basic_long',
        'ambient_dyno_idle_radio_infotainment',
        'ambient_highway_street_driving_diagnostics',
    ),
    2: (
        'ambient_dyno_drive_extended_long',
        'ambient_dyno_exercise_all_bits',
        'ambient_highway_street_driving_long',
    ),
}
held = FOLDS[fold]
dev_curve_epochs = (1, 4, 8, 12, 16, 20, 24)
torch.cuda.set_per_process_memory_fraction(run.GPU_FRACTION)
segs, _, wins = run.load(128, 'v2')
rec = np.array([screen.recording(s.name) for s in segs])[wins['seg']]
dyno = np.array([getattr(s, 'dyno', None) is True for s in segs])[wins['seg']]
ambient = run.normal_ok(segs, wins, 'v2')
public = wins['part'] == 'public'
with np.load(pilot_path / 'alignment.npz') as alignment, np.load(pilot_path / 'pack.npz') as pack:
    old_idx = alignment['window_idx']
    old_raw = {key: pack[key] for key in ('ts', 'can_id', 'dlc', 'data')}
    old_target = pack['score_top5']
assert len(old_idx) == len(old_target) == 1248 and np.all(public[old_idx])
for key, arr in pilot.raw_windows(segs, wins, old_idx).items():
    np.testing.assert_array_equal(arr, old_raw[key])
drop = np.isin(rec[old_idx], held)
assert ambient[old_idx[drop]].all() and (wins['label'][old_idx[drop]] == 0).all()
keep = ~drop
eligible = public & ambient & (wins['label'] == 0) & ~np.isin(rec, held)
eligible[old_idx] = False
rng = np.random.default_rng(300 + fold)
replacements = []
for category in (False, True):
    take = int((dyno[old_idx[drop]] == category).sum())
    pool = np.flatnonzero(eligible & (dyno == category))
    replacements.extend(rng.choice(pool, take, replace=False))
replacements = np.sort(replacements)
print(f'Fold {fold}: holding out {held}; scoring {len(replacements)} replacements.', flush=True)
teacher = mlm.Teacher(pilot.CONFIG['kind'], path=str(pilot.TEACHER / 'best'))
targets = []
for first in range(0, len(replacements), 64):
    idx = replacements[first:first + 64]
    targets.append(pilot.score_teacher(teacher, run.texts(segs, wins, idx, 128,
                                     pilot.CONFIG['decimals'], pilot.CONFIG['fields'])))
    print(f'Fold {fold} replacements {min(first + 64, len(replacements))}/{len(replacements)}', flush=True)
del teacher
torch.cuda.empty_cache()
new_idx = np.concatenate([old_idx[keep], replacements])
new_target = np.concatenate([old_target[keep], *targets])
sort = np.argsort(new_idx)
new_idx, new_target = new_idx[sort], new_target[sort]
np.testing.assert_array_equal(old_idx[wins['label'][old_idx] > 0], new_idx[wins['label'][new_idx] > 0])
assert len(np.unique(new_idx)) == 1248 and np.all(public[new_idx])
assert not np.isin(rec[new_idx], held).any()
assert np.sum((wins['label'][new_idx] == 0) & dyno[new_idx]) == np.sum((wins['label'][old_idx] == 0) & dyno[old_idx])
new_raw = pilot.raw_windows(segs, wins, new_idx)
np.savez_compressed(dest/'pack.npz', **new_raw, score_top5=new_target)
np.savez_compressed(dest/'pack-alignment.npz', window_idx=new_idx, recording=rec[new_idx],
                    segment=wins['seg'][new_idx], start=wins['start'][new_idx], teacher_seen=ambient[new_idx])
with np.load(pilot.TEACHER/'msgscores-dev.npz') as teacher_dev, np.load(pilot_path/'validation-scores.npz') as old_dev:
    dev_idx = teacher_dev['dev_idx']
    labels = teacher_dev['dev_label']
    teacher_scores = screen.window_scores(teacher_dev['dev_nll'], k=5)
    np.testing.assert_array_equal(teacher_scores, old_dev['teacher'])
    np.testing.assert_array_equal(labels, old_dev['labels'])
    old_scores = old_dev['student'].copy()
np.testing.assert_array_equal(labels, wins['label'][dev_idx])
assert np.all(wins['part'][dev_idx] == 'val')
assert not np.intersect1d(new_idx, dev_idx).size
assert not set(rec[new_idx[wins['label'][new_idx] > 0]]) & set(rec[dev_idx[labels > 0]])
held_normal = (labels == 0) & np.isin(rec[dev_idx], held)
held_validation = (labels > 0) | held_normal
dev = pilot.raw_windows(segs, wins, dev_idx)


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def measure(scores, normalizer):
    m = pilot.evaluate(scores[held_validation], labels[held_validation])
    m['spearman'] = rho(scores[held_validation], teacher_scores[held_validation])
    m['normal_spearman'] = rho(scores[held_normal], teacher_scores[held_normal])
    m['attack_spearman'] = rho(scores[labels > 0], teacher_scores[labels > 0])
    m['normalized_mse'] = float(np.mean(((scores[held_validation]-teacher_scores[held_validation])/normalizer)**2))
    m['per_normal_recording'] = {
        name: rho(scores[(labels == 0) & (rec[dev_idx] == name)],
                  teacher_scores[(labels == 0) & (rec[dev_idx] == name)]) for name in held
    }
    return m


def fit(tag, raw, targets):
    torch.manual_seed(0)
    ids = np.unique(raw['can_id'])
    train_x = pilot.encode(raw, ids)
    dev_x = pilot.encode(dev, ids)
    center, scale = float(targets.mean()), float(targets.std())
    y = torch.as_tensor((targets-center)/scale, device='cuda')
    model = pilot.Student(len(ids)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_fn = nn.MSELoss()
    curve = {}
    for epoch in range(1, 25):
        model.train()
        for indices in torch.randperm(len(y), device='cuda').split(32):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*(x[indices] for x in train_x)), y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss in {tag} at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if epoch in dev_curve_epochs:
            val_score = pilot.predict(model, dev_x) * scale + center
            train_score = pilot.predict(model, train_x) * scale + center
            result = measure(val_score, common_std)
            result['train_mse'] = float(np.mean(((train_score-targets)/common_std)**2))
            curve[epoch] = result
            print(tag, epoch, 'train MSE', round(result['train_mse'], 4),
                  'dev MSE', round(result['normalized_mse'], 4), 'dev AUC', round(result['pooled_auc'], 4),
                  'normal rho', round(result['normal_spearman'], 4), flush=True)
    torch.save({'model_state': model.cpu().state_dict(), 'can_id_vocab': ids.tolist(), 'target_mean': center,
                'target_std': scale, 'architecture': {'width': 64, 'heads': 4, 'layers': 2, 'window': 128}},
               dest/f'{tag}.pt')
    return curve, val_score


common_std = float(old_target.std())
control_curve, control_scores = fit('control', old_raw, old_target)
hold_curve, hold_scores = fit('recording-holdout', new_raw, new_target)
np.savez_compressed(dest/'validation-scores.npz', window_idx=dev_idx, label=labels, recording=rec[dev_idx],
                    held_normal=held_normal, teacher=teacher_scores, original=old_scores,
                    control=control_scores, holdout=hold_scores)
report = {
    'fold': fold, 'held_recordings': {name: int((held_normal & (rec[dev_idx] == name)).sum()) for name in held},
    'dev_normals': int(held_normal.sum()), 'dev_attacks': int((labels>0).sum()),
    'replaced_train_normal_windows': int(drop.sum()), 'public_normal': 768, 'public_attack': 480,
    'remaining_normal_train_recordings': sorted(set(rec[new_idx[wins['label'][new_idx] == 0]])),
    'teacher': measure(teacher_scores, common_std),
    'original': measure(old_scores, common_std),
    'control': control_curve,
    'holdout': hold_curve,
}
(dest/'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
print(f'Fold {fold} complete.', flush=True)
