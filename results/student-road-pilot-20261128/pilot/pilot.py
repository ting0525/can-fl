import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch import nn

from canfl.teacher import dataset, mlm, road, run, screen, text

OUT = Path(sys.argv[1])
TEACHER = run.RUNS / 'scr-data-ep3-s0-20261127'
WINDOW, SEED, EPOCHS, BATCH = 128, 0, 24, 32
CONFIG = json.loads((TEACHER / 'config.json').read_text())
torch.manual_seed(SEED)


def save_json(name, data):
    dst = OUT / name
    tmp = dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(dst)


def raw_windows(segs, wins, idx):
    frames = [dataset.window_frames(segs, int(w['seg']), int(w['start']), WINDOW) for w in wins[idx]]
    result = {key: np.stack([getattr(f, key) for f in frames]) for key in ('ts', 'can_id', 'dlc', 'data')}
    assert result['can_id'].shape == (len(idx), WINDOW)
    assert result['data'].shape == (len(idx), WINDOW, 8)
    assert result['dlc'].max() <= 8
    return result


def score_teacher(teacher, texts):
    sequences = mlm.encode(teacher.tok, texts, CONFIG['kind'], CONFIG['segments'])
    if len(sequences) != len(texts) * CONFIG['segments']:
        raise RuntimeError('Unexpected Teacher segmentation.')
    nll, _ = mlm.score_grouped_stats(teacher, sequences, len(texts), WINDOW, seqs_per_batch=8)
    if not np.isfinite(nll).all():
        raise RuntimeError('Teacher did not score all 128 messages.')
    return screen.window_scores(nll.astype(np.float32), k=5).astype(np.float32)


def prepare():
    assert (CONFIG['split'], CONFIG['window'], CONFIG['segments'], CONFIG['train_source'],
            CONFIG['max_train'], CONFIG['epochs'], CONFIG['holdout'], CONFIG['only_recs']) == (
        'v2', WINDOW, 4, 'ambient', 0, 3, '', '')
    segs, _, wins = run.load(WINDOW, CONFIG['split'])
    public = wins['part'] == 'public'
    ambient = run.normal_ok(segs, wins, CONFIG['split'])
    teacher_seen = public & ambient & (wins['label'] == 0)
    assert teacher_seen.sum() == CONFIG['train_windows'] == 28909
    dev_normal, test = run.eval_sets(wins, ok=ambient)
    dev_idx = np.concatenate([dev_normal, run.val_attacks(wins)])
    with np.load(TEACHER / 'msgscores-dev.npz') as scores:
        np.testing.assert_array_equal(scores['dev_idx'], dev_idx)
        np.testing.assert_array_equal(scores['dev_label'], wins['label'][dev_idx])
        np.testing.assert_array_equal(
            scores['dev_rec'],
            [screen.recording(segs[int(j)].name) for j in wins['seg'][dev_idx]],
        )
        dev_teacher = screen.window_scores(scores['dev_nll'], k=5)
    assert len(dev_idx) == 1760 and np.all(wins['part'][dev_idx] == 'val')
    rng = np.random.default_rng(3)
    picked = [rng.choice(np.flatnonzero(teacher_seen), 768, replace=False)]
    for lab in road.ATTACKS:
        pool = np.flatnonzero(public & (wins['label'] == lab))
        picked.append(rng.choice(pool, min(48, len(pool)), replace=False))
    idx = np.sort(np.concatenate(picked))
    assert len(idx) == 1248 and len(np.unique(idx)) == len(idx)
    assert np.all(public[idx]) and not np.intersect1d(idx, np.concatenate([dev_idx, test])).size
    train = raw_windows(segs, wins, idx)
    dev = raw_windows(segs, wins, dev_idx)
    print(f'Scoring {len(idx)} public windows with {TEACHER.name}.', flush=True)
    torch.cuda.set_per_process_memory_fraction(run.GPU_FRACTION)
    teacher = mlm.Teacher(CONFIG['kind'], path=str(TEACHER / 'best'))
    target = []
    for first in range(0, len(idx), 128):
        block = idx[first:first + 128]
        rows = run.texts(segs, wins, block, WINDOW, CONFIG['decimals'], CONFIG['fields'])
        target.append(score_teacher(teacher, rows))
        print(f'Pack scoring {min(first + 128, len(idx))}/{len(idx)}', flush=True)
    targets = np.concatenate(target)
    audit_pos = rng.permutation(len(idx))[:8]
    rows = []
    for pos in audit_pos:
        w = wins[idx[pos]]
        segment = segs[int(w['seg'])]
        start = int(w['start'])
        frames = text.Frames(train['ts'][pos], train['can_id'][pos], train['dlc'][pos],
                             train['data'][pos], np.zeros(WINDOW, dtype=bool))
        rows.append(text.lines(frames, segment.gaps[start:start + WINDOW],
                               CONFIG['decimals'], fields=CONFIG['fields']))
    expected_rows = run.texts(segs, wins, idx[audit_pos], WINDOW, CONFIG['decimals'], CONFIG['fields'])
    if rows != expected_rows:
        raise RuntimeError('Packed messages do not reconstruct the original Teacher inputs.')
    audit_score = score_teacher(teacher, rows)
    error = float(np.max(np.abs(audit_score - targets[audit_pos])))
    if error > 0.0005:
        raise RuntimeError(f'Teacher scores are inconsistent on re-check: {error}')
    del teacher
    torch.cuda.empty_cache()
    digest = hashlib.sha256()
    with (TEACHER / 'best' / 'model.safetensors').open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            digest.update(block)
    np.savez_compressed(OUT / 'pack.npz', **train, score_top5=targets)
    np.savez_compressed(OUT / 'alignment.npz', window_idx=idx, segment=wins['seg'][idx],
                        start=wins['start'][idx], teacher_seen=teacher_seen[idx])
    save_json('pack-audit.json', {
        'teacher': TEACHER.name, 'teacher_weights_sha256': digest.hexdigest(),
        'teacher_source': run.commit(), 'split': CONFIG['split'], 'selection_seed': 3,
        'train_windows': len(idx), 'teacher_seen': int(teacher_seen[idx].sum()),
        'teacher_unseen': int((~teacher_seen[idx]).sum()),
        'public_normal': int((wins['label'][idx] == 0).sum()),
        'public_attack': int((wins['label'][idx] > 0).sum()),
        'validation_train_overlap': 0, 'test_train_overlap': 0,
        'rechecked_windows': idx[audit_pos].tolist(),
        'max_top5_absolute_error': error,
        'pack_fields': [*train, 'score_top5'],
    })
    print(f'Alignment passed on 8 rebuilt examples, maximum score error {error:.8f}.', flush=True)
    return dev, wins['label'][dev_idx].copy(), dev_teacher


def encode(raw, ids):
    # 0 is reserved for IDs missing from the training vocabulary.
    positions = np.searchsorted(ids, raw['can_id'])
    safe = np.minimum(positions, len(ids) - 1)
    mapped = np.where(ids[safe] == raw['can_id'], safe + 1, 0)
    payload = np.where(np.arange(8) < raw['dlc'][..., None], raw['data'], 256)
    # Offline and on-vehicle inference can derive this using only the input window.
    gap = np.stack([text.same_id_gaps_ms(ts, cid) for ts, cid in zip(raw['ts'], raw['can_id'], strict=True)])
    present = np.isfinite(gap)
    elapsed = np.log1p(np.maximum(0, np.where(present, gap, 0))) / 8
    timing = np.stack([elapsed, present], axis=-1)
    return (torch.as_tensor(mapped, dtype=torch.long, device='cuda'),
            torch.as_tensor(payload, dtype=torch.long, device='cuda'),
            torch.as_tensor(raw['dlc'], dtype=torch.long, device='cuda'),
            torch.as_tensor(timing, dtype=torch.float32, device='cuda'))


class Student(nn.Module):
    def __init__(self, n_ids):
        super().__init__()
        self.ids = nn.Embedding(n_ids + 1, 24)
        self.payload = nn.Embedding(257, 8, padding_idx=256)
        self.dlc = nn.Embedding(9, 4)
        self.proj = nn.Linear(24 + 64 + 4 + 2, 64)
        self.position = nn.Parameter(torch.empty(WINDOW, 64))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(64, 4, 128, dropout=0.10, activation='gelu',
                                       batch_first=True, norm_first=True),
            num_layers=2, enable_nested_tensor=False,
        )
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 1))

    def forward(self, ids, data, dlc, timing):
        x = torch.cat((self.ids(ids), self.payload(data).flatten(start_dim=2), self.dlc(dlc), timing), dim=-1)
        z = self.blocks(self.proj(x) + self.position)
        return self.head(z.mean(dim=1)).squeeze(-1)


@torch.inference_mode()
def predict(model, data):
    model.eval()
    n = len(data[0])
    return torch.cat([model(*(x[i:i + BATCH] for x in data)) for i in range(0, n, BATCH)]).cpu().numpy()


def evaluate(score, labels):
    normal = labels == 0
    per_class = {}
    for lab, name in road.ATTACKS.items():
        attack = labels == lab
        if np.any(attack):
            keep = normal | attack
            per_class[name] = {'n': int(attack.sum()),
                               'auc': float(roc_auc_score(attack[keep], score[keep]))}
    return {'pooled_auc': float(roc_auc_score(labels > 0, score)),
            'macro_auc': float(np.mean([v['auc'] for v in per_class.values()])),
            'per_class': per_class}


def train_student(dev, dev_labels, dev_teacher):
    with np.load(OUT / 'pack.npz') as pack:
        assert set(pack.files) == {'ts', 'can_id', 'dlc', 'data', 'score_top5'}
        training = {k: pack[k] for k in ('ts', 'can_id', 'dlc', 'data')}
        teacher_scores = pack['score_top5']
    mean, std = float(np.mean(teacher_scores)), float(np.std(teacher_scores))
    assert std > 1e-6 and np.isfinite(teacher_scores).all()
    ids = np.unique(training['can_id'])
    train_data = encode(training, ids)
    dev_data = encode(dev, ids)
    model = Student(len(ids)).cuda()
    params = sum(x.numel() for x in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    mse = nn.MSELoss()
    y = torch.as_tensor((teacher_scores - mean) / std, device='cuda')
    history = []
    print(f'Training Student ({params} parameters) for {EPOCHS} epochs.', flush=True)
    for epoch in range(EPOCHS):
        model.train()
        losses = []
        for idx in torch.randperm(len(y), device='cuda').split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = mse(model(*(x[idx] for x in train_data)), y[idx])
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean()))
        if epoch == 0 or (epoch + 1) % 4 == 0:
            print(f'Epoch {epoch + 1}/{EPOCHS} train MSE {history[-1]:.5f}', flush=True)

    dev_student = predict(model, dev_data) * std + mean
    train_student_scores = predict(model, train_data) * std + mean
    assert np.all(np.isfinite(dev_student))
    test_dev = evaluate(dev_student, dev_labels)
    ref_dev = evaluate(dev_teacher, dev_labels)
    assert abs(ref_dev['macro_auc'] - 0.99376625) < 1e-7
    report = {
        'seed': SEED, 'epochs': EPOCHS, 'params': params, 'batch': BATCH, 'train_mse': history,
        'train_spearman': float(spearmanr(train_student_scores, teacher_scores).statistic),
        'dev_spearman': float(spearmanr(dev_student, dev_teacher).statistic),
        'dev_normal_spearman': float(spearmanr(dev_student[dev_labels == 0], dev_teacher[dev_labels == 0]).statistic),
        'dev_attack_spearman': float(spearmanr(dev_student[dev_labels > 0], dev_teacher[dev_labels > 0]).statistic),
        'dev_rmse_top5_nll': float(np.sqrt(np.mean((dev_student - dev_teacher)**2))),
        'dev_normal': int((dev_labels == 0).sum()), 'dev_attack': int((dev_labels > 0).sum()),
        'target_train_mean': mean, 'target_train_std': std, 'ids': len(ids),
        'dev_unknown_id_fraction': float((dev_data[0] == 0).float().mean()),
        'teacher': ref_dev, 'student': test_dev,
    }
    ckpt = OUT / 'student.pt'
    torch.save({'model_state': model.state_dict(), 'can_id_vocab': ids.tolist(),
                'target_mean': mean, 'target_std': std,
                'architecture': {'width': 64, 'heads': 4, 'layers': 2, 'window': WINDOW}}, ckpt)
    np.savez_compressed(OUT / 'validation-scores.npz', teacher=dev_teacher, student=dev_student,
                        labels=dev_labels)
    save_json('metrics.json', report)
    print(json.dumps(report, separators=(',', ':')), flush=True)


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise SystemExit('GPU required for the Teacher score pass.')
    train_student(*prepare())
