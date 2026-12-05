"""2.2-19：LSTM 基線（事前登記：docs/steps/2.2-19-teacher-supplementary.md）。

回答「為什麼用 ModernBERT」：跟老師同一批訓練資料（公開組正常窗口 28,909 個）、同一種自監督
（整條報文遮 15%、填回去）、同一種打分（8 組輪流遮、每條報文的 NLL、窗口取最高 5 條平均）、
同一套開發／校準／測試窗口，只換模型：雙向 LSTM，從零訓練。
輸入沿用學生的寫法（一條報文一個向量：ID、DLC、位元組、同 ID 間隔），所以每條報文的 NLL 是
ID 和有效位元組的平均（學生 `Student.masked_nll`），老師是文字詞元的平均；AUROC 不受尺度影響，
門檻各自用自己的校準集 q99。

    PYTHONPATH=src python -m canfl.teacher.lstm_base --name lstm-fill-s0-20261206 --seed 0
"""

import argparse
import copy
import math
import socket
import time

import numpy as np
import torch
from torch import nn

from canfl.student.data import RoadWindows, encode
from canfl.student.model import SCORE_GROUPS, WINDOW, Student, Windows, random_mask
from canfl.teacher import run, screen

WIDTH, LAYERS = 128, 2
BATCH, EPOCHS, LR, WD = 32, 3, 1e-3, 0.01
N_VAL, EVAL_EVERY, WARMUP = 300, 100, 0.06


class LSTMFill(Student):
    """學生的輸入和填空頭，編碼器換成雙向 LSTM（每個方向 WIDTH/2）。"""

    def __init__(self, n_ids: int, width=WIDTH, layers=LAYERS):
        super().__init__(n_ids, width=width, layers=1)
        del self.position, self.score_head  # LSTM 自己知道順序；這裡不用窗口分數頭
        self.encoder = nn.LSTM(
            width, width // 2, num_layers=layers, batch_first=True, bidirectional=True, dropout=0.1
        )

    def features(self, x: Windows, mask: torch.Tensor | None = None) -> torch.Tensor:
        token = torch.cat(
            (self.ids(x.ids), self.bytes(x.payload).flatten(2), self.dlc(x.dlc), x.timing), dim=-1
        )
        token = self.project(token)
        if mask is not None:
            token = torch.where(mask.unsqueeze(-1), self.masked_token, token)
        return self.encoder(token)[0]


@torch.inference_mode()
def message_nll(model: LSTMFill, x: Windows, device, batch=256) -> np.ndarray:
    """每條報文被遮一次（報文編號 mod 8 分組，跟老師一樣），回傳 [窗口數, 128] 的 NLL。"""
    model.eval()
    out = np.empty((len(x.ids), WINDOW), np.float32)
    pos = torch.arange(WINDOW, device=device)
    for i in range(0, len(x.ids), batch):
        xb = x.take(slice(i, i + batch), device)
        s = torch.empty(xb.ids.shape, device=device)
        for g in range(SCORE_GROUPS):
            m = (pos % SCORE_GROUPS == g).expand_as(xb.ids)
            s[m] = model.masked_nll(xb, m)
        out[i : i + len(xb.ids)] = s.cpu().numpy()
    return out


@torch.inference_mode()
def val_loss(model: LSTMFill, x: Windows, mask: torch.Tensor, device) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(x.ids), 256):
        xb, mb = x.take(slice(i, i + 256), device), mask[i : i + 256]
        v = model.masked_nll(xb, mb)
        tot, n = tot + float(v.sum()), n + len(v)
    return tot / n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="登記是 3；30 是登記補充的敏感度")
    a = ap.parse_args(argv)
    out = run.RUNS / a.name
    out.mkdir(parents=True, exist_ok=False)
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    rw = RoadWindows.load()
    vocab = rw.vocab()
    tr = np.flatnonzero(rw.public_normal)
    val, _ = run.eval_sets(rw.table, ok=rw.ambient)
    val = screen.strat_pick(val, rw.recordings[val], N_VAL)  # 跟老師一樣按錄製分層挑 300 個
    run.log(f"{a.name}: {len(tr)} train windows, {len(val)} val windows, {len(vocab)} IDs")
    x_tr, x_va = encode(rw.raw(tr), vocab), encode(rw.raw(val), vocab)
    model = LSTMFill(len(vocab)).to(dev)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = a.epochs * math.ceil(len(tr) / BATCH)
    warm = max(1, int(WARMUP * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm)))
    )
    gen = torch.Generator().manual_seed(a.seed)
    vmask = random_mask(len(val), torch.Generator().manual_seed(1234), dev)  # 固定的驗證遮法
    best, best_state, hist, step, t0 = math.inf, None, [], 0, time.time()
    for _ in range(a.epochs):
        for b in torch.randperm(len(tr), generator=gen).split(BATCH):
            model.train()
            xb = x_tr.take(b, dev)
            loss = model.masked_nll(xb, random_mask(len(b), gen, dev)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % EVAL_EVERY == 0 or step == steps:
                v = val_loss(model, x_va, vmask, dev)
                hist.append({"step": step, "train": float(loss), "val": v})
                if v < best:
                    best, best_state = v, copy.deepcopy(model.state_dict())
                run.log(f"step {step}/{steps} train={float(loss):.4f} val={v:.4f}")
    minutes = (time.time() - t0) / 60
    model.load_state_dict(best_state)
    torch.save(best_state, out / "best.pt")
    cfg = {
        "name": a.name,
        "kind": "lstm-fill",
        "seed": a.seed,
        "fields": "ibg",
        "scratch": True,
        "epochs": a.epochs,
        "lr": LR,
        "batch": BATCH,
        "width": WIDTH,
        "layers": LAYERS,
        "train_windows": int(len(tr)),
        "val_windows": int(len(val)),
        "n_ids": int(len(vocab)),
        "params": int(params),
        "commit": run.commit(),
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0),
        "window_table_sha256": rw.hash,
    }
    run.write_json(out / "config.json", cfg)
    run.write_json(
        out / "train.json",
        {
            "best_val": best,
            "updates": step,
            "minutes": minutes,
            "stopped_by_time": False,
            "history": hist,
        },
    )
    res = {}
    for key, idx in (("dev", rw.dev), ("cal", rw.calibration), ("test", rw.test)):
        x = encode(rw.raw(idx), vocab)
        t1 = time.time()
        res[f"{key}_nll"] = message_nll(model, x, dev)
        res[f"{key}_sec_per_window"] = np.array((time.time() - t1) / len(idx))
        res[f"{key}_idx"], res[f"{key}_label"] = idx, rw.table["label"][idx]
        res[f"{key}_rec"] = rw.recordings[idx]
        ms = float(res[f"{key}_sec_per_window"]) * 1000
        run.log(f"{a.name} {key}: {len(idx)} windows, {ms:.1f} ms/window")
    np.savez_compressed(out / "msgscores-final.npz", **res)
    run.log(f"done: best val {best:.4f}, {step} updates, {minutes:.1f} min, {params} params")


if __name__ == "__main__":
    main()
