"""S7b T5–T7：讓 MOMENT 本體適應 CAN 資料。

- T5 自監督：用 MOMENT 預訓練的方式（遮住 30% 的 patch 再補回來），只拿公開資料的正常窗口，
  在 q、v 加 LoRA 繼續訓練；之後照 S7 的方式抽特徵、做探測。
- T6 LoRA 監督微調：q、v 加 LoRA，接分類頭，用標籤訓練。
- T7 全參數微調：MOMENT 整個一起訓練。

T6、T7 的池化跟 S7 的 F2 一樣（通道平均，接整個窗口和最後 64 格），只差在本體有沒有跟著訓練。
微調太花時間，不做交叉驗證：公開資料按時間分組切 80/20，80% 訓練、20% 挑 epoch（D22）。
"""

import copy
import math
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from canfl.data.split import TARGET_BINS, TEACHER_BINS
from canfl.teacher.anomaly import STD_FLOOR
from canfl.teacher.moment import PATCH_LEN, load_moment
from canfl.teacher.probe import N_FOLDS

LORA_R = 8
LORA_ALPHA = 16
MASK_RATIO = 0.3  # MOMENT 預訓練用的遮蔽比例
# D19：峰值控制在約 10 GB 以內。試跑時全參數微調的實際峰值比外推多約 0.5 GiB
# （Adam 更新時的暫存），所以預算抓 8.5 GiB
VRAM_BUDGET = 8.5 * 2**30
MAX_BATCH = 8
# 學習率：LoRA 和分類頭比較大，全參數微調的本體要小
LR = {"lora": 2e-4, "full": 1e-5, "head": 1e-3}
EPOCHS = {"ssl": 5, "supervised": 3}
TRAIN_STRIDE = 2  # 訓練時每隔一個窗口取一個：窗口重疊 7/8，少一半幾乎沒少資訊，時間省一半


class LoRALinear(torch.nn.Module):
    """W x + (α/r)·B A x。B 從 0 開始，所以剛加上去時輸出跟原本一模一樣。"""

    def __init__(self, base: torch.nn.Linear, r: int = LORA_R, alpha: int = LORA_ALPHA):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.a = torch.nn.Parameter(torch.empty(r, base.in_features))
        torch.nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.b = torch.nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.a.T.to(x.dtype)) @ self.b.T.to(x.dtype) * self.scale


def add_lora(model: torch.nn.Module, targets=("q", "v")) -> list:
    """在每個 T5 注意力層的 q、v 加 LoRA，回傳新增的參數。"""
    params = []
    for module in list(model.modules()):
        if type(module).__name__ != "T5Attention":
            continue
        for t in targets:
            lora = LoRALinear(getattr(module, t))
            setattr(module, t, lora)
            params += [lora.a, lora.b]
    return params


def freeze(model: torch.nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def keep_input_grad(moment: torch.nn.Module) -> None:
    """MOMENT 的 T5 開了梯度檢查點（省顯存）。輸入不需要梯度時，檢查點裡的 LoRA 收不到梯度，
    所以讓 patch embedding 的輸出要求梯度。"""
    moment.patch_embedding.register_forward_hook(lambda m, i, o: o.requires_grad_(True))


class Classifier(torch.nn.Module):
    """MOMENT 加分類頭。池化跟 S7 的 F2 一樣。"""

    def __init__(self, moment: torch.nn.Module, n_classes: int):
        super().__init__()
        self.moment = moment
        d = moment.config.d_model
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(2 * d), torch.nn.Linear(2 * d, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.moment.embed(x_enc=x.transpose(1, 2).float(), reduction="none").embeddings
        per_patch = out.mean(dim=1)
        last = TARGET_BINS // PATCH_LEN
        pooled = torch.cat([per_patch.mean(dim=1), per_patch[:, -last:].mean(dim=1)], dim=1)
        return self.head(pooled.float())


def ssl_loss(moment: torch.nn.Module, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """遮住的位置上，重建值和原值在正規化尺度上的均方誤差（MOMENT 預訓練的目標）。
    mask 是 [窗口, 512]，1 看得到、0 遮住。"""
    x_enc = x.transpose(1, 2).float()
    observed = torch.ones_like(mask)
    out = moment.reconstruction(x_enc=x_enc, input_mask=observed, mask=mask)
    stdev = moment.normalizer.stdev.clamp(min=STD_FLOOR)
    err = ((out.reconstruction.float() - x_enc) / stdev) ** 2
    hidden = (1 - mask)[:, None, :]
    return (err * hidden).sum() / (hidden.sum() * x_enc.shape[1]).clamp(min=1)


def random_patch_mask(n: int, generator: torch.Generator, device) -> torch.Tensor:
    """每個窗口隨機遮住 30% 的 patch（同一個窗口的所有通道遮同樣的位置，跟 MOMENT 一樣）。"""
    n_patches = TEACHER_BINS // PATCH_LEN
    k = round(MASK_RATIO * n_patches)
    order = torch.rand(n, n_patches, generator=generator).argsort(dim=1)
    patch = torch.ones(n, n_patches)
    patch.scatter_(1, order[:, :k], 0.0)
    return patch.repeat_interleave(PATCH_LEN, dim=1).to(device)


def batches(counts: np.ndarray, starts: np.ndarray, batch: int):
    for i in range(0, len(starts), batch):
        idx = starts[i : i + batch, None] + np.arange(TEACHER_BINS)
        yield i, torch.from_numpy(counts[idx].astype(np.float32)).cuda()


def val_split(groups: np.ndarray) -> tuple:
    """按時間分組切 80/20（GroupKFold 的第一折）。"""
    tr, va = next(GroupKFold(N_FOLDS).split(groups, groups=groups))
    return tr, va


def measure_batch(step, trainable: list, log) -> int:
    """D19：先用批次 1、2 量顯存，外推到預算內最大的批次。Adam 的狀態另外估（每個參數 8 bytes）。"""
    peaks = {}
    for b in (1, 2):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        step(b)
        peaks[b] = torch.cuda.max_memory_allocated()
    per_window = max(peaks[2] - peaks[1], 1)
    adam = 8 * sum(p.numel() for p in trainable)
    fixed = peaks[1] - per_window + adam
    batch = int(min(MAX_BATCH, (VRAM_BUDGET - fixed) // per_window))
    log(
        f"  顯存：批次 1 {peaks[1] / 2**30:.2f} GiB、批次 2 {peaks[2] / 2**30:.2f} GiB，"
        f"Adam 狀態 {adam / 2**30:.2f} GiB → 用批次 {batch}"
        f"（預估峰值 {(fixed + batch * per_window) / 2**30:.2f} GiB）"
    )
    if batch < 1:
        raise RuntimeError("批次 1 就超過顯存預算")
    return batch


class FinetunedHead:
    """包成跟 LinearHead 一樣的介面：predict_proba 收窗口起點，回傳機率。"""

    def __init__(self, net: Classifier, counts: np.ndarray):
        self.net = net
        self.counts = counts

    @torch.no_grad()
    def predict_proba(self, starts: np.ndarray) -> np.ndarray:
        self.net.eval()
        out = []
        for _, x in batches(self.counts, starts, 16):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(torch.softmax(self.net(x).float(), dim=1).cpu())
        return torch.cat(out).numpy()


def finetune(counts, starts, y, groups, n_classes: int, mode: str, log, seed: int = 0) -> tuple:
    """T6（mode="lora"）、T7（mode="full"）。

    回傳 (FinetunedHead, 挑中的設定, 每個 epoch 的驗證分數)。
    """
    torch.manual_seed(seed)
    moment = load_moment()
    freeze(moment)
    net = Classifier(moment, n_classes).cuda()
    if mode == "lora":
        body = add_lora(moment)
        moment.cuda()
        keep_input_grad(moment)
    else:
        body = list(moment.encoder.parameters()) + list(moment.patch_embedding.parameters())
        for p in body:
            p.requires_grad_(True)
    trainable = body + list(net.head.parameters())
    opt = torch.optim.AdamW(
        [{"params": body, "lr": LR[mode]}, {"params": net.head.parameters(), "lr": LR["head"]}],
        weight_decay=0.01,
    )
    tr, va = val_split(groups)
    tr = tr[::TRAIN_STRIDE]
    yt = torch.tensor(y)

    def step(b):
        net.train()
        idx = tr[:b]
        x = next(batches(counts, starts[idx], b))[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(net(x).float(), yt[idx].cuda())
        loss.backward()
        opt.zero_grad(set_to_none=True)

    batch = measure_batch(step, trainable, log)
    average = "binary" if n_classes == 2 else "macro"
    head = FinetunedHead(net, counts)
    history, best, best_state = [], -1.0, None
    g = np.random.default_rng(seed)
    for epoch in range(EPOCHS["supervised"]):
        t0 = time.perf_counter()
        net.train()
        order = g.permutation(tr)
        losses = []
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            x = next(batches(counts, starts[idx], len(idx)))[1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(net(x).float(), yt[idx].cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        pred = head.predict_proba(starts[va]).argmax(axis=1)
        score = round(float(f1_score(y[va], pred, average=average, zero_division=0)), 4)
        history.append({"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 4), "val": score})
        log(
            f"  第 {epoch + 1} 輪：loss {np.mean(losses):.4f}，驗證 {score}，"
            f"{time.perf_counter() - t0:.0f} 秒"
        )
        if score > best:
            best = score
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    best_epoch = max(history, key=lambda h: h["val"])["epoch"]
    chosen = {"mode": mode, "epoch": best_epoch, "batch": batch, "train_windows": len(tr)}
    return head, chosen, {"history": history, "peak_gib": _peak_gib()}


def self_supervise(counts, starts, groups, log, seed: int = 0) -> tuple:
    """T5：在正常窗口上用 MOMENT 的預訓練目標繼續訓練（LoRA）。回傳 (適應後的 MOMENT, 紀錄)。"""
    torch.manual_seed(seed)
    moment = load_moment(task="reconstruction")
    freeze(moment)
    body = add_lora(moment)
    moment.cuda()
    keep_input_grad(moment)
    head = list(moment.head.parameters())
    for p in head:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(
        [{"params": body, "lr": LR["lora"]}, {"params": head, "lr": LR["head"]}], weight_decay=0.01
    )
    tr, va = val_split(groups)
    gen = torch.Generator().manual_seed(seed)
    val_masks = random_patch_mask(len(va), gen, "cuda")  # 驗證固定同一組遮罩，各輪才能比較

    def step(b):
        moment.train()
        x = next(batches(counts, starts[tr[:b]], b))[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = ssl_loss(moment, x, random_patch_mask(b, gen, "cuda"))
        loss.backward()
        opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def val_loss():
        moment.eval()
        total = []
        for i, x in batches(counts, starts[va], 16):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total.append(ssl_loss(moment, x, val_masks[i : i + len(x)]).item() * len(x))
        return round(sum(total) / len(va), 4)

    batch = measure_batch(step, body + head, log)
    history = [{"epoch": 0, "val": val_loss()}]
    log(f"  訓練前：驗證的重建誤差 {history[0]['val']}")
    rng = np.random.default_rng(seed)
    best, best_state = history[0]["val"], None
    for epoch in range(EPOCHS["ssl"]):
        t0 = time.perf_counter()
        moment.train()
        order = rng.permutation(tr)
        losses = []
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            x = next(batches(counts, starts[idx], len(idx)))[1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ssl_loss(moment, x, random_patch_mask(len(idx), gen, "cuda"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = val_loss()
        history.append({"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 4), "val": val})
        log(
            f"  第 {epoch + 1} 輪：loss {np.mean(losses):.4f}，驗證 {val}，"
            f"{time.perf_counter() - t0:.0f} 秒"
        )
        if val < best:
            best = val
            best_state = copy.deepcopy({k: t.cpu() for k, t in moment.state_dict().items()})
    if best_state is not None:
        moment.load_state_dict(best_state)
    moment.eval()
    best_epoch = min(history, key=lambda h: h["val"])["epoch"]
    return moment, {
        "history": history,
        "epoch": best_epoch,
        "batch": batch,
        "peak_gib": _peak_gib(),
    }


def _peak_gib() -> float:
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)
