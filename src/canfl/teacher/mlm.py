"""2.2-2 到 2.2-6：老師的遮蓋填空訓練、分組遮打分數、逐個遮的對照（D34）。

- 斷詞用模型原本的斷詞器（D32）。每個詞元記下它屬於窗口裡的第幾條報文，換行和特殊詞元記 -1。
- 訓練：整條報文一起遮（那條報文的詞元全部換成 [MASK]），比例 15% 或 30%（D34）。只用 [MASK]、
  不做 BERT 的 80/10/10：Wettig 等（EACL 2023）發現只用 [MASK] 在多數任務最好。
- 打分數：分組遮。第 g 份副本遮住「報文編號 mod 8 == g」的報文，8 份副本合起來每條報文剛好被遮
  一次；報文分數＝被遮時那些詞元的平均負對數機率，窗口分數取平均（也記最大值）。
- 逐個遮（Salazar 2020 的 PLL）：一次只遮一個詞元，只拿來檢查分組遮（2.2-4）。
- BERT 一次只讀 512 個詞元：128 條窗口切成 4 段、每段 32 條，各段分開算（D34）。
- 只在遮住的位置算輸出層（詞表 5 萬多），不然 2 千個詞元的 logits 會吃掉好幾 GB 顯存。
"""

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

MODELS = {"modernbert": "answerdotai/ModernBERT-base", "bert": "bert-base-uncased"}
GROUPS = 8
ENCODE_CHUNK = 4096  # 一次斷詞幾段（只影響記憶體，不影響結果）


@dataclass
class Seq:
    """一段要餵給模型的詞元。msg 是每個詞元屬於窗口裡的第幾條報文（-1：換行、特殊詞元）。"""

    win: int  # 第幾個窗口
    ids: np.ndarray  # int32
    msg: np.ndarray  # int16
    fld: np.ndarray | None = None  # 2.2-20：每個詞元是哪個欄位（FIELD_*）；-1 是不屬於任何報文


# 2.2-20 分欄位打分：報文裡的詞元屬於哪個欄位。OTHER 是報文裡不屬於任何欄位的詞元（單獨的空白），
# 留著是為了「全部詞元平均」跟原本完全一樣。
FIELD_ID, FIELD_BYTE, FIELD_GAP, FIELD_OTHER = 0, 1, 2, 3
N_FIELDS = 4


def char_msg_map(msg_lines: list[str]) -> np.ndarray:
    total = sum(len(s) for s in msg_lines) + max(len(msg_lines) - 1, 0)
    arr = np.full(total, -1, np.int16)
    pos = 0
    for i, s in enumerate(msg_lines):
        arr[pos : pos + len(s)] = i
        pos += len(s) + 1
    return arr


def char_field_map(msg_lines: list[str], fields: str = "ibg") -> np.ndarray:
    """每個字屬於哪個欄位（FIELD_ID／BYTE／GAP）；空白和換行是 -1。

    一行是 `<ID> <位元組…> <間隔>`（text.message_text）：第一個字串是 ID；有 g 時最後一個是間隔；
    中間的都是位元組。
    """
    total = sum(len(s) for s in msg_lines) + max(len(msg_lines) - 1, 0)
    arr = np.full(total, -1, np.int8)
    pos = 0
    for s in msg_lines:
        parts = s.split(" ")
        p = pos
        for j, w in enumerate(parts):
            if j == 0:
                f = FIELD_ID
            elif "g" in fields and j == len(parts) - 1:
                f = FIELD_GAP
            else:
                f = FIELD_BYTE
            arr[p : p + len(w)] = f
            p += len(w) + 1
        pos += len(s) + 1
    return arr


def token_fields(offsets: np.ndarray, fmap: np.ndarray) -> np.ndarray:
    """每個詞元的第一個非空白字是哪個欄位（詞元前面常帶一個空白）；沒有就是 -1。"""
    s, e = offsets[:, 0], offsets[:, 1]
    out = np.full(len(s), -1, np.int8)
    if not len(fmap):
        return out
    first = fmap[np.clip(s, 0, len(fmap) - 1)]
    second = fmap[np.clip(s + 1, 0, len(fmap) - 1)]
    m = np.where(first >= 0, first, np.where(e - s > 1, second, -1))
    ok = e > s
    out[ok] = m[ok]
    return out


def token_msgs(offsets: np.ndarray, cmap: np.ndarray) -> np.ndarray:
    """每個詞元的第一個字落在哪條報文；落在換行上就看下一個字；特殊詞元（長度 0）是 -1。"""
    s, e = offsets[:, 0], offsets[:, 1]
    out = np.full(len(s), -1, np.int16)
    ok = e > s
    if not len(cmap):
        return out
    first = cmap[np.clip(s, 0, len(cmap) - 1)]
    second = cmap[np.clip(s + 1, 0, len(cmap) - 1)]
    m = np.where(first >= 0, first, np.where(e - s > 1, second, -1))
    out[ok] = m[ok]
    return out


def encode(
    tok, windows: list[list[str]], kind: str, segments: int = 1, fields: str | None = None
) -> list[Seq]:
    """把每個窗口的報文斷詞。segments>1 時每個窗口切成幾段（BERT），報文編號仍是窗口裡的編號。

    給 `fields`（2.2-20）時另外標每個詞元是哪個欄位（`Seq.fld`）。
    """
    texts, owners, offsets_msg, fmaps = [], [], [], []
    for w, msg_lines in enumerate(windows):
        k = len(msg_lines) // segments
        for p in range(segments):
            part = msg_lines[p * k : (p + 1) * k]
            texts.append("\n".join(part))
            owners.append(w)
            offsets_msg.append((p * k, char_msg_map(part)))
            fmaps.append(char_field_map(part, fields) if fields else None)
    # BERT 上限 512 個詞元：32 條一段實測最多 509 個，保險起見截斷（被截掉的報文分數是 NaN）
    limit = {"truncation": True, "max_length": 512} if kind == "bert" else {}
    seqs = []
    # 分批斷詞：斷詞器回傳的 Python 串列很佔記憶體（11/14 主機二事故），每批轉成 numpy 就丟掉
    for c in range(0, len(texts), ENCODE_CHUNK):
        enc = tok(
            texts[c : c + ENCODE_CHUNK],
            return_offsets_mapping=True,
            add_special_tokens=True,
            **limit,
        )
        for j, ids in enumerate(enc["input_ids"]):
            i = c + j
            base, cmap = offsets_msg[i]
            off = np.asarray(enc["offset_mapping"][j], np.int64)
            msg = token_msgs(off, cmap)
            fld = None
            if fmaps[i] is not None:
                fld = token_fields(off, fmaps[i])
                fld = np.where((msg >= 0) & (fld < 0), FIELD_OTHER, fld)
                fld = np.where(msg >= 0, fld, -1).astype(np.int8)
            msg = np.where(msg >= 0, msg + base, -1).astype(np.int16)
            seqs.append(Seq(owners[i], np.asarray(ids, np.int32), msg, fld))
        del enc
    return seqs


def mask_messages(seq: Seq, ratio: float, rng: np.random.Generator, mask_id: int):
    """訓練用：隨機挑 ratio 的報文，整條遮住。回傳 (input_ids, labels)。"""
    present = np.unique(seq.msg[seq.msg >= 0])
    k = max(1, int(round(ratio * len(present))))
    chosen = rng.choice(present, size=k, replace=False)
    m = np.isin(seq.msg, chosen)
    inp = seq.ids.copy()
    inp[m] = mask_id
    labels = np.full_like(seq.ids, -100)
    labels[m] = seq.ids[m]
    return inp, labels


def pad(rows: list[np.ndarray], value: int) -> np.ndarray:
    n = max(len(r) for r in rows)
    out = np.full((len(rows), n), value, np.int64)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out


class Teacher:
    """包住 ModernBERT 或 BERT：分開拿最後一層的隱藏狀態和輸出層，只在需要的位置算 logits。"""

    def __init__(self, kind: str, path: str | None = None, scratch: bool = False, device="cuda"):
        from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

        name = path or MODELS[kind]
        self.kind = kind
        self.tok = AutoTokenizer.from_pretrained(name)
        # ModernBERT 預設用 torch.compile 編譯部分層，主機一沒有 C 編譯器；關掉只影響速度
        extra = {"reference_compile": False} if kind == "modernbert" else {}
        if scratch:
            cfg = AutoConfig.from_pretrained(name, **extra)
            self.model = AutoModelForMaskedLM.from_config(cfg, attn_implementation="sdpa")
        else:
            self.model = AutoModelForMaskedLM.from_pretrained(
                name, attn_implementation="sdpa", **extra
            )
        self.model.to(device)
        self.device = device
        self.mask_id = self.tok.mask_token_id
        self.pad_id = self.tok.pad_token_id

    def hidden(self, ids: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
        body = self.model.model if self.kind == "modernbert" else self.model.bert
        return body(input_ids=ids, attention_mask=att).last_hidden_state

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.kind == "modernbert":
            return self.model.decoder(self.model.head(h))
        return self.model.cls(h)

    def masked_nll(self, inp: np.ndarray, labels: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """回傳 (遮住位置的負對數機率, 遮住位置的布林遮罩)。"""
        ids = torch.from_numpy(inp).to(self.device)
        lab = torch.from_numpy(labels).to(self.device)
        att = (ids != self.pad_id).long()
        sel = lab != -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.hidden(ids, att)
            logit = self.logits(h[sel])
        nll = F.cross_entropy(logit.float(), lab[sel], reduction="none")
        return nll, sel

    def masked_stats(self, inp: np.ndarray, labels: np.ndarray):
        """同 masked_nll，另外回傳遮住位置的最大預測機率 p_max（2.2-14 的 confidence 分數）。"""
        ids = torch.from_numpy(inp).to(self.device)
        lab = torch.from_numpy(labels).to(self.device)
        att = (ids != self.pad_id).long()
        sel = lab != -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.hidden(ids, att)
            logit = self.logits(h[sel])
        logp = F.log_softmax(logit.float(), dim=-1)
        nll = -logp.gather(1, lab[sel].unsqueeze(1)).squeeze(1)
        pmax = logp.max(dim=-1).values.exp()
        return nll, sel, pmax

    def save(self, path) -> None:
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)


def train(
    t: Teacher,
    train_seqs: list[Seq],
    val_seqs: list[Seq],
    ratio: float,
    epochs: float,
    lr: float,
    batch: int,
    accum: int,
    out_dir,
    log,
    seed: int = 0,
    max_minutes: float | None = None,
    eval_every: int = 100,
) -> dict:
    """遮蓋填空訓練；驗證損失（固定的遮法）最低的存成 out_dir/best。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vrng = np.random.default_rng(1234)
    val_masks = [mask_messages(s, ratio, vrng, t.mask_id) for s in val_seqs]
    params = [p for p in t.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, betas=(0.9, 0.98), eps=1e-6)
    per_epoch = math.ceil(len(train_seqs) / batch / accum)
    total = max(1, int(per_epoch * epochs))
    warm = max(1, int(0.06 * total))

    def lr_at(step):
        return step / warm if step < warm else max(0.0, (total - step) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    def val_loss():
        t.model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val_masks), batch):
                chunk = val_masks[i : i + batch]
                nll, _ = t.masked_nll(
                    pad([c[0] for c in chunk], t.pad_id), pad([c[1] for c in chunk], -100)
                )
                tot += float(nll.sum())
                n += int(nll.numel())
        t.model.train()
        return tot / max(n, 1)

    hist = {"step": [], "train": [], "val": [], "minutes": []}
    best = val_loss()
    log(f"start val_loss={best:.4f} total_updates={total} per_epoch={per_epoch}")
    (
        hist["step"].append(0),
        hist["train"].append(None),
        hist["val"].append(best),
        hist["minutes"].append(0),
    )
    t.save(out_dir / "best")
    t.model.train()
    t0 = time.time()
    step, run_loss, run_n, micro, tokens = 0, 0.0, 0, 0, 0
    stop = False

    def checkpoint(minutes):
        nonlocal best, run_loss, run_n
        v = val_loss()
        if not np.isfinite(v):
            raise FloatingPointError(f"驗證損失變成 {v}（step {step}），停止訓練")
        tr = run_loss / run_n if run_n else None
        hist["step"].append(step), hist["train"].append(tr)
        hist["val"].append(v), hist["minutes"].append(round(minutes, 1))
        rate = tokens / max(time.time() - t0, 1e-9)
        log(f"step {step}/{total} train={tr} val={v:.4f} {minutes:.1f} min {rate:.0f} tok/s")
        run_loss, run_n = 0.0, 0
        if v < best:
            best = v
            t.save(out_dir / "best")

    while step < total and not stop:
        order = rng.permutation(len(train_seqs))
        for i in range(0, len(order), batch):
            chunk = [
                mask_messages(train_seqs[j], ratio, rng, t.mask_id) for j in order[i : i + batch]
            ]
            inp = pad([c[0] for c in chunk], t.pad_id)
            nll, _ = t.masked_nll(inp, pad([c[1] for c in chunk], -100))
            loss = nll.mean()
            (loss / accum).backward()
            tokens += int((inp != t.pad_id).sum())
            run_loss += float(loss)
            run_n += 1
            micro += 1
            if micro % accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            minutes = (time.time() - t0) / 60
            if step % eval_every == 0:
                checkpoint(minutes)
            if max_minutes and minutes > max_minutes:
                stop = True
                log(f"time limit {max_minutes} min reached at step {step}")
            if step >= total or stop:
                break
    if hist["step"][-1] != step:
        checkpoint((time.time() - t0) / 60)
    hist["best_val"] = best
    hist["updates"] = step
    hist["total_updates"] = total
    hist["stopped_by_time"] = bool(stop)
    hist["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return hist


@torch.no_grad()
def score_grouped(t: Teacher, seqs: list[Seq], n_windows: int, n_msgs: int, seqs_per_batch=2):
    """分組遮打分數。回傳每條報文的分數 [n_windows, n_msgs]（NaN：沒算到）。"""
    t.model.eval()
    tot = np.zeros((n_windows, n_msgs))
    cnt = np.zeros((n_windows, n_msgs))
    for i in range(0, len(seqs), seqs_per_batch):
        chunk = seqs[i : i + seqs_per_batch]
        inps, labs, owner = [], [], []
        for s in chunk:
            for g in range(GROUPS):
                m = (s.msg >= 0) & (s.msg % GROUPS == g)
                if not m.any():
                    continue
                inp = s.ids.copy()
                inp[m] = t.mask_id
                lab = np.full_like(s.ids, -100)
                lab[m] = s.ids[m]
                inps.append(inp), labs.append(lab), owner.append(s)
        nll, sel = t.masked_nll(pad(inps, t.pad_id), pad(labs, -100))
        nll = nll.cpu().numpy()
        rows, cols = np.nonzero(sel.cpu().numpy())
        msg_ids = np.array([owner[r].msg[c] for r, c in zip(rows, cols, strict=True)])
        wins = np.array([owner[r].win for r in rows])
        np.add.at(tot, (wins, msg_ids), nll)
        np.add.at(cnt, (wins, msg_ids), 1)
    with np.errstate(invalid="ignore"):
        return tot / cnt


@torch.no_grad()
def score_grouped_stats(t: Teacher, seqs: list[Seq], n_windows: int, n_msgs: int, seqs_per_batch=2):
    """同 score_grouped（遮法一樣），回傳每條報文的 (NLL, 1－平均 p_max)。

    兩個都是 [n_windows, n_msgs]，NaN 是沒算到。
    """
    t.model.eval()
    tot = np.zeros((n_windows, n_msgs))
    conf = np.zeros((n_windows, n_msgs))
    cnt = np.zeros((n_windows, n_msgs))
    for i in range(0, len(seqs), seqs_per_batch):
        chunk = seqs[i : i + seqs_per_batch]
        inps, labs, owner = [], [], []
        for s in chunk:
            for g in range(GROUPS):
                m = (s.msg >= 0) & (s.msg % GROUPS == g)
                if not m.any():
                    continue
                inp = s.ids.copy()
                inp[m] = t.mask_id
                lab = np.full_like(s.ids, -100)
                lab[m] = s.ids[m]
                inps.append(inp), labs.append(lab), owner.append(s)
        nll, sel, pmax = t.masked_stats(pad(inps, t.pad_id), pad(labs, -100))
        nll, pmax = nll.cpu().numpy(), pmax.cpu().numpy()
        rows, cols = np.nonzero(sel.cpu().numpy())
        msg_ids = np.array([owner[r].msg[c] for r, c in zip(rows, cols, strict=True)])
        wins = np.array([owner[r].win for r in rows])
        np.add.at(tot, (wins, msg_ids), nll)
        np.add.at(conf, (wins, msg_ids), 1.0 - pmax)
        np.add.at(cnt, (wins, msg_ids), 1)
    with np.errstate(invalid="ignore"):
        return tot / cnt, conf / cnt


@torch.no_grad()
def score_grouped_fields(
    t: Teacher, seqs: list[Seq], n_windows: int, n_msgs: int, seqs_per_batch=2
):
    """2.2-20：遮法同 score_grouped_stats（整條報文一起遮、8 組輪流），每條報文按欄位分開加總。

    回傳 (NLL 加總 [窗口, 報文, N_FIELDS], 詞元數 [窗口, 報文, N_FIELDS],
    最大詞元 NLL [窗口, 報文])。
    全部欄位加起來除以全部詞元數，就是原本每條報文的 NLL。`seqs` 要用 encode(..., fields=) 做。
    """
    t.model.eval()
    tot = np.zeros((n_windows, n_msgs, N_FIELDS))
    cnt = np.zeros((n_windows, n_msgs, N_FIELDS), np.int32)
    mx = np.full((n_windows, n_msgs), -np.inf)
    for i in range(0, len(seqs), seqs_per_batch):
        chunk = seqs[i : i + seqs_per_batch]
        inps, labs, owner = [], [], []
        for s in chunk:
            if s.fld is None:
                raise ValueError("encode 要給 fields 才有欄位")
            for g in range(GROUPS):
                m = (s.msg >= 0) & (s.msg % GROUPS == g)
                if not m.any():
                    continue
                inp = s.ids.copy()
                inp[m] = t.mask_id
                lab = np.full_like(s.ids, -100)
                lab[m] = s.ids[m]
                inps.append(inp), labs.append(lab), owner.append(s)
        nll, sel, _ = t.masked_stats(pad(inps, t.pad_id), pad(labs, -100))
        nll = nll.float().cpu().numpy()
        rows, cols = np.nonzero(sel.cpu().numpy())
        msg_ids = np.array([owner[r].msg[c] for r, c in zip(rows, cols, strict=True)])
        flds = np.array([owner[r].fld[c] for r, c in zip(rows, cols, strict=True)])
        wins = np.array([owner[r].win for r in rows])
        if (flds < 0).any():
            raise ValueError("有遮住的詞元沒有對到欄位")
        np.add.at(tot, (wins, msg_ids, flds), nll)
        np.add.at(cnt, (wins, msg_ids, flds), 1)
        np.maximum.at(mx, (wins, msg_ids), nll)
    mx[np.isneginf(mx)] = np.nan
    return tot, cnt, mx


@torch.no_grad()
def score_grouped_bytes(t: Teacher, seqs: list[Seq], n_windows: int, n_msgs: int, seqs_per_batch=2):
    """2.2-25：打分時只遮位元組，ID 和間隔留著給模型看（8 組輪流，分組方式同 score_grouped）。

    訓練時是整條報文一起遮；這裡只遮「報文編號 mod 8 == g」那些報文的位元組詞元，讓模型知道
    要猜的是哪個 ID 的位元組。回傳每條報文位元組詞元的平均 NLL [n_windows, n_msgs]；沒有位元組
    詞元的報文（DLC 0）是 NaN。`seqs` 要用 encode(..., fields=) 做。
    """
    t.model.eval()
    tot = np.zeros((n_windows, n_msgs))
    cnt = np.zeros((n_windows, n_msgs))
    for i in range(0, len(seqs), seqs_per_batch):
        chunk = seqs[i : i + seqs_per_batch]
        inps, labs, owner = [], [], []
        for s in chunk:
            if s.fld is None:
                raise ValueError("encode 要給 fields 才有欄位")
            for g in range(GROUPS):
                m = (s.msg >= 0) & (s.msg % GROUPS == g) & (s.fld == FIELD_BYTE)
                if not m.any():
                    continue
                inp = s.ids.copy()
                inp[m] = t.mask_id
                lab = np.full_like(s.ids, -100)
                lab[m] = s.ids[m]
                inps.append(inp), labs.append(lab), owner.append(s)
        if not inps:
            continue
        nll, sel = t.masked_nll(pad(inps, t.pad_id), pad(labs, -100))
        nll = nll.float().cpu().numpy()
        rows, cols = np.nonzero(sel.cpu().numpy())
        msg_ids = np.array([owner[r].msg[c] for r, c in zip(rows, cols, strict=True)])
        wins = np.array([owner[r].win for r in rows])
        np.add.at(tot, (wins, msg_ids), nll)
        np.add.at(cnt, (wins, msg_ids), 1)
    with np.errstate(invalid="ignore"):
        return tot / cnt


@torch.no_grad()
def score_pll(t: Teacher, seqs: list[Seq], n_windows: int, n_msgs: int, rows_per_batch=48):
    """逐個遮（PLL）：每次只遮一個詞元。回傳每條報文的平均分數，跟 score_grouped 同形狀。"""
    t.model.eval()
    tot = np.zeros((n_windows, n_msgs))
    cnt = np.zeros((n_windows, n_msgs))
    for s in seqs:
        pos = np.nonzero(s.msg >= 0)[0]
        for i in range(0, len(pos), rows_per_batch):
            p = pos[i : i + rows_per_batch]
            inp = np.repeat(s.ids[None, :], len(p), axis=0)
            lab = np.full_like(inp, -100)
            inp[np.arange(len(p)), p] = t.mask_id
            lab[np.arange(len(p)), p] = s.ids[p]
            nll, _ = t.masked_nll(inp.astype(np.int64), lab.astype(np.int64))
            np.add.at(tot[s.win], s.msg[p], nll.cpu().numpy())
            np.add.at(cnt[s.win], s.msg[p], 1)
    with np.errstate(invalid="ignore"):
        return tot / cnt
