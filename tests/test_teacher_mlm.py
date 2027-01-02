import numpy as np

from canfl import baselines, metrics
from canfl.teacher import dataset, mlm
from canfl.teacher.text import Frames


def test_char_and_token_message_map():
    lines = ["0350 05 10", "02c0 00 new"]
    cmap = mlm.char_msg_map(lines)
    assert len(cmap) == len("\n".join(lines))
    assert cmap[0] == 0 and cmap[10] == -1 and cmap[11] == 1
    # 特殊詞元 (0,0)、第一條的詞元、換行詞元、第二條（前面帶空白）的詞元
    offsets = np.array([[0, 0], [0, 4], [10, 11], [15, 18]])
    assert mlm.token_msgs(offsets, cmap).tolist() == [-1, 0, -1, 1]


def _char_tok(texts, return_offsets_mapping=True, add_special_tokens=True):
    """假的斷詞器：每個字一個詞元，前後各加一個特殊詞元（offset (0,0)）。"""
    ids = [[1, *(ord(c) for c in t), 2] for t in texts]
    offs = [[(0, 0), *((i, i + 1) for i in range(len(t))), (0, 0)] for t in texts]
    return {"input_ids": ids, "offset_mapping": offs}


def test_encode_in_chunks_gives_same_result(monkeypatch):
    windows = [[f"{i:04x} 0{j} {j}" for j in range(8)] for i in range(5)]
    whole = mlm.encode(_char_tok, windows, "modernbert", segments=4)
    monkeypatch.setattr(mlm, "ENCODE_CHUNK", 3)  # 20 段分成 7 批
    parts = mlm.encode(_char_tok, windows, "modernbert", segments=4)
    assert len(whole) == len(parts) == 20
    for a, b in zip(whole, parts, strict=True):
        assert a.win == b.win and np.array_equal(a.ids, b.ids) and np.array_equal(a.msg, b.msg)
    assert parts[5].win == 1 and parts[5].msg.max() == 3  # 第 2 個窗口的第 2 段：報文 2、3


def test_mask_whole_messages():
    seq = mlm.Seq(0, np.arange(10, dtype=np.int32), np.array([-1, 0, 0, 1, 1, 1, 2, 2, 3, -1]))
    inp, lab = mlm.mask_messages(seq, 0.25, np.random.default_rng(0), mask_id=99)
    masked = np.nonzero(inp == 99)[0]
    msgs = set(seq.msg[masked].tolist())
    assert len(msgs) == 1 and -1 not in msgs  # 4 條的 25% → 1 條，整條遮住
    assert set(np.nonzero(seq.msg == next(iter(msgs)))[0]) == set(masked)
    assert (lab[masked] == seq.ids[masked]).all() and (lab[inp != 99] == -100).all()


def test_groups_cover_every_message_once():
    msg = np.array([-1, *np.repeat(np.arange(128), 3), -1])
    covered = np.zeros(128, int)
    for g in range(mlm.GROUPS):
        m = (msg >= 0) & (msg % mlm.GROUPS == g)
        covered[np.unique(msg[m])] += 1
    assert (covered == 1).all()


def _segment(n, kind="normal", inj_at=()):
    ts = np.arange(n) * 0.01
    inj = np.zeros(n, bool)
    inj[list(inj_at)] = True
    f = Frames(
        ts, np.full(n, 1, np.uint16), np.full(n, 1, np.uint8), np.zeros((n, 8), np.uint8), inj
    )
    return dataset.Segment("s", kind, f, np.full(n, 10.0))


def test_windows_stay_inside_blocks():
    segs = [_segment(1_000, "fuzzing", inj_at=[5])]
    blocks = [
        {"seg": 0, "start": 0, "end": 300, "part": "public"},
        {"seg": 0, "start": 300, "end": 1_000, "part": "test"},
    ]
    wins = dataset.make_windows(segs, blocks, size=128, labels={"normal": 0, "fuzzing": 3})
    assert wins["start"].tolist() == [0, 128, 300, 428, 556, 684, 812]  # 每塊從開頭切，不跨塊
    for w in wins:
        b = next(b for b in blocks if b["start"] <= w["start"] < b["end"])
        assert w["start"] + 128 <= b["end"] and w["part"] == b["part"]
    assert wins["label"].tolist() == [3, 0, 0, 0, 0, 0, 0]  # 只有含第 5 條的窗口是攻擊


def test_metrics_and_baselines():
    lab = np.array([0, 0, 0, 1, 2])
    s = np.array([0.1, 0.2, 0.3, 0.9, 0.25])
    r = metrics.evaluate(s, lab, thr=0.28, names={1: "fuzzing", 2: "accelerator"})
    assert r["auc"] == 5 / 6 and r["per_attack"]["fuzzing"]["recall"] == 1.0
    assert r["fpr"] == 1 / 3
    ids = [np.array([1, 1, 2]), np.array([1, 2, 2])]
    x = baselines.counts(ids + [np.array([7, 7, 7])], baselines.id_vocab(ids))
    assert x[2, -1] == 3  # 沒看過的 ID 算在最後一欄
    g = baselines.GapZ().fit(ids, [np.array([10.0, 10.2, 9.8]), np.array([9.9, 10.1, 10.0])])
    assert g.score([np.array([7, 7])], [np.array([1.0, 1.0])])[0] == baselines.Z_CAP


def test_char_and_token_field_map():
    lines = ["0350 05 10", "02c0 new"]  # 第二條 DLC 0：只有 ID 和間隔
    f = mlm.char_field_map(lines, "ibg")
    assert len(f) == len("\n".join(lines))
    ID_, B, G = mlm.FIELD_ID, mlm.FIELD_BYTE, mlm.FIELD_GAP
    assert f[:4].tolist() == [ID_] * 4 and f[4] == -1 and f[5:7].tolist() == [B, B]
    assert f[8:10].tolist() == [G, G] and f[10] == -1 and f[11:15].tolist() == [ID_] * 4
    assert f[16:19].tolist() == [G] * 3
    # 真的斷詞器會把空白黏在詞元前面：" 05" 從空白開始，要看下一個字
    offsets = np.array([[0, 0], [0, 4], [4, 7], [7, 10], [10, 11], [15, 19]])
    assert mlm.token_fields(offsets, f).tolist() == [-1, ID_, B, G, -1, G]
    # 沒有間隔（ib）時最後一個是位元組；只有 ID（i）時只有 ID
    assert mlm.char_field_map(["0350 05 28"], "ib")[8] == B
    assert set(mlm.char_field_map(["0350"], "i").tolist()) == {ID_}


def test_encode_with_fields_marks_every_message_token(monkeypatch):
    windows = [["0350 05 28 10", "02c0 00 new"] * 2 for _ in range(3)]
    seqs = mlm.encode(_char_tok, windows, "modernbert", segments=2, fields="ibg")
    plain = mlm.encode(_char_tok, windows, "modernbert", segments=2)
    for s, p in zip(seqs, plain, strict=True):
        assert np.array_equal(s.msg, p.msg) and p.fld is None
        # 報文裡的詞元都有欄位（假斷詞器每個字一個詞元：空白算 OTHER）；不屬於報文的是 -1
        assert ((s.fld >= 0) == (s.msg >= 0)).all()
        text = "\n".join(windows[0][:2])
        chars = [text[i] for i in range(len(text))]
        body = s.fld[1:-1]  # 去掉頭尾的特殊詞元
        assert [c for c, f in zip(chars, body, strict=True) if f == mlm.FIELD_OTHER] == [" "] * 5


class _FakeTeacher:
    """假的老師：被遮住詞元的 NLL 就是它原本的詞元編號，方便核對平均和遮了哪些位置。"""

    mask_id, pad_id = 9999, 0

    class model:  # noqa: N801
        @staticmethod
        def eval():
            pass

    def __init__(self):
        self.inputs = []

    def masked_nll(self, inp, labels):
        import torch

        lab = torch.from_numpy(labels)
        sel = lab != -100
        self.inputs.append(inp.copy())
        return lab[sel].float(), sel


def test_score_grouped_bytes_masks_only_bytes():
    windows = [["0350 05 28 10", "02c0 new"]]  # 第二條 DLC 0：沒有位元組
    seqs = mlm.encode(_char_tok, windows, "modernbert", segments=1, fields="ibg")
    t = _FakeTeacher()
    out = mlm.score_grouped_bytes(t, seqs, n_windows=1, n_msgs=2, seqs_per_batch=1)
    assert out[0, 0] == np.mean([ord(c) for c in "0528"])  # 只有位元組的字
    assert np.isnan(out[0, 1])
    s = seqs[0]
    rows = [r for inp in t.inputs for r in inp]  # 每批是補齊過的二維陣列
    assert len(rows) == 1  # 只有報文 0（第 0 組）有位元組
    for r in rows:  # 遮住的位置全是位元組，ID、間隔、空白都留著
        masked = np.nonzero(r[: len(s.ids)] == t.mask_id)[0]
        assert len(masked) == 4 and (s.fld[masked] == mlm.FIELD_BYTE).all()
