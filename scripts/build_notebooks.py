# ruff: noqa: E501  (the notebook code and text are kept as long strings)
"""Build the three self-contained training notebooks in notebooks/ from the official code.

Every function the notebooks need is copied verbatim out of src/canfl (by name, with the
listed replacements), so the notebooks run with only the ROAD dataset and pip packages, and
stay identical to the official pipeline. Rerun after changing src/canfl:

    python scripts/build_notebooks.py
"""

import ast
import hashlib
import json
import subprocess
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "canfl"
OUT = ROOT / "notebooks"

META = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}


def _source(module, name, cls=None):
    path = SRC / f"{module}.py"
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    body = ast.parse(text).body
    if cls is not None:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == cls).body
    for node in body:
        if getattr(node, "name", None) == name:
            start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
            return textwrap.dedent("\n".join(lines[start - 1 : node.end_lineno]))
    raise KeyError(f"{module}.{cls + '.' if cls else ''}{name}")


def code(module, *names, cls=None, replace=()):
    """Verbatim source of the named top-level functions or classes, with checked replacements."""
    text = "\n\n\n".join(_source(module, n, cls) for n in names)
    for old, new in replace:
        if old not in text:
            raise ValueError(f"{module}: {old!r} not found")
        text = text.replace(old, new)
    return text


def between(module, first, last):
    """Verbatim module lines from the line starting with `first` to the one starting with `last`."""
    lines = (SRC / f"{module}.py").read_text(encoding="utf-8").splitlines()
    a = next(i for i, s in enumerate(lines) if s.startswith(first))
    b = next(i for i, s in enumerate(lines) if i >= a and s.startswith(last))
    return "\n".join(lines[a : b + 1])


def methods(module, cls, names, replace=()):
    text = "\n\n".join(textwrap.indent(_source(module, n, cls), "    ") for n in names)
    for old, new in replace:
        if old not in text:
            raise ValueError(f"{module}.{cls}: {old!r} not found")
        text = text.replace(old, new)
    return text


def write(name, cells):
    out = []
    for i, (kind, src) in enumerate(cells):
        lines = (src.strip("\n") + "\n").splitlines(keepends=True)
        lines[-1] = lines[-1].rstrip("\n")
        cell = {
            "cell_type": kind,
            "id": hashlib.sha1(f"{name}-{i}".encode()).hexdigest()[:8],
            "metadata": {},
            "source": lines,
        }
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        out.append(cell)
    nb = {"cells": out, "metadata": META, "nbformat": 4, "nbformat_minor": 5}
    path = OUT / name
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


SETUP_NOTE = """
**需要的東西**：ROAD 資料集（`road/ambient`、`road/attacks`，各有 `capture_metadata.json`）、Python 3.11、NVIDIA GPU，以及：

```bash
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
pip install transformers==4.57.6 numpy==1.26.4 matplotlib ipykernel
```

這三份 notebook 不需要其他程式檔，所有程式都寫在 notebook 裡（從 `can-fl` 的 `src/canfl` 原封不動抄過來，由 `scripts/build_notebooks.py` 產生）。
"""

# ---------------------------------------------------------------- 01 data

ROAD_CODE = "\n\n\n".join(
    [
        "WINDOW = 128\nBLOCK_S_V2 = 15.0  # D42：正常錄製的塊長\n"
        "MAX_GAP_S = 1.0  # 相鄰兩條隔超過 1 秒就當成不同次錄製\n"
        'RATIOS = {"public": 0.15, "val": 0.05, "test": 0.20}  # 其餘是本地',
        between("teacher/road", "CATEGORIES = [", "ATTACKS = "),
        code("teacher/text", "Frames", "same_id_gaps_ms"),
        code("teacher/dataset", "Segment"),
        code(
            "teacher/dataset",
            "make_windows",
            replace=(("def make_windows(", "def make_windows_base("),),
        ),
        code(
            "teacher/road",
            "read_log",
            "category",
            "injected_mask",
            "_cached",
            "load_segments",
            "_split",
            "_normal_parts",
            "_block_ranges",
            "attack_file_parts",
            "_make_blocks_v2",
            "make_windows",
            replace=(
                ("    from canfl.teacher.dataset import make_windows as mw\n\n", ""),
                (
                    "w = mw(segs, blocks, size, labels=LABELS)",
                    "w = make_windows_base(segs, blocks, size, labels=LABELS)",
                ),
            ),
        ),
    ]
)

SPLIT_CODE = "\n\n\n".join(
    [
        "EVAL_ATT = (250, 80)  # 評估集每種攻擊幾個窗口（測試、驗證）\n"
        'WINDOW_FIELDS = ("ts", "can_id", "dlc", "data", "gap_ms")',
        code("teacher/run", "normal_ok", "eval_sets", "val_attacks"),
        code("teacher/screen", "recording"),
        code("student/data", "uid_digest"),
        "@dataclass(frozen=True)\nclass RoadWindows:\n"
        + "\n".join(
            "    " + s
            for s in (
                "segments: list[Segment]",
                "table: np.ndarray",
                "recordings: np.ndarray",
                "groups: np.ndarray",
                "ambient: np.ndarray",
                "dev: np.ndarray",
                "calibration: np.ndarray",
                "test: np.ndarray",
            )
        )
        + "\n\n"
        + methods(
            "student/data",
            "RoadWindows",
            ("load", "hash", "public_normal", "vocab", "raw", "validate_training"),
            replace=(
                (
                    '        segments, _, table = run.load(WINDOW, "v2")',
                    "        segments = load_segments(ROAD_DIR, cache=CACHE_DIR)\n"
                    "        table = make_windows(segments, _make_blocks_v2(segments, seed=0), WINDOW)",
                ),
                ("screen.recording", "recording"),
                ("run.normal_ok", "normal_ok"),
                ("run.eval_sets", "eval_sets"),
                ("run.val_attacks", "val_attacks"),
                (
                    "frames.append(dataset.window_frames(self.segments, seg, start, WINDOW))",
                    "frames.append(self.segments[seg].frames[start : start + WINDOW])",
                ),
            ),
        ),
        code("student/prepare", "save_npz"),
        code("student/data", "write_json"),
    ]
)

TEXT_CODE = "\n\n\n".join(
    [
        'NEW = "new"\nFIELDS = ("ibg", "ib", "ig", "i")',
        code("teacher/text", "gap_token", "message_text"),
    ]
)

nb01 = [
    (
        "markdown",
        """
# 01 資料：讀 ROAD、切分、匯出給老師和學生

整條流程的**第 1 步**。讀原始 ROAD 資料集，照 ROAD v2 切分（D42：正常錄製 15 秒一塊、攻擊錄製整檔分），切成 128 條報文的窗口，匯出 02、03 要用的資料到 `WORK_DIR/data/`：

| 檔案 | 內容 | 誰用 |
|---|---|---|
| `local.npz` | 學生本地正常池 112,613 窗（種子 31 打亂） | 03 |
| `dev.npz` | 開發集 1,760 窗（正常 1,000＋攻擊 760） | 02 選存檔點、03 |
| `calibration.npz` | 校準集 8,334 窗（全是正常） | 02、03 定門檻 |
| `test.npz` | 測試集 3,090 窗（正常 1,000＋攻擊 2,090） | 02 評估老師；03 只在最後考一次 |
| `public.npz` | 公開組 37,862 窗 | 02 訓練老師、做知識包 |
| `manifest.json` | ID 詞彙表、各集合的編號雜湊、開發集哪些是台架錄的 | 02、03 |

第一次執行要解析原始檔（幾分鐘），解析結果存在 `WORK_DIR/frames-cache/`，之後就很快。
"""
        + SETUP_NOTE,
    ),
    ("markdown", "## Step 0：路徑設定（換電腦時只要改這裡）"),
    (
        "code",
        r"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROAD_DIR = Path.home() / "data" / "can-fl" / "raw" / "road"  # ROAD 資料集（裡面有 ambient/、attacks/）
WORK_DIR = Path.home() / "data" / "can-fl" / "demo-runs" / "nb-work"  # 01、02、03 的輸出都在這裡
CACHE_DIR = WORK_DIR / "frames-cache"  # 解析好的報文（第一次執行時建立）
DATA_DIR = WORK_DIR / "data"

# 定案版（只有主機二有；沒有就略過 Step 5 的對照）
OFFICIAL_RUNS = Path.home() / "data" / "can-fl" / "student-road" / "runs"
OFFICIAL_SHARED = OFFICIAL_RUNS / "road-student-followup-20261129" / "exp3" / "shared"
OFFICIAL_CALIBRATION = OFFICIAL_RUNS / "road-student-d25-20261129" / "shared" / "calibration.npz"

print(f"ROAD:   {ROAD_DIR}（{'找到' if ROAD_DIR.exists() else '找不到！'}）")
print(f"輸出:   {DATA_DIR}")
""",
    ),
    (
        "markdown",
        """
## 程式①：讀 ROAD、標注入報文、切片段、切塊、切窗口

從 `canfl.teacher.road`、`dataset`、`text` 原封不動抄過來。

- 一筆紀錄是 candump 格式 `(時間戳) can0 ID#資料`。報文沒有標籤：照 `capture_metadata.json` 的注入時間、ID、資料樣式標出注入的報文（Fuzzing 是區間內資料全 FF；Accelerator 整段當攻擊）。
- 相鄰兩條隔超過 1 秒就切成不同片段；每條報文記下「跟同一個 ID 上一條的間隔（毫秒）」。
- v2 切分：正常錄製每 15 秒一塊，照 15／5／60／20 分給公開／驗證／本地／測試；攻擊錄製整檔分（同一種攻擊的檔打亂，第 1 個給測試、第 2 個給公開、第 3 個給驗證）。偽裝版跟注入版放同一組。
- 每塊從頭切不重疊的 128 條窗口；窗口裡有注入報文就標成那種攻擊。
""",
    ),
    ("code", ROAD_CODE),
    (
        "markdown",
        """
## 程式②：開發集、校準集、測試集，匯出用的小函式

從 `canfl.teacher.run`、`screen`、`canfl.student.data`、`prepare` 抄過來。

- 開發集：驗證組正常窗抽 1,000（種子 7）＋驗證組每種攻擊抽 80（種子 8）。
- 校準集：驗證組其他的正常窗（8,334）。
- 測試集：測試組正常窗抽 1,000＋每種攻擊最多 250（種子 7）。
- 「正常窗」只用正常錄製的窗口（攻擊錄製裡沒被注入的時段不算）。
""",
    ),
    ("code", SPLIT_CODE),
    ("code", TEXT_CODE),
    (
        "markdown",
        "## Step 1：讀資料、建窗口表\n\n會檢查開發集 1,760、校準集 8,334、測試集 3,090 窗，數字不對就停下。",
    ),
    (
        "code",
        r"""
context = RoadWindows.load()
table = context.table

parts, part_counts = np.unique(table["part"], return_counts=True)
print(f"ROAD v2 總窗口數: {len(table):,}（每窗 128 條 CAN 報文）")
for p, c in zip(parts.tolist(), part_counts.tolist(), strict=True):
    n_atk = int((table["label"][table["part"] == p] > 0).sum())
    print(f"  {p:8s}: {c:7,d} 窗（其中攻擊窗 {n_atk:5,d}）")

local_idx = np.flatnonzero((table["part"] == "local") & context.ambient & (table["label"] == 0))
print(f"\n老師訓練用的公開正常窗: {int(context.public_normal.sum()):,}")
print(f"學生本地正常池:         {len(local_idx):,}")
print(f"校準集:                 {len(context.calibration):,}")
print(f"開發集:                 {len(context.dev):,}")
print(f"測試集:                 {len(context.test):,}")
""",
    ),
    ("markdown", "## Step 2：防洩漏檢查、ID 詞彙表、本地池順序"),
    (
        "code",
        r"""
context.validate_training(local_idx, "local")  # 跟開發、校準、測試集沒有交集，攻擊錄製也不重疊
vocab = context.vocab()  # 公開正常窗裡出現過的 CAN ID
local_order = np.random.default_rng(31).permutation(local_idx)  # 本地池全部、種子 31 打亂
seg_dyno = np.array([bool(getattr(s, "dyno", False)) for s in context.segments])
dyno_flags = seg_dyno[table["seg"][context.dev]]  # 開發集每個窗口是不是在台架上錄的
public_idx = np.flatnonzero(table["part"] == "public")

print("防洩漏檢查通過")
print(f"CAN ID 詞彙表: {len(vocab)} 個（另加 0 號代表沒看過的 ID）")
print(f"開發集台架窗口: {int(dyno_flags.sum())} / {len(dyno_flags)}")
""",
    ),
    (
        "markdown",
        "## Step 3：匯出 `data/`\n\n已經匯出過就只比對：內容一樣就不重寫，不一樣就停下。",
    ),
    (
        "code",
        r"""
manifest = {
    "split": "v2",
    "window": WINDOW,
    "window_table_hash": context.hash,
    "id_vocab": vocab.tolist(),
    "attack_labels": {str(k): v for k, v in ATTACKS.items()},
    "local_seed": 31,
    "local_pool_size": len(local_idx),
    "local_training_size": len(local_order),
    "local_uid_sha256": uid_digest(local_order),
    "dev_uid_sha256": uid_digest(context.dev),
    "calibration_uid_sha256": uid_digest(context.calibration),
    "test_uid_sha256": uid_digest(context.test),
    "public_uid_sha256": uid_digest(public_idx),
    "dev_windows": len(context.dev),
    "calibration_windows": len(context.calibration),
    "test_windows": len(context.test),
    "public_windows": len(public_idx),
    "development_dyno": dyno_flags.tolist(),
}

if (DATA_DIR / "manifest.json").exists():
    old = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    changed = [k for k, v in manifest.items() if old.get(k) != v]
    if changed:
        raise ValueError(f"{DATA_DIR} 已有不同的資料（{changed}）：請換資料夾，或手動刪掉再跑。")
    print("data/ 已存在、內容一致：不重寫。")
else:
    DATA_DIR.mkdir(parents=True)  # 資料夾在但沒有 manifest（上次沒寫完）會在這裡停下
    save_npz(DATA_DIR / "local.npz", **context.raw(local_order))
    for name, idxs in (
        ("dev", context.dev),
        ("calibration", context.calibration),
        ("test", context.test),
    ):
        save_npz(
            DATA_DIR / f"{name}.npz",
            **context.raw(idxs),
            label=table["label"][idxs],
            recording_group=context.groups[idxs],
        )
    save_npz(
        DATA_DIR / "public.npz",
        **context.raw(public_idx),
        label=table["label"][public_idx],
        recording_group=context.groups[public_idx],
        recording=context.recordings[public_idx],
        teacher_seen=context.public_normal[public_idx],
    )
    write_json(DATA_DIR / "manifest.json", manifest)
    print("已匯出 data/：")
for p in sorted(DATA_DIR.iterdir()):
    print(f"  {p.name:18s} {p.stat().st_size / 1e6:8.2f} MB")
""",
    ),
    ("markdown", "## Step 4：看一個窗口：老師讀的文字、學生讀的數字"),
    (
        "code",
        r"""
row = context.raw(local_order[:1])
print("=== 老師讀的文字（前 5 條；ID、位元組、跟同一個 ID 上一條的間隔毫秒）===")
for k in range(5):
    print("  " + message_text(row["can_id"][0, k], row["dlc"][0, k], row["data"][0, k], row["gap_ms"][0, k]))
print("\n=== 學生讀的原始數字（第 1 條；03 會把它換成 94 個數字）===")
print(f"  ID 0x{int(row['can_id'][0, 0]):03x}，DLC {int(row['dlc'][0, 0])}")
print(f"  位元組 {row['data'][0, 0].tolist()}，間隔 {row['gap_ms'][0, 0]:.3f} 毫秒")

print("\n=== 各類攻擊的窗口數（開發集 vs 測試集）===")
for lbl, name in ATTACKS.items():
    d_cnt = int((table["label"][context.dev] == lbl).sum())
    t_cnt = int((table["label"][context.test] == lbl).sum())
    print(f"  {name:30s} | dev={d_cnt:4d} | test={t_cnt:4d}")
""",
    ),
    (
        "markdown",
        "## Step 5：跟定案版對照（只在主機二）\n\n`local.npz`、`dev.npz`、`calibration.npz` 每個陣列跟定案版逐格比，manifest 的雜湊也比。",
    ),
    (
        "code",
        r"""
def same_npz(ours, ref):
    with np.load(ours) as x, np.load(ref) as y:
        if set(x.files) != set(y.files):
            return f"欄位不同：{sorted(x.files)} vs {sorted(y.files)}"
        diff = [k for k in x.files if not np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f")]
        return "逐格相同" if not diff else f"不同的欄位：{diff}"


if not OFFICIAL_SHARED.exists():
    print("這台沒有定案版的資料（在主機二），略過對照。")
else:
    official = json.loads((OFFICIAL_SHARED / "manifest.json").read_text(encoding="utf-8"))
    for k in (
        "window_table_hash",
        "id_vocab",
        "local_uid_sha256",
        "dev_uid_sha256",
        "calibration_uid_sha256",
        "test_uid_sha256",
        "development_dyno",
    ):
        print(f"  manifest {k:24s} {'相同' if official.get(k) == manifest[k] else '不同！'}")
    for name, ref in (
        ("local.npz", OFFICIAL_SHARED / "local.npz"),
        ("dev.npz", OFFICIAL_SHARED / "dev.npz"),
        ("calibration.npz", OFFICIAL_CALIBRATION),
    ):
        print(f"  {name:16s} {same_npz(DATA_DIR / name, ref)}")
""",
    ),
]

# ---------------------------------------------------------------- 02 teacher

MLM_CODE = "\n\n\n".join(
    [
        'MODELS = {"modernbert": "answerdotai/ModernBERT-base", "bert": "bert-base-uncased"}\n'
        "GROUPS = 8\nENCODE_CHUNK = 4096  # 一次斷詞幾段（只影響記憶體，不影響結果）\n"
        "FIELD_ID, FIELD_BYTE, FIELD_GAP, FIELD_OTHER = 0, 1, 2, 3\nN_FIELDS = 4",
        code("teacher/mlm", "Seq"),
        code(
            "teacher/mlm",
            "char_msg_map",
            "char_field_map",
            "token_fields",
            "token_msgs",
            "encode",
            "mask_messages",
            "pad",
            "Teacher",
            "train",
            "score_grouped_stats",
        ),
    ]
)

PACK_CODE = "\n\n\n".join(
    [
        "PACK_SIZE = 8192\nPACK_SEED = 2311\nMSG_DIMS, WIN_DIMS = 32, 64\nHIDDEN = 768\n"
        'WINDOW_FIELDS = ("ts", "can_id", "dlc", "data", "gap_ms")',
        code("teacher/screen", "strat_pick", "window_scores", "_auc"),
        code("student/data", "uid_digest", "write_json", "read_npz"),
        code("student/prepare", "save_npz"),
        r'''
def window_lines(arr, row, decimals=0, fields="ibg"):
    """一個窗口的 128 條報文寫成文字（同 dataset.window_lines，改從匯出的陣列讀）。"""
    return [
        message_text(
            arr["can_id"][row, k], arr["dlc"][row, k], arr["data"][row, k], arr["gap_ms"][row, k],
            decimals, fields,
        )
        for k in range(WINDOW)
    ]


def families(labels):
    names = {0: "normal", **ATTACKS}
    return np.array([names[int(v)].removeprefix("masq_") for v in labels])


class FrozenFM:
    """凍結的老師（同 fm_pack.FrozenFM）：分組遮的報文 NLL、最後一層的報文特徵。

    root 是老師的資料夾（config.json＋best/）；給 expected_sha 時權重的 SHA256 要一樣。
    """

    def __init__(self, root, name, expected_sha=None):
        root = Path(root)
        self.name, self.cfg = name, json.loads((root / "config.json").read_text())
        with (root / "best" / "model.safetensors").open("rb") as stream:
            self.sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected_sha and self.sha != expected_sha:
            raise ValueError("老師權重的 SHA256 跟登記的不一樣。")
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
        self.teacher = Teacher(self.cfg["kind"], path=str(root / "best"), device=device)
        self.device = device

    def _seqs(self, arr, rows):
        texts = [window_lines(arr, int(r), self.cfg["decimals"], self.cfg["fields"]) for r in rows]
        return encode(self.teacher.tok, texts, self.cfg["kind"], self.cfg["segments"])
'''
        + "\n"
        + methods(
            "student/fm_pack",
            "FrozenFM",
            ("message_nll", "message_features"),
            replace=(
                (
                    "def message_nll(self, context, ids, chunk=128):",
                    "def message_nll(self, arr, ids, chunk=128):",
                ),
                ("self._seqs(context, part)", "self._seqs(arr, part)"),
                ("mlm.score_grouped_stats(", "score_grouped_stats("),
                ("data.WINDOW", "WINDOW"),
                (
                    "def message_features(self, context, ids, sink, chunk=32, seqs_per_batch=16):",
                    "def message_features(self, arr, ids, sink, chunk=32, seqs_per_batch=16):",
                ),
                ("pad = self.teacher.pad_id", "pad_id = self.teacher.pad_id"),
                ("for s in batch], pad))", "for s in batch], pad_id))"),
                ("(tokens != pad).long()", "(tokens != pad_id).long()"),
                ("mlm.pad(", "pad("),
            ),
        ),
        code("student/fm_pack", "fit_pca", "project", "_blocks", "_window_means", "file_bytes"),
        code(
            "student/fm_pack",
            "materialize",
            replace=(
                (
                    "def materialize(context, fm_name, fm_sha, ids, positions, nll, features, out, meta):",
                    "def materialize(P, pack_rows, fm_name, fm_sha, positions, nll, features, out, meta, table_hash):",
                ),
                (
                    "    out.mkdir(parents=True)\n    raw = context.raw(ids)",
                    '    ids = P["window_uid"][pack_rows]\n    out.mkdir(parents=True)\n'
                    '    raw = {k: P[k][pack_rows] for k in ("window_uid", *WINDOW_FIELDS)}',
                ),
                ("screen.window_scores(", "window_scores("),
                ("seen = context.public_normal[ids]", 'seen = P["teacher_seen"][pack_rows]'),
                ("data.WINDOW", "WINDOW"),
                ('labels = context.table["label"][ids] > 0', 'labels = P["label"][pack_rows] > 0'),
                ("family=context.families(ids),", 'family=families(P["label"][pack_rows]),'),
                (
                    "recording_group=context.groups[ids],",
                    'recording_group=P["recording_group"][pack_rows],',
                ),
                (
                    "np.unique(context.recordings[ids], return_counts=True)",
                    'np.unique(P["recording"][pack_rows], return_counts=True)',
                ),
                (
                    "np.unique(context.families(ids), return_counts=True)",
                    'np.unique(families(P["label"][pack_rows]), return_counts=True)',
                ),
                ('"commit": run.commit(),', '"commit": "notebook",'),
                ('"window_table_hash": context.hash,', '"window_table_hash": table_hash,'),
                ("data.uid_digest(ids)", "uid_digest(ids)"),
                ("data.write_json(", "write_json("),
            ),
        ),
    ]
)

ATTACK_NAMES = between("teacher/road", "CATEGORIES = [", "ATTACKS = ")

TEACHER_REF = json.loads(
    (ROOT / "results/student-road-d25-20261129/stage4/teacher-test-reference.json").read_text(
        encoding="utf-8"
    )
)
REF_LINE = (
    "# 定案老師（種子 0）的測試集成績\n"
    "# 來源 results/student-road-d25-20261129/stage4/teacher-test-reference.json\n"
    "TEACHER_REFERENCE = "
    + repr(
        {
            "q99": TEACHER_REF["q99"],
            "pooled_auc": TEACHER_REF["pooled_auc"],
            "macro_auc": TEACHER_REF["macro_auc"],
            "tpr": TEACHER_REF["tpr"],
            "fpr": TEACHER_REF["fpr"],
            "per_class": {k: v["auc"] for k, v in TEACHER_REF["per_class"].items()},
        }
    )
)

nb02 = [
    (
        "markdown",
        """
# 02 老師（ModernBERT）：訓練、評估、做知識包

整條流程的**第 2 步**，讀 01 匯出的 `WORK_DIR/data/`：

1. 挑訓練窗（公開組正常錄製 28,909 窗，`default_rng(0)` 打亂）和選存檔點的驗證窗（開發集正常窗按錄製分層抽 300，種子 11）。
2. 每條報文寫成一行文字（`ID 位元組 間隔`），128 條切 4 段、每段 32 條；訓練時每段整條遮 15%（5 條）。
3. 訓練 ModernBERT-base：3 epochs、batch 16、accum 4、lr 1e-4，驗證損失最低的存成 `best/`。
4. 打分：8 組輪流遮，每條報文一個 NLL，窗口分數取最高 5 條平均；校準集 8,334 窗的 q99 當門檻；**用測試集 3,090 窗**評估老師。
5. 知識包：公開組 37,862 窗用種子 2311 打亂、取前 8,192 窗（不看標籤），老師跑一次：分數＋每條報文 32 維特徵（最後一層 768 維取平均 → PCA）。
6. 跟定案版對照（只在主機二）。

GPU 運算有非確定性：同一個種子重練也不會跟定案老師一模一樣（正式程式自己重跑也一樣）。要拿定案老師往下做，設 `USE_FINAL_TEACHER = True` 並給它的資料夾。ModernBERT-base 第一次用時會從 Hugging Face 下載。
"""
        + SETUP_NOTE,
    ),
    (
        "markdown",
        """
## Step 0：開關與路徑

- `SMOKE_TEST = True`：快速跑通（老師 256 窗、0.2 epoch；評估和知識包各抽 256 窗）；`False`＝正式版。**03 要設成一樣**。
- `USE_FINAL_TEACHER = True`：略過 Step 3 的訓練，Step 4、5 用 `FINAL_TEACHER_DIR` 的老師（會比對 SHA256）。
- 正式版的輸出資料夾已存在就停下、不覆蓋；快速測試的會先清掉再寫。
""",
    ),
    (
        "code",
        r'''
import hashlib
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

# ===== 開關 =====
SMOKE_TEST = True  # 正式全量請改成 False（03 也要一起改）
USE_FINAL_TEACHER = False  # True：略過訓練，Step 4、5 用 FINAL_TEACHER_DIR 的老師

WORK_DIR = Path.home() / "data" / "can-fl" / "demo-runs" / "nb-work"  # 跟 01 一樣
DATA_DIR = WORK_DIR / "data"
TEACHER_OUT = WORK_DIR / ("teacher-smoke" if SMOKE_TEST else "teacher")
K_DIR = WORK_DIR / ("K-smoke" if SMOKE_TEST else "K")
PACK_OUT = K_DIR / "all"

# 定案老師（config.json＋best/），只有拿到這個資料夾才用得到
FINAL_TEACHER_DIR = Path.home() / "data" / "can-fl" / "teacher-road" / "runs" / "scr-data-ep3-s0-20261127"
FINAL_TEACHER_SHA256 = "9973f76e97fe8710c4c272a73b6313c8c266b238ea0ad7a0e547e24fef856e28"
# 定案的知識包（只有主機二有；沒有就略過 Step 6 的知識包對照）
OFFICIAL_PACK = Path.home() / "data" / "can-fl" / "student-road" / "runs" / "student-fm-guided-20261129" / "K" / "all"

# 跟定案老師的 config.json 一樣的設定
CFG = {
    "split": "v2",
    "kind": "modernbert",
    "scratch": False,
    "ratio": 0.15,
    "window": 128,
    "decimals": 0,
    "fields": "ibg",
    "seed": 0,
    "epochs": 0.2 if SMOKE_TEST else 3.0,
    "lr": 1e-4,
    "batch": 16,
    "accum": 4,
    "max_train": 256 if SMOKE_TEST else 0,
    "n_val": 64 if SMOKE_TEST else 300,
    "max_minutes": 10.0 if SMOKE_TEST else 210.0,
    "eval_every": 10 if SMOKE_TEST else 100,
    "segments": 4,
    "train_source": "ambient",
    "ckpt_val": "strat",
}
EVAL_N = 128 if SMOKE_TEST else None  # 快速測試：校準、測試的正常、測試的攻擊各隨機抽 128 窗
PACK_N = 256 if SMOKE_TEST else 8192
GPU_FRACTION = 10 / 16  # 顯存峰值約 10 GB
WINDOW = 128

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)


def fresh_dir(path):
    """快速測試：清掉舊的再寫；正式版：已存在就停下，不覆蓋。"""
    if path.exists():
        if not SMOKE_TEST:
            raise FileExistsError(f"{path} 已存在：正式版不覆蓋，請改名或手動刪掉再跑。")
        shutil.rmtree(path)


print(f"Device: {device}；模式：{'SMOKE_TEST' if SMOKE_TEST else 'FORMAL'}；"
      f"老師：{'定案老師' if USE_FINAL_TEACHER else 'Step 3 剛練的'}")
''',
    ),
    (
        "markdown",
        "## 程式①：報文寫成文字（照抄 `canfl.teacher.text`）\n\n一條報文寫成 `ID 位元組… 間隔`，例如 `0350 05 28 84 66 6d 00 00 a2 10`；間隔是同一個 ID 跟上一條的毫秒數，第一次出現寫 `new`。",
    ),
    ("code", ATTACK_NAMES + "\n\n\n" + TEXT_CODE),
    (
        "markdown",
        """
## 程式②：ModernBERT 老師（照抄 `canfl.teacher.mlm`）

- `encode`：斷詞，記下每個詞元屬於第幾條報文；128 條切 4 段。
- `train`：每段隨機挑 15% 的報文整條遮住，學著填回去；每 `eval_every` 次更新算一次驗證損失，最低的存成 `best/`。
- `score_grouped_stats`：打分時 8 組輪流遮（第 g 組遮編號除以 8 餘 g 的報文），每條報文剛好被遮一次。
""",
    ),
    ("code", MLM_CODE),
    (
        "markdown",
        """
## 程式③：選窗、打分、知識包（照抄 `canfl.teacher.screen`、`canfl.student.fm_pack`）

- `strat_pick`：按錄製檔分層抽樣；`window_scores`：窗口分數＝最高 5 條報文的平均；`_auc`：AUROC。
- `FrozenFM`：凍結的老師，算每條報文的 NLL 和最後一層的特徵（同一條報文的詞元取平均 → 768 維）。
- `fit_pca`、`project`：768 維壓成 32 維、各除以標準差；`materialize`：寫出知識包的 7 個檔。
""",
    ),
    ("code", PACK_CODE + "\n\n\n" + REF_LINE),
    (
        "markdown",
        "## Step 1：讀資料、挑訓練窗和驗證窗\n\n選存檔點的驗證窗只從開發集挑，**不碰校準集**（校準集留給 Step 4 定門檻，也留給學生）。",
    ),
    (
        "code",
        r"""
data_manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
with np.load(DATA_DIR / "public.npz") as z:
    P = {k: z[k] for k in z.files}
with np.load(DATA_DIR / "dev.npz") as z:
    DEV = {k: z[k] for k in z.files}

rng = np.random.default_rng(0)
train_rows = rng.permutation(np.flatnonzero(P["teacher_seen"]))  # 公開組正常錄製的窗口
if CFG["max_train"]:
    train_rows = train_rows[: CFG["max_train"]]
train_ids = P["window_uid"][train_rows]

normal_rows = np.flatnonzero(DEV["label"] == 0)  # 開發集的 1,000 個正常窗
val_ids = strat_pick(DEV["window_uid"][normal_rows], DEV["recording_group"][normal_rows], CFG["n_val"])
val_rows = np.searchsorted(DEV["window_uid"][normal_rows], val_ids)
val_rows = normal_rows[val_rows]
assert np.array_equal(DEV["window_uid"][val_rows], val_ids)

print(f"老師訓練正常窗:   {len(train_rows):,}（正式全量 28,909）")
print(f"選存檔點的驗證窗: {len(val_rows):,}（開發集正常窗，按錄製分層）")
print(f"訓練窗順序的雜湊: {uid_digest(train_ids)}")
print(f"驗證窗的雜湊:     {uid_digest(val_ids)}")
""",
    ),
    ("markdown", "## Step 2：寫成文字、切 4 段、預覽整條遮蓋"),
    (
        "code",
        r"""
tok = AutoTokenizer.from_pretrained(MODELS[CFG["kind"]])  # 只拿斷詞器來預覽，模型在 Step 3 才建
sample = [window_lines(P, int(train_rows[0]), CFG["decimals"], CFG["fields"])]
sample_seqs = encode(tok, sample, CFG["kind"], CFG["segments"])
print("=== 第 1 個訓練窗的前 3 條文字 ===")
for line in sample[0][:3]:
    print(f"  {line}")
_, labels0 = mask_messages(sample_seqs[0], CFG["ratio"], np.random.default_rng(42), tok.mask_token_id)
masked = sorted(set(sample_seqs[0].msg[labels0 != -100].tolist()))
print(f"\n1 個窗口切 {len(sample_seqs)} 段，每段詞元數: {[len(s.ids) for s in sample_seqs]}")
print(f"第 1 段整條被遮的報文（{len(masked)} 條 / 32 條）: {masked}")
""",
    ),
    (
        "markdown",
        "## Step 3：訓練 ModernBERT\n\n每次執行都從預訓練的 ModernBERT 重新開始（先設種子再建模型）。正式版約 2 小時 15 分鐘（RTX 4060 Ti），`USE_FINAL_TEACHER = True` 時略過。",
    ),
    (
        "code",
        r"""
hist = None
if USE_FINAL_TEACHER:
    print("USE_FINAL_TEACHER = True：略過訓練。")
else:
    fresh_dir(TEACHER_OUT)
    TEACHER_OUT.mkdir(parents=True)
    torch.manual_seed(CFG["seed"])
    teacher = Teacher(CFG["kind"], scratch=CFG["scratch"], device=device)
    train_texts = [window_lines(P, int(r), CFG["decimals"], CFG["fields"]) for r in train_rows]
    val_texts = [window_lines(DEV, int(r), CFG["decimals"], CFG["fields"]) for r in val_rows]
    train_seqs = encode(teacher.tok, train_texts, CFG["kind"], CFG["segments"])
    val_seqs = encode(teacher.tok, val_texts, CFG["kind"], CFG["segments"])
    del train_texts, val_texts
    print(f"訓練段數: {len(train_seqs):,} | 驗證段數: {len(val_seqs):,}")
    config = CFG | {
        "train_windows": len(train_rows),
        "val_windows": len(val_rows),
        "train_uid_sha256": uid_digest(train_ids),
        "val_uid_sha256": uid_digest(val_ids),
    }
    write_json(TEACHER_OUT / "config.json", config)
    hist = train(
        teacher, train_seqs, val_seqs, CFG["ratio"], CFG["epochs"], CFG["lr"], CFG["batch"],
        CFG["accum"], TEACHER_OUT, print, seed=CFG["seed"], max_minutes=CFG["max_minutes"],
        eval_every=CFG["eval_every"],
    )
    write_json(TEACHER_OUT / "train.json", hist)
    print(f"\n訓練完成：best_val={hist['best_val']:.4f}，更新 {hist['updates']} 次")
    del teacher, train_seqs, val_seqs
    if device == "cuda":
        torch.cuda.empty_cache()

    pairs = [(s, v) for s, v in zip(hist["step"], hist["train"], strict=True) if v is not None]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    if pairs:
        ax.plot([p[0] for p in pairs], [p[1] for p in pairs], label="Train NLL", marker="o")
    ax.plot(hist["step"], hist["val"], label="Val NLL", marker="s")
    ax.set_xlabel("Update Step")
    ax.set_ylabel("Masked NLL")
    ax.set_title("Teacher (ModernBERT) loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.show()


def load_fm():
    if USE_FINAL_TEACHER:
        return FrozenFM(FINAL_TEACHER_DIR, FINAL_TEACHER_DIR.name, FINAL_TEACHER_SHA256)
    return FrozenFM(TEACHER_OUT, f"nb-teacher-{'smoke' if SMOKE_TEST else 'ep3'}")
""",
    ),
    (
        "markdown",
        "## Step 4：打分、校準 q99、測試集評估（**會用到測試集**）\n\n門檻＝校準集全部 8,334 窗的 q99。正式版要打 11,424 窗，約 40 分鐘。不想碰測試集就略過這一步，Step 5 不依賴它。",
    ),
    (
        "code",
        r"""
with np.load(DATA_DIR / "calibration.npz") as z:
    CAL = {k: z[k] for k in z.files}
with np.load(DATA_DIR / "test.npz") as z:
    TEST = {k: z[k] for k in z.files}

fm = load_fm()
print(f"評估的老師: {fm.name}（SHA256 {fm.sha}）")
cal_rows, test_rows = np.arange(len(CAL["window_uid"])), np.arange(len(TEST["window_uid"]))
if EVAL_N:
    pick = np.random.default_rng(0)
    cal_rows = np.sort(pick.choice(cal_rows, EVAL_N, replace=False))
    test_rows = np.sort(np.concatenate([
        pick.choice(np.flatnonzero(TEST["label"] == 0), EVAL_N, replace=False),
        pick.choice(np.flatnonzero(TEST["label"] > 0), EVAL_N, replace=False),
    ]))
cal_scores = window_scores(fm.message_nll(CAL, cal_rows), k=5)
test_scores = window_scores(fm.message_nll(TEST, test_rows), k=5)
test_labels = TEST["label"][test_rows]
del fm
if device == "cuda":
    torch.cuda.empty_cache()

q99 = float(np.quantile(cal_scores, 0.99))
normal_m, attack_m = test_labels == 0, test_labels > 0
per_class = {
    name: _auc(test_scores[normal_m], test_scores[test_labels == lbl])
    for lbl, name in ATTACKS.items()
    if (test_labels == lbl).any()
}
teacher_eval = {
    "q99": q99,
    "pooled_auc": _auc(test_scores[normal_m], test_scores[attack_m]),
    "macro_auc": float(np.mean(list(per_class.values()))),
    "tpr": float((test_scores[attack_m] > q99).mean()),
    "fpr": float((test_scores[normal_m] > q99).mean()),
}
ref = TEACHER_REFERENCE
print(f"\n{'':14s}{'這次':>10s}{'定案老師種子 0':>16s}")
for key, fmt in (("q99", ".4f"), ("pooled_auc", ".4f"), ("macro_auc", ".4f"), ("tpr", ".1%"), ("fpr", ".2%")):
    print(f"{key:14s}{teacher_eval[key]:>10{fmt}}{ref[key]:>16{fmt}}")
print("\n各類測試 AUROC（這次 / 定案）：")
for name, auc in sorted(per_class.items(), key=lambda kv: kv[1]):
    print(f"  {name:30s}: {auc:.4f} / {ref['per_class'][name]:.4f}")

fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.hist(test_scores[normal_m], bins=40, alpha=0.65, label="Normal", density=True)
ax.hist(test_scores[attack_m], bins=40, alpha=0.65, label="Attack", density=True)
ax.axvline(q99, color="red", linestyle="--", label=f"q99={q99:.3f}")
ax.set_xlabel("Window Top-5 NLL")
ax.set_title("Teacher score (test set)")
ax.legend()
plt.tight_layout()
plt.show()
""",
    ),
    (
        "markdown",
        "## Step 5（K 階段）：老師跑一次，做無標籤知識包\n\n公開組用種子 2311 打亂、取前 8,192 窗（不看標籤）。寫出 `windows.npz`、`fm_scores.npz`、`fm_feat_msg32.npz`、`fm_feat_win64.npz`、`pca.npz`、`labels.npz`（只給事後統計，學生不讀）、`manifest.json`。正式版約 35 分鐘；中間的特徵暫存檔約 1.6 GB，寫完會刪掉。",
    ),
    (
        "code",
        r"""
fm = load_fm()
order = np.random.default_rng(PACK_SEED).permutation(len(P["window_uid"]))  # 公開組全部窗口打亂
pack_rows = np.sort(order[:PACK_N])
print(f"知識包老師: {fm.name} | 窗口數: {len(pack_rows):,}（不看標籤）")

fresh_dir(PACK_OUT)
K_DIR.mkdir(parents=True, exist_ok=True)
nll = fm.message_nll(P, pack_rows)
cache_path = K_DIR / "features-cache.npy"
features = np.lib.format.open_memmap(
    cache_path, mode="w+", dtype=np.float16, shape=(len(pack_rows), WINDOW, HIDDEN)
)
fm.message_features(P, pack_rows, features)
features.flush()
meta = {"kind": "label-free", "held_family": None, "excluded_recordings": [], "source": "notebook 02"}
materialize(
    P, pack_rows, fm.name, fm.sha, np.arange(len(pack_rows)), nll, features, PACK_OUT, meta,
    data_manifest["window_table_hash"],
)
del features, fm
cache_path.unlink()
if device == "cuda":
    torch.cuda.empty_cache()

pack_manifest = json.loads((PACK_OUT / "manifest.json").read_text(encoding="utf-8"))
print(f"\nPCA 32 維保留的變化: {pack_manifest['pca_explained_share']['msg32']:.1%}（定案版 73.6%）")
print(f"老師分數平均 {pack_manifest['score_mean']:.4f}、標準差 {pack_manifest['score_std']:.4f}")
print("（定案版 4.1544、1.4809）")
for p in sorted(PACK_OUT.iterdir()):
    print(f"  {p.name:22s} {p.stat().st_size / 1e6:7.2f} MB")
""",
    ),
    (
        "markdown",
        "## Step 6：跟定案版對照（只在主機二）\n\n老師的訓練設定、驗證損失（第 0 步還沒訓練，應該完全一樣），以及知識包（用定案老師做的才會一樣）。",
    ),
    (
        "code",
        r"""
if not (FINAL_TEACHER_DIR / "config.json").exists():
    print("這台沒有定案老師的紀錄，略過老師對照。")
else:
    off = json.loads((FINAL_TEACHER_DIR / "config.json").read_text(encoding="utf-8"))
    print("① 老師訓練設定（這次 / 定案）")
    for k in CFG:
        if k in off:
            mark = "相同" if off[k] == CFG[k] else "不同"
            print(f"   {k:13s} {CFG[k]!s:>10s} / {off[k]!s:<10s} {mark}")
    print(f"   train_windows {len(train_rows):>10,d} / {off['train_windows']:<10,d}")
    if hist is not None:
        off_hist = json.loads((FINAL_TEACHER_DIR / "train.json").read_text(encoding="utf-8"))
        ov = dict(zip(off_hist["step"], off_hist["val"], strict=True))
        print("\n② 驗證損失（同一步數）")
        for s, v in zip(hist["step"], hist["val"], strict=True):
            if s in ov:
                print(f"   step {s:5d}: 這次 {v:.6f} | 定案 {ov[s]:.6f} | 差 {v - ov[s]:+.6f}")

if not (OFFICIAL_PACK / "manifest.json").exists() or not (PACK_OUT / "manifest.json").exists():
    print("\n沒有定案的知識包或還沒跑 Step 5，略過知識包對照。")
else:
    om = json.loads((OFFICIAL_PACK / "manifest.json").read_text(encoding="utf-8"))
    pm = json.loads((PACK_OUT / "manifest.json").read_text(encoding="utf-8"))
    same_ids = pm["window_uid_sha256"] == om["window_uid_sha256"]
    print(f"\n③ 知識包：窗口編號{'相同' if same_ids else '不同'}；老師 {pm['fm']} / 定案 {om['fm']}")
    if same_ids:
        for name in ("windows.npz", "labels.npz"):
            with np.load(PACK_OUT / name) as x, np.load(OFFICIAL_PACK / name) as y:
                ok = all(np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f") for k in y.files)
            print(f"   {name:18s} {'逐格相同' if ok else '不同'}")
        f = ("window_uid", "score_top5", "teacher_seen")
        a, b = read_npz(PACK_OUT / "fm_scores.npz", f), read_npz(OFFICIAL_PACK / "fm_scores.npz", f)
        gap = np.abs(a["score_top5"] - b["score_top5"])
        print(f"   老師分數: 最大差 {gap.max():.6f}、平均差 {gap.mean():.6f}")
        x = read_npz(PACK_OUT / "fm_feat_msg32.npz", ("window_uid", "feat"))["feat"].reshape(-1, MSG_DIMS)
        y = read_npz(OFFICIAL_PACK / "fm_feat_msg32.npz", ("window_uid", "feat"))["feat"].reshape(-1, MSG_DIMS)
        x, y = x.astype(np.float32), y.astype(np.float32)
        corr = np.array([np.corrcoef(x[:, d], y[:, d])[0, 1] for d in range(MSG_DIMS)])
        diff = np.abs(x * np.sign(corr) - y)
        print(f"   特徵 32 維: 每維相關係數最低 {np.abs(corr).min():.6f}；平均差 {diff.mean():.6f}")
        ours, theirs = pm["pca_explained_share"]["msg32"], om["pca_explained_share"]["msg32"]
        print(f"   PCA 保留: 這次 {ours:.4%} / 定案 {theirs:.4%}")
""",
    ),
]

# ---------------------------------------------------------------- 03 student

STUDENT_CODE = "\n\n\n".join(
    [
        "WINDOW = 128\nBYTE_PAD = 256\nMAX_DLC = 8\nMASK_RATIO = 0.15\nSCORE_GROUPS = 8\n"
        'WINDOW_FIELDS = ("ts", "can_id", "dlc", "data", "gap_ms")\nBATCH = 32',
        code("student/model", "Windows", "Student", "random_mask"),
        code("student/data", "encode", "read_npz", "write_json", "uid_digest"),
        code("student/prepare", "save_npz"),
    ]
)

FM_TRAIN_CODE = "\n\n\n".join(
    [
        'SIZES = {"S": (64, 2), "M": (128, 4)}\nFEATS = {"msg32": 32, "win64": 64}\n'
        "LOCAL_PASS = 3519  # 112,613 local windows: 3,518 batches of 32 and a final batch of 37\n"
        "LONG = 3 * LOCAL_PASS\nPHASE2 = 2048\nCAL_SEED = 2312",
        code("teacher/screen", "_auc"),
        code(
            "student/fm_train",
            "FMStudent",
            "percentiles",
            "quantile_align",
            "fuse",
            "auc_metrics",
            "score_windows",
            "calibration_halves",
            "load_windows",
            replace=(
                ("road.ATTACKS", "ATTACKS"),
                ("screen._auc", "_auc"),
                ("data.read_npz", "read_npz"),
                ("data.WINDOW_FIELDS", "WINDOW_FIELDS"),
                ("data.encode", "encode"),
            ),
        ),
    ]
)

nb03 = [
    (
        "markdown",
        """
# 03 學生（主方法 main-M）：訓練、開發集驗證、測試

整條流程的**第 3 步**，讀 01 的 `WORK_DIR/data/` 和 02 的知識包 `WORK_DIR/K/all/`：

- 模型：每條報文一個詞元（ID、8 個位元組、DLC、間隔 → 94 個數字 → 128 維），4 層 Transformer、寬 128，602,432 個參數。
- 每一步：本地 32 窗遮 19 條填空＋知識包 32 窗（不遮）抄老師的 32 維特徵；第 10,558 步起再抄老師的分數。
- 排程 T：10,557 步（本地資料 3 遍）＋2,048 步，共 12,605 步；第 10,557 步起每 128 步存一次，共 17 個存檔點，挑開發集合併 macro AUROC 最高的。
- 偵測：填空分數（8 組輪流遮、最高 5 條平均）和分數頭，各換成校準集 A 半的百分位、取大；門檻＝B 半的 q99。

**測試集**：照事前登記只在最後考一次，Step 5 預設不跑（`RUN_TEST_SET = False`）。
"""
        + SETUP_NOTE,
    ),
    (
        "markdown",
        """
## Step 0：開關與路徑

- `SMOKE_TEST = True`：快速跑 40 步（20＋20）；`False`＝正式版 12,605 步（約 4 分鐘）。**要跟 02 一樣**。
- `USE_PIPELINE_OUTPUTS = False`：改接主機二的定案資料和定案知識包（確認能重現定案結果）。
- `RUN_TEST_SET = True`：Step 5 用測試集評估（**只在最後考一次時打開**）。
""",
    ),
    (
        "code",
        r'''
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# ===== 開關 =====
SMOKE_TEST = True  # 正式全量請改成 False（要跟 02 一樣）
USE_PIPELINE_OUTPUTS = True  # True：接 01、02 的輸出；False：接主機二的定案檔
RUN_TEST_SET = False  # True：Step 5 用測試集評估（照事前登記只在最後考一次）

WORK_DIR = Path.home() / "data" / "can-fl" / "demo-runs" / "nb-work"  # 跟 01、02 一樣
DATA_DIR = WORK_DIR / "data"
OFFICIAL_RUNS = Path.home() / "data" / "can-fl" / "student-road" / "runs"
if USE_PIPELINE_OUTPUTS:
    SHARED_DIR, CALIBRATION_NPZ = DATA_DIR, DATA_DIR / "calibration.npz"
    PACK_DIR = WORK_DIR / ("K-smoke" if SMOKE_TEST else "K") / "all"
else:
    SHARED_DIR = OFFICIAL_RUNS / "road-student-followup-20261129" / "exp3" / "shared"
    CALIBRATION_NPZ = OFFICIAL_RUNS / "road-student-d25-20261129" / "shared" / "calibration.npz"
    PACK_DIR = OFFICIAL_RUNS / "student-fm-guided-20261129" / "K" / "all"
OFFICIAL_RUN = OFFICIAL_RUNS / "student-fm-guided-20261129" / "C1b" / "main-M-s0"
name = "student-smoke" if SMOKE_TEST else "student-main-m"
OUT_DIR = WORK_DIR / (name if USE_PIPELINE_OUTPUTS else f"{name}-official-inputs")

CFG = {
    "group": "main",
    "size": "M",
    "feat": "msg32",
    "schedule": "T",
    "seed": 0,
    "batch": 32,
    "lr": 1e-3,
    "weight_decay": 0.01,
    "stage1_steps": 20 if SMOKE_TEST else 3 * 3519,
    "stage2_steps": 20 if SMOKE_TEST else 2048,
    "eval_every": 10 if SMOKE_TEST else 128,
}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fresh_dir(path):
    """快速測試：清掉舊的再寫；正式版：已存在就停下，不覆蓋。"""
    if path.exists():
        if not SMOKE_TEST:
            raise FileExistsError(f"{path} 已存在：正式版不覆蓋，請改名或手動刪掉再跑。")
        shutil.rmtree(path)


print(f"Device: {device}\nShared: {SHARED_DIR}\nPack:   {PACK_DIR}\nOutput: {OUT_DIR}")
''',
    ),
    (
        "markdown",
        """
## 程式①：學生模型（照抄 `canfl.student.model`、`data`）

- `encode`：一條報文 → ID 編號（詞彙表外是 0）、8 個位元組（DLC 以外補 256）、DLC、間隔 [log(1＋毫秒)/8, 有沒有間隔]。
- `Student`：查表 24＋64＋4 維、加間隔 2 維 → 線性轉 128 維、加位置，4 層 Transformer。填空頭猜 ID 和位元組；分數頭（平均後一個數字）。
- `masked_nll`：被遮報文的損失＝(ID 的 NLL＋各位元組 NLL 加總) ÷ (1＋DLC)。`top5_nll`：8 組輪流遮、取最高 5 條平均＝填空分數。
- `random_mask`：每個窗口隨機遮 19 條（128 × 15%）。
""",
    ),
    ("code", STUDENT_CODE),
    (
        "markdown",
        """
## 程式②：抄老師、打分、合併（照抄 `canfl.student.fm_train`、`canfl.teacher.screen`）

- `FMStudent`：多一個特徵頭（每條報文 32 維，對老師的特徵）；`pack_outputs` 回傳分數頭和特徵頭。
- `quantile_align`、`fuse`：預設用不封頂線性分位數對齊 `(x - q50) / (q99 - q50)`（2.3-15），避免超過校準最大值全卡在 1.0，再取大（保留 `scale="percentile"` 供重現舊版）；`auc_metrics`：各類攻擊的 AUROC 和平均。
""",
    ),
    ("code", ATTACK_NAMES + "\n\n\n" + FM_TRAIN_CODE),
    ("markdown", "## Step 1：讀資料和知識包"),
    (
        "code",
        r"""
shared_meta = json.loads((SHARED_DIR / "manifest.json").read_text(encoding="utf-8"))
vocab = np.asarray(shared_meta["id_vocab"])

local_win, local_raw = load_windows(SHARED_DIR / "local.npz", vocab)
if uid_digest(local_raw["window_uid"]) != shared_meta["local_uid_sha256"]:
    raise ValueError("本地窗口的順序跟 manifest 不一樣。")
del local_raw
dev_win, dev_raw = load_windows(SHARED_DIR / "dev.npz", vocab, ("label", "recording_group"))
cal_win, cal_raw = load_windows(CALIBRATION_NPZ, vocab, ("label", "recording_group"))
assert np.all(cal_raw["label"] == 0), "校準集必須全部是正常窗"
half_a, half_b = calibration_halves(len(cal_win.ids))  # 種子 2312 分成兩半
cal_a = Windows(*(t[half_a] for t in cal_win))
cal_b = Windows(*(t[half_b] for t in cal_win))
dev_labels = dev_raw["label"]
dyno = np.asarray(shared_meta["development_dyno"], dtype=bool)

pack_meta = json.loads((PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
pack_win, pack_raw = load_windows(PACK_DIR / "windows.npz", vocab)
pack_uids = pack_raw["window_uid"]
assert uid_digest(pack_uids) == pack_meta["window_uid_sha256"]
sc = read_npz(PACK_DIR / "fm_scores.npz", ("window_uid", "score_top5", "teacher_seen"))
np.testing.assert_array_equal(sc["window_uid"], pack_uids)
raw_scores = sc["score_top5"].astype(np.float32)
score_target = torch.as_tensor((raw_scores - raw_scores.mean()) / raw_scores.std())
ft = read_npz(PACK_DIR / f"fm_feat_{CFG['feat']}.npz", ("window_uid", "feat"))
np.testing.assert_array_equal(ft["window_uid"], pack_uids)
feat_target = torch.as_tensor(ft["feat"].astype(np.float32))

print(f"本地正常池: {len(local_win.ids):,} 窗 | 校準集: A={len(half_a):,} / B={len(half_b):,}")
n_dn, n_da = int((dev_labels == 0).sum()), int((dev_labels > 0).sum())
print(f"開發集:     {len(dev_win.ids):,} 窗（正常 {n_dn:,} + 攻擊 {n_da:,}）")
print(f"知識包:     {len(pack_uids):,} 窗（老師 {pack_meta['fm']}，特徵 {tuple(feat_target.shape)}）")
""",
    ),
    (
        "markdown",
        "## Step 2：排程 T 兩階段訓練\n\n種子：初始化 0、遮法 10、知識包順序 30。每個存檔點存權重和開發集分數。",
    ),
    (
        "code",
        r"""
fresh_dir(OUT_DIR)
OUT_DIR.mkdir(parents=True)
torch.manual_seed(CFG["seed"])
width, layers = SIZES[CFG["size"]]
model = FMStudent(len(vocab), width=width, layers=layers, feat=CFG["feat"]).to(device)
n_params = sum(p.numel() for p in model.parameters())
optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
mask_rng = torch.Generator().manual_seed(CFG["seed"] + 10)
order_rng = torch.Generator().manual_seed(CFG["seed"] + 30)


def pack_batch_iter():
    while True:
        yield from torch.randperm(len(pack_win.ids), generator=order_rng).split(CFG["batch"])


pack_iter = pack_batch_iter()
per_pass = len(local_win.ids) // CFG["batch"]  # 3,519；每一遍的最後一批拿剩下的 37 窗
total_steps = CFG["stage1_steps"] + CFG["stage2_steps"]
score_from = CFG["stage1_steps"] + 1
eval_steps = sorted({
    CFG["stage1_steps"],
    *range(CFG["stage1_steps"] + CFG["eval_every"], total_steps + 1, CFG["eval_every"]),
    total_steps,
})
run_config = {
    **{k: CFG[k] for k in ("group", "size", "feat", "schedule", "seed")},
    "parameters": n_params,
    "pack_uid_sha256": pack_meta["window_uid_sha256"],
    "pack_fm_sha256": pack_meta["fm_sha256"],
    "local_uid_sha256": shared_meta["local_uid_sha256"],
    "steps": total_steps,
    "score_from_step": score_from,
    "checkpoints": eval_steps,
    "seeds": {"init": CFG["seed"], "local_mask": CFG["seed"] + 10, "pack_order": CFG["seed"] + 30},
    "calibration_seed": CAL_SEED,
    "local_windows": len(local_win.ids),
    "local_batches_per_pass": per_pass,
}
write_json(OUT_DIR / "config.json", run_config)
print(f"FMStudent-{CFG['size']}：{layers} 層、寬 {width}，參數 {n_params:,}")

loss_logs, dev_history = [], {}
t0 = time.monotonic()
for step in range(1, total_steps + 1):
    model.train()
    local_step = (step - 1) % per_pass
    begin = local_step * CFG["batch"]
    end = len(local_win.ids) if local_step == per_pass - 1 else begin + CFG["batch"]
    # 路徑 A：本地正常窗填空
    batch_a = local_win.take(slice(begin, end), device)
    mask_a = random_mask(len(batch_a.ids), mask_rng, device)
    terms = {"local_mlm": model.masked_nll(batch_a, mask_a).mean()}
    # 路徑 B：知識包抄老師（不遮）
    idx_b = next(pack_iter)
    pred_score, pred_feat = model.pack_outputs(pack_win.take(idx_b, device))
    terms["fm_feat"] = F.mse_loss(pred_feat, feat_target[idx_b].to(device))
    if step >= score_from:
        terms["fm_score"] = F.mse_loss(pred_score, score_target[idx_b].to(device))
    loss = sum(terms.values())
    if not torch.isfinite(loss):
        raise ValueError(f"第 {step} 步的損失不是有限值。")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if step % (5 if SMOKE_TEST else 100) == 0 or step in eval_steps:
        loss_logs.append({"step": step, **{k: float(v.detach()) for k, v in terms.items()}})
    if step in eval_steps:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, OUT_DIR / f"step-{step}.pt")
        dev_sc = score_windows(model, dev_win, device, head=True)
        ref_a = score_windows(model, cal_a, device, head=True)
        fused = fuse(ref_a, dev_sc)
        row = auc_metrics(fused, dev_labels, dyno)
        row["components"] = {k: auc_metrics(v, dev_labels, dyno) for k, v in dev_sc.items()}
        dev_history[step] = row
        save_npz(OUT_DIR / f"dev-step-{step}.npz", labels=dev_labels, fused=fused, **dev_sc)
        fill, head = (row["components"][k]["macro_auc"] for k in ("fill", "head"))
        print(f"step={step:5d}/{total_steps} | fused={row['macro_auc']:.4f}", end=" ")
        print(f"(fill={fill:.4f}, head={head:.4f})")
train_seconds = time.monotonic() - t0
print(f"\n訓練耗時：{train_seconds:.1f} 秒")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
xs = [r["step"] for r in loss_logs]
ax1.plot(xs, [r["local_mlm"] for r in loss_logs], label="local_mlm")
ax1.plot(xs, [r["fm_feat"] for r in loss_logs], label="fm_feat")
s2 = [r for r in loss_logs if "fm_score" in r]
if s2:
    ax1.plot([r["step"] for r in s2], [r["fm_score"] for r in s2], label="fm_score")
ax1.axvline(CFG["stage1_steps"], color="red", linestyle="--", label="stage 2")
ax1.set_title("Losses")
ax1.legend()
es = sorted(dev_history)
ax2.plot(es, [dev_history[s]["macro_auc"] for s in es], marker="o", label="fused")
ax2.plot(es, [dev_history[s]["components"]["fill"]["macro_auc"] for s in es], marker="s", label="fill")
ax2.plot(es, [dev_history[s]["components"]["head"]["macro_auc"] for s in es], marker="^", label="head")
ax2.set_title("Dev macro AUROC")
ax2.legend()
plt.tight_layout()
plt.show()
""",
    ),
    (
        "markdown",
        "## Step 3：挑存檔點、合併兩個分數、定門檻、量 CPU 速度\n\n挑開發集合併 macro AUROC 最高的（一樣高時挑較早的）；門檻＝校準集 B 半合併分數的 q99。定案版種子 0：第 12,221 步、AUROC 0.99998、門檻 0.99432、誤報 1.2%。",
    ),
    (
        "code",
        r"""
selected = max(dev_history, key=lambda s: (dev_history[s]["macro_auc"], -s))
model.to(device)
model.load_state_dict(torch.load(OUT_DIR / f"step-{selected}.pt", weights_only=True))
dev_sc = score_windows(model, dev_win, device, head=True)
ref_a = score_windows(model, cal_a, device, head=True)
ref_b = score_windows(model, cal_b, device, head=True)
final = {}
for how in ("max", "mean"):
    fused_dev, fused_b = fuse(ref_a, dev_sc, how), fuse(ref_a, ref_b, how)
    row = auc_metrics(fused_dev, dev_labels, dyno)
    row["q99"] = float(np.quantile(fused_b, 0.99))
    alarms = fused_dev > row["q99"]
    row["fpr"] = float(alarms[dev_labels == 0].mean())
    row["tpr_per_class"] = {n: float(alarms[dev_labels == k].mean()) for k, n in ATTACKS.items() if (dev_labels == k).any()}
    final[how] = row
best = final["max"]
fused_dev = fuse(ref_a, dev_sc, "max")
print(f"挑到的存檔點: step-{selected}")
print(f"開發集合併 macro AUROC: {best['macro_auc']:.5f}")
print(f"門檻（B 半 q99）: {best['q99']:.5f} | 誤報率: {best['fpr']:.2%}")
for cls, auc in sorted(best["per_class"].items(), key=lambda kv: kv[1]):
    print(f"  {cls:30s}: AUROC {auc:.4f} / 偵測率 {best['tpr_per_class'][cls]:.2%}")

fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.hist(fused_dev[dev_labels == 0], bins=40, alpha=0.65, label="Normal", density=True)
ax.hist(fused_dev[dev_labels > 0], bins=40, alpha=0.65, label="Attack", density=True)
ax.axvline(best["q99"], color="red", linestyle="--", label=f"q99={best['q99']:.4f}")
ax.set_title("Student fused score (dev set)")
ax.legend()
plt.tight_layout()
plt.show()

torch.set_num_threads(2)
cpu = torch.device("cpu")
model.to(cpu)
sample = dev_win.take(slice(0, 128), cpu)
score_windows(model, sample, cpu, head=True, batch=32)
timer = time.perf_counter()
score_windows(model, sample, cpu, head=True, batch=32)
cpu_ms = 1000.0 * (time.perf_counter() - timer) / len(sample.ids)
print(f"\nCPU（2 執行緒）每窗推論: {cpu_ms:.2f} ms")
summary = {"seconds": train_seconds, "parameters": n_params, "selected_step": selected,
           "development": dev_history, "selected": final, "cpu_ms_per_window": cpu_ms, "loss": loss_logs}
(OUT_DIR / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
""",
    ),
    (
        "markdown",
        "## Step 4：跟定案版對照（只在主機二）\n\n用定案的輸入（`USE_PIPELINE_OUTPUTS = False`）時，前幾百步的損失應該完全一樣；之後 GPU 的非確定性會讓數字慢慢分開（正式程式自己重跑也一樣）。",
    ),
    (
        "code",
        r"""
if not OFFICIAL_RUN.exists():
    print("這台沒有定案版的學生紀錄（在主機二），略過對照。")
elif SMOKE_TEST:
    print("快速測試的步數跟定案版不同，不比。")
else:
    oc = json.loads((OFFICIAL_RUN / "config.json").read_text(encoding="utf-8"))
    om = json.loads((OFFICIAL_RUN / "metrics.json").read_text(encoding="utf-8"))
    print("① 設定和輸入")
    for k in ("parameters", "steps", "score_from_step", "checkpoints", "seeds", "calibration_seed",
              "local_windows", "local_batches_per_pass", "local_uid_sha256", "pack_uid_sha256", "pack_fm_sha256"):
        print(f"   {k:22s} {'相同' if run_config[k] == oc[k] else '不同'}")
    ol = {r["step"]: r["local_mlm"] for r in om["loss"]}
    print("\n② 填空損失（這次 / 定案）")
    for r in loss_logs:
        if r["step"] in (100, 200, 300, 1000, 5000) and r["step"] in ol:
            print(f"   step {r['step']:5d}: {r['local_mlm']:.6f} / {ol[r['step']]:.6f}")
    o = om["selected"]["max"]
    print("\n③ 結果（這次 / 定案）")
    print(f"   存檔點      {selected} / {om['selected_step']}")
    print(f"   合併 AUROC  {best['macro_auc']:.6f} / {o['macro_auc']:.6f}")
    print(f"   門檻 q99    {best['q99']:.6f} / {o['q99']:.6f}")
    print(f"   誤報率      {best['fpr']:.4f} / {o['fpr']:.4f}")
""",
    ),
    (
        "markdown",
        "## Step 5：測試集（**照事前登記只在最後考一次**）\n\n`RUN_TEST_SET = True` 才會跑：用 Step 3 挑到的存檔點、校準集 A 半的百分位和 B 半的門檻，評估測試集 3,090 窗（12 類攻擊，含開發集沒有的冷卻液）。",
    ),
    (
        "code",
        r"""
if not RUN_TEST_SET:
    print("RUN_TEST_SET = False：略過。測試集照事前登記只在最後考一次。")
else:
    test_win, test_raw = load_windows(DATA_DIR / "test.npz", vocab, ("label", "recording_group"))
    test_labels = test_raw["label"]
    model.to(device)
    test_sc = score_windows(model, test_win, device, head=True)
    fused_test = fuse(ref_a, test_sc, "max")
    result = auc_metrics(fused_test, test_labels)
    alarms = fused_test > best["q99"]
    result["q99_from_calibration_b"] = best["q99"]
    result["fpr"] = float(alarms[test_labels == 0].mean())
    result["tpr_per_class"] = {n: float(alarms[test_labels == k].mean()) for k, n in ATTACKS.items() if (test_labels == k).any()}
    print(f"測試集合併 macro AUROC: {result['macro_auc']:.5f} | 誤報率: {result['fpr']:.2%}")
    for cls, auc in sorted(result["per_class"].items(), key=lambda kv: kv[1]):
        print(f"  {cls:30s}: AUROC {auc:.4f} / 偵測率 {result['tpr_per_class'][cls]:.2%}")
    (OUT_DIR / "test-metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
""",
    ),
]

if __name__ == "__main__":
    write("01_data_preprocessing.ipynb", nb01)
    write("02_teacher_training.ipynb", nb02)
    write("03_student_training.ipynb", nb03)
    try:  # CI runs `ruff format --check`, so format the generated code cells
        subprocess.run(["uvx", "ruff@0.14", "format", str(OUT)], check=True)
    except (OSError, subprocess.CalledProcessError):
        print("Run `uvx ruff@0.14 format notebooks` before committing.")
