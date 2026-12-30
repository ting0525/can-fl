"""2.3-22 期末考：哪些模型要考、各是誰，打分前的核對，和打分資料夾的核對。這支不打分、不算成績。

    PYTHONPATH=src:scripts python scripts/student_exam.py models
    PYTHONPATH=src:scripts python scripts/student_exam.py groups
    PYTHONPATH=src:scripts python scripts/student_exam.py verify-weights --out <核對結果.json>
    PYTHONPATH=src:scripts python scripts/student_exam.py lock --weights <核對結果.json> \\
        --out <鎖定檔.json>

``docs/steps/`` 的 ``2.3-22-exam-models.txt``、``2.3-22-groups.json`` 是前兩個指令的輸出。
規則寫在 docs/steps/2.3-22-exam-revision.md。每個模型的組別、種子、藏起來的類別都寫在對照表裡
（``selected_models``、``last_models``），用完整路徑去查，不從名字猜；查不到就停。

- 挑中存檔的 193 個：每條訊息各一個的 7 個（2.3-19）、新練的 65 個、舊的 ``main-dense`` 藏起一類
  18 個，和 2.3-18 名單上的 103 個。
- 最後一步存檔的 20 個：名字後面加 ``@last``，另外打分、另外存。
- 沿用 12/19 分數的 15 個（``reused_models``）：跟 2.3-18 一樣不重新打分，但一樣要核對。

``verify-weights`` 把每個權重檔載進來，只替開發集（模擬考）的窗重新打分，跟訓練時存的
``dev-step-<步數>.npz`` 比：空檔、壞檔、別的模型的權重都會停。不讀考卷。

``lock`` 核對全部模型的設定、輸入、權重，把挑中的步數和 sha256 寫成鎖定檔；正式打分
（``student_retest_eval.py --rules 2.3-22``）會重新核對，跟鎖定檔有任何不同就停。鎖定檔另外記：

- 每個模型跟哪些更早的紀錄比過（12/19 的鎖定檔、模擬考打分時記下的 sha256）；沒有的寫明。
- 沿用的 15 個 12/19 分數檔的 sha256，和鎖定時能做的獨立核對（``reused_scores``）。
- ``verify-weights`` 的結果（要是對同一批檔案、用同一份程式做的）。
- 打分和判定會用到的程式的 sha256。

``student_gates.py`` 和 ``student_teacher_compare.py`` 用 ``read_folders``、``locate`` 確認
每一份分數是誰的：挑中存檔的、最後一步的、12/19 的、兩張表自己的。資料夾、名稱、紀錄有一個
對不上，或打分紀錄跟鎖定檔不一樣，就停。
"""

import argparse
import functools
import json
import math
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import student_final as final
import student_lead as lead
import student_mock_exam as mock
import student_rerun_jobs as rr_jobs
import student_retest_eval as retest
import student_table_teacher as tables_cli

from canfl.student import gates as G
from canfl.student.gates import SEEDS, GateError

RULES = "2.3-22"
LAST = "@last"  # 最後一步的存檔，名字後面都有這個
SELECTED, FINAL_STEP, OLD, TWO_TABLES = "selected", "last", "old", "two-tables"  # 資料夾的種類
ROLES = {"teacher": "S1+dense", "labels": "C", "none": "S1"}  # 寫死，不能換
LAST_GROUPS = ("S1+dense", "main-dense", "C", "S1")
REUSED_GROUPS = ("C", "S1", "main-dense", "S1+score", "main")
TEACHER, TABLES, LABELS = final.TEACHER, final.TABLES, "labels"  # 分數是誰給的
BEFORE_SCORES = lead.SCORE_FROM - 1  # 第 10,557 步：還沒開始教分數
# 訓練的總步數；只練填空的沒有後面那一段
LAST_STEP = dict.fromkeys(("S1+dense", "main-dense", "S1+score", "main", "C"), lead.STEPS)
LAST_STEP["S1"] = BEFORE_SCORES
FIXED = {  # 每條訊息各一個的模型，除了 lead 查的以外，其他設定也要一樣（同 fm_train）
    "local_windows": 112613,
    "local_batches_per_pass": 3519,
    "loss_weights": {"beta": 1.0, "gamma": 1.0},
    "optimizer": {"name": "AdamW", "lr": 1e-3, "weight_decay": 0.01, "clip": 1.0},
}
FINAL_COMMIT = "dd8a2e8043cb77f65909c1293695587a4ed209ce"  # 2.3-22 登記的 65 次訓練用的提交
NO_RECORD = "沒有更早的紀錄可比"
# 12/19 的打分程式沒有記下分數檔的 sha256，所以考卷那一部分只能從現在開始鎖
EXAM_PART = "12/19 的考卷分數沒有更早的雜湊可比，從這次鎖定起才受保護"
# 有分數頭、不教特徵的教法：分數頭是不是每條訊息各一個（同 fm_train 的 dense）
UNTAUGHT_HEAD = {"S1+dense": True, "S1+score": False, "C": False}
SAME_SCORE = 1e-3  # 同一個存檔在同一批窗打兩次分，每一窗最多差這麼多（顯示卡的浮點誤差）
REPO = Path(__file__).resolve().parents[1]
SCORER, EXAM = "scripts/student_retest_eval.py", "scripts/student_exam.py"
PROGRAMS = (  # 打分和判定會用到的程式，鎖定以後都不能換
    *(SCORER, EXAM, "scripts/student_rerun_eval.py", "scripts/student_fm_test.py"),
    *(f"src/canfl/student/{x}.py" for x in ("fm_train", "model", "data")),
    *("scripts/student_gates.py", "src/canfl/student/gates.py"),
    *("scripts/student_teacher_compare.py", "scripts/student_table_teacher.py"),
    "src/canfl/student/tables.py",  # 兩張表自己打分
    # 名單、位置、排程的常數從這幾支來
    *(f"scripts/student_{x}.py" for x in ("final", "lead", "mock_exam", "rerun_jobs")),
)
# 重新打的開發集分數，跟訓練時存的最多差多少（最大的差 ÷ 訓練時分數絕對值的最大值）
# 依據：假資料、CPU、M 大小（12/31 量的）。同一個存檔重新載入再打分，換執行緒數、批次大小、改用
# float64，最多差 1.5e-6；教分數 6 步以後，同種子、分數來源不同的兩個模型至少差 9.5e-3。
WEIGHT_GAP = 1e-4


@dataclass(frozen=True)
class Model:
    """一個應考模型。``group`` 是考試的組，``trained_as`` 是訓練程式的組別。"""

    run: str  # 相對於 student-road/runs 的資料夾
    group: str
    trained_as: str
    seed: int
    family: str | None
    source: str | None  # 分數是誰給的；只練填空的沒有
    check: str  # retest：照 2.3-18；strict：逐項核對；old-dense：12/19 的 main-dense


# ---- 名單 ----


def dense(group, seed, family=None):
    """``S1+dense``、``main-dense``（2.3-17、2.3-19 練的），位置照 ``student_mock_exam.py``。"""
    run = mock.run_path(group, seed, family)
    check = "strict" if run.startswith(f"{mock.NEW_ROOT}/") else "old-dense"
    return Model(run, group, group, seed, family, TEACHER, check)


def old_style(run):
    """2.3-18 認得的模型：每窗一個分數的、真實標籤教的、只練填空的。"""
    group, seed, family, by_tables = tables_cli.model_table()[run.rsplit("/", 1)[1]]
    source = {"C": LABELS, "S1": None}.get(group, TABLES if by_tables else TEACHER)
    label = f"tables-{group}" if by_tables else group
    return Model(run, label, group, seed, family, source, "retest")


def by_run(models):
    out = {m.run: m for m in models}
    if len(out) != len(models):
        raise GateError("對照表裡有重複的模型")
    return out


def selected_models():
    """這次要打分的、挑中的存檔：{資料夾: Model}，照這個順序考。"""
    new = [dense(g, s) for g in ("S1+dense", "main-dense") for s in mock.NEW[g]]
    for name, (source, family, seed) in final.names().items():
        group = f"T-{final.GROUP}" if source == TABLES else final.GROUP
        run = f"{final.ROOT}/runs/{name}"
        new.append(Model(run, group, final.GROUP, seed, family, source, "strict"))
    held = [dense("main-dense", s, f) for s in rr_jobs.SEEDS for f in rr_jobs.FAMILIES]
    return by_run([*new, *held, *(old_style(run) for run in tables_cli.exam_models())])


def reused_models():
    """12/19 已經打過分、有整段錄製的，照 2.3-18 沿用，不重新打分。"""
    runs = [(g, s) for g in REUSED_GROUPS for s in rr_jobs.SEEDS]
    return by_run(
        [dense(g, s) if g == "main-dense" else old_style(mock.run_path(g, s)) for g, s in runs]
    )


def last_models():
    """最後一步的存檔：{資料夾@last: Model}。"""
    known = selected_models() | reused_models()
    return {
        f"{run}{LAST}": known[run]
        for run in (mock.run_path(g, s) for g in LAST_GROUPS for s in SEEDS)
    }


def exam_models():
    return [*selected_models(), *last_models()]


def gate_groups():
    """``student_gates.py judge`` 的分組。三個角色和每一組是哪幾個模型都寫死。"""

    def rows(run_of):
        return {"runs": [{"seed": s, "run": run_of(s)} for s in SEEDS]}

    both = {"scores": ["fill", "head"]}
    groups = {
        g: rows(functools.partial(mock.run_path, g))
        for g in ("S1+dense", "C", "S1", "main-dense", "S1+score", "main")
    }
    for g in LAST_GROUPS:
        groups[f"{g}{LAST}"] = rows(lambda s, g=g: f"{mock.run_path(g, s)}{LAST}")
    root = f"{final.ROOT}/runs/T-{final.GROUP}"
    groups[f"T-{final.GROUP}"] = both | rows(lambda s: f"{root}-M-s{s}")
    root = f"{retest.NEW_RUNS}/tables-S1+score"
    groups["tables-S1+score"] = both | rows(lambda s: f"{root}-M-s{s}")
    groups[TWO_TABLES] = {"scores": ["head"], "no_seed": True, "runs": [{"run": TWO_TABLES}]}
    return {"rules": RULES, "gates": dict(ROLES), "groups": groups}


def check_list(names):
    """名單要跟登記的完全一樣，內容和順序都要。"""
    want = exam_models()
    if names != want:
        missing, extra = [n for n in want if n not in names], [n for n in names if n not in want]
        raise SystemExit(
            f"停止：--expect 的名單跟 2.3-22 登記的 {len(want)} 個不一樣："
            f"少了 {missing or '沒有'}，多了 {extra or '沒有'}，或順序不同"
        )


# ---- 打分前核對一個模型（不印、不回傳成績） ----


def pack_of(model, base):
    if model.run.startswith(f"{final.ROOT}/"):
        return final.pack_path(model.source, model.family, base)
    return base / mock.PACK.relative_to(rr_jobs.RUNS)


def expected(model):
    """訓練紀錄裡應該看到的設定（跟 ``student_lead.expected`` 同樣嚴格）。"""
    return {
        "group": model.trained_as,
        "size": "M",
        "seed": model.seed,
        "feat": "msg32" if model.trained_as == "main-dense" else None,
        "schedule": "T",
        "steps": lead.STEPS,
        "score_from_step": lead.SCORE_FROM,
        "checkpoints": lead.CHECKPOINTS,
        "dense": True,
        "local_fill": True,
        "pack_fill": False,
        "calibration_seed": lead.CALIBRATION_SEED,
        "held_family": model.family,
        "shuffle_targets_seed": None,
        "select_scale": retest.SELECT_SCALE,
        "smoke": False,
        "seeds": {
            "init": model.seed,
            "local_mask": model.seed + 10,
            "pack_order": model.seed + 30,
        },
        **FIXED,
    }


def check_pack(base, model, config, digest):
    """訓練紀錄裡的知識包、本地窗，要是登記的那一份；兩張表的要真的是每條訊息各一個的那一份。"""
    pack = pack_of(model, base)
    made = retest.read_json(pack / "manifest.json")
    shared = retest.read_json(base / rr_jobs.SHARED.relative_to(rr_jobs.RUNS) / "manifest.json")
    want = {
        "pack_uid_sha256": made["window_uid_sha256"],
        "pack_fm_sha256": made["fm_sha256"],
        "local_uid_sha256": shared["local_uid_sha256"],
    }
    bad = [f"{k}：{config.get(k)}，應該是 {v}" for k, v in want.items() if config.get(k) != v]
    if Path(str(config.get("pack"))) != pack:
        bad.append(f"pack：{config.get('pack')}，應該是 {pack}")
    if made["held_family"] != model.family:
        bad.append(f"知識包拿掉的是 {made['held_family']}，應該是 {model.family}")
    if model.source == TABLES:
        # 表的 sha256 分不出每窗一個和每條訊息各一個，所以另外看知識包自己記的做法
        if made.get("formula") != final.FORMULA:
            bad.append("知識包不是兩張表每條訊息各一個的做法（formula 不對）")
        if made["fm_sha256"] != digest(base / tables_cli.TABLE.relative_to(rr_jobs.RUNS)):
            bad.append("知識包用的表不是 2.3-18 數好的那一份")
    elif made["fm_sha256"] == digest(base / tables_cli.TABLE.relative_to(rr_jobs.RUNS)):
        bad.append("應該用老師模型的分數，知識包卻是兩張表的")
    return bad


def check_steps(config, metrics, model):
    """存檔的步數和最後一步的損失項，要跟這種教法的排程一樣。"""
    bad = []
    if set(map(int, metrics["development"])) != set(config.get("checkpoints") or []):
        bad.append("development 的步數跟 checkpoints 不一樣")
    want = {"local_mlm", "fm_score_msg"}
    if model.trained_as == "main-dense":
        want.add("fm_feat")
    terms = set(metrics["loss"][-1]) - {"step"} if metrics.get("loss") else set()
    if terms != want:
        bad.append(f"loss：最後一筆是 {sorted(terms)}，應該是 {sorted(want)}")
    return bad


def check_record(base, model, calibration_sha256, digest):
    """訓練前記下的檔要跟現在的一樣。回傳（紀錄檔的 sha256, 問題）。"""
    owner = final if model.run.startswith(f"{final.ROOT}/") else mock
    root = final.ROOT if owner is final else mock.NEW_ROOT
    name = model.run.rsplit("/", 1)[1]
    path = base / root / "inputs" / f"{name}.json"
    if not path.is_file():
        return None, [f"沒有訓練前記下的 inputs/{name}.json"]
    try:
        now = owner.describe_inputs(name, base, digest)
    except (SystemExit, OSError, KeyError, ValueError) as e:  # 原因要跟其他問題一起列出來
        return digest(path), [f"訓練前記下的檔跟現在的不一樣：{e}"]
    bad = []
    if retest.read_json(path) != now:
        bad.append("訓練前記下的檔跟現在的不一樣")
    if now["files"]["calibration"]["sha256"] != calibration_sha256:
        bad.append("訓練用的校準檔跟 12/19 鎖定檔不一樣")
    return digest(path), bad


def check_strict(base, model, calibration_sha256, digest):
    """每條訊息各一個的新模型 → (是誰, 問題)。"""
    path = base / model.run
    config, metrics = (retest.read_json(path / f"{x}.json") for x in ("config", "metrics"))
    want = expected(model)
    # 沒有記錄也要算錯：「沒有這個欄位」跟「記的是空的」不一樣
    bad = [
        f"{k}：{config.get(k, '沒有記錄')}，應該是 {v}"
        for k, v in want.items()
        if k not in config or config[k] != v
    ]
    bad += [f"{k}：這一組不該有這個欄位" for k in lead.SUBSET_FIELDS if k in config]
    if config.get("exclude_dev_recordings", "沒有記錄") not in (None, []):
        bad.append(f"exclude_dev_recordings：{config.get('exclude_dev_recordings', '沒有記錄')}")
    if not lead.COMMIT.fullmatch(str(config.get("commit"))):
        bad.append(f"提交編號不對：{config.get('commit')}")
    if retest.GPU not in str(config.get("gpu")):
        bad.append(f"顯示卡是 {config.get('gpu')}")
    bad += check_pack(base, model, config, digest)
    bad += check_steps(config, metrics, model)
    inputs_sha256, wrong = check_record(base, model, calibration_sha256, digest)
    bad += wrong
    dev = metrics["development"]
    step = max(map(int, dev), key=lambda k: (dev[str(k)]["macro_auc"], -k)) if dev else None
    if step is None or step != metrics["selected_step"] or not (path / f"step-{step}.pt").is_file():
        return None, [*bad, "選到的存檔不符合登記的規則，或檔案不見了"]
    info = {k: config.get(k) for k in ("group", "size", "seed", "held_family", "gpu", "pack")}
    info |= {"pack_fm_sha256": config.get("pack_fm_sha256"), "step": step}
    info |= {"select_scale": config.get("select_scale"), "train_commit": config.get("commit")}
    info |= {f"{x}_sha256": digest(path / f"{x}.json") for x in ("config", "metrics")}
    info["checkpoint_sha256"] = digest(path / f"step-{step}.pt")
    return info | {"inputs_sha256": inputs_sha256}, bad


def check_old_dense(base, model, locked, digest):
    """12/19 的 ``main-dense``：三個檔都要跟那次的鎖定檔一樣。"""
    step, hashes, bad = mock.check_model(
        *(base, model.run, "main-dense", model.seed, locked, digest), family=model.family
    )
    if model.run not in locked:
        bad = [*bad, "是舊模型，但不在 12/19 的鎖定檔裡"]
    if step is None:
        return None, bad
    config = retest.read_json(base / model.run / "config.json")
    want = {"feat": "msg32", "dense": True, "schedule": "T", "steps": lead.STEPS}
    bad = bad + [f"{k}：{config.get(k)}，應該是 {v}" for k, v in want.items() if config.get(k) != v]
    info = {k: config.get(k) for k in ("group", "size", "seed", "held_family", "gpu", "pack")}
    info |= {"pack_fm_sha256": config.get("pack_fm_sha256"), "step": step}
    info |= {"select_scale": config.get("select_scale", retest.NOT_RECORDED)}
    return info | {"train_commit": config["commit"], **hashes, "inputs_sha256": None}, bad


def check_history(config, metrics, model):
    """每個存檔在模擬考上的紀錄：類別、數值、最後一筆損失（同 ``fm_train.train`` 寫的）。

    藏起一類的模型，那一類和它的偽裝版不能出現在挑存檔的成績裡；其他類別一個都不能少。
    """
    want = {n for n in G.CLASSES10.values() if n.removeprefix("masq_") != model.family}
    bad = []
    for step, row in metrics["development"].items():
        for name, x in (("合起來", row), *row.get("components", {}).items()):
            where, per = f"第 {step} 步的成績（{name}）", x["per_class"]
            if set(per) != want:
                extra, less = sorted(set(per) - want), sorted(want - set(per))
                bad.append(f"{where}：類別多了 {extra}、少了 {less}（藏起 {model.family}）")
                continue
            values = [x["macro_auc"], *per.values()]
            if not all(type(v) in (int, float) and 0 <= v <= 1 for v in values):  # NaN 也不算
                bad.append(f"{where}：AUROC 不在 0～1，或不是數字")
            elif not math.isclose(np.mean(values[1:]), values[0], abs_tol=1e-9):
                bad.append(f"{where}：平均不是這幾類的平均")
    final_loss = (metrics.get("loss") or [{}])[-1]
    if final_loss.get("step") != config["steps"]:
        bad.append(f"loss：最後一筆是第 {final_loss.get('step')} 步，應該是第 {config['steps']} 步")
    if not all(math.isfinite(v) for v in final_loss.values()):
        bad.append("loss：最後一筆有 NaN 或無限大")
    return bad


def check_commit(model, commit, locked):
    """訓練程式的提交編號 → (怎麼核對的, 問題)。"""
    if not lead.COMMIT.fullmatch(str(commit)) or set(commit) == {"0"}:
        return None, [f"提交編號不對：{commit}"]
    if model.run.startswith(f"{final.ROOT}/"):
        how, want = "2.3-22 登記的提交", FINAL_COMMIT
    elif model.run in locked:
        how, want = "12/19 鎖定檔", locked[model.run].get("train_commit")
    else:
        return f"只檢查格式：提交編號{NO_RECORD}", []
    if commit != want:
        return None, [f"提交編號是 {commit}，{how}是 {want}"]
    return f"等於{how}", []


def check_stored_step(path, step):
    """存檔裡面寫的步數 → (寫的是什麼, 問題)。

    ``torch.save`` 存到檔案時，壓縮檔裡每個檔的路徑開頭就是當時的檔名（``step-11709/…``），
    改檔名、兩個檔的內容對調都不會改到它。
    """
    try:
        with zipfile.ZipFile(path) as z:
            tops = {n.split("/", 1)[0] for n in z.namelist()}
    except zipfile.BadZipFile:
        tops = set()
    found = re.fullmatch(r"step-(\d+)", tops.pop()) if len(tops) == 1 else None
    if found is None:
        return "存檔裡沒有寫步數，沒辦法核對", []
    if int(found[1]) != step:
        return None, [f"{path.name} 裡面寫的是第 {found[1]} 步，檔案可能被換過"]
    return int(found[1]), []


def describe(base, model, locked, calibration_sha256, digest=retest.sha, last=False):
    """一個模型 → (是誰, 有什麼問題)。``last``：改用最後一步的存檔，核對照樣全部做。"""
    path = base / model.run
    absent = [f for f in ("config.json", "metrics.json") if not (path / f).is_file()]
    if absent:
        return None, [f"沒有 {'、'.join(absent)}（可能還沒練完）"]
    try:
        if model.check == "strict":
            info, bad = check_strict(base, model, calibration_sha256, digest)
        elif model.check == "old-dense":
            info, bad = check_old_dense(base, model, locked, digest)
        else:
            info, bad = retest.describe(base, model.run, locked, calibration_sha256, digest)
        if bad or not info:
            return None, bad or ["核對不出這個模型"]
        config = retest.read_json(path / "config.json")
        steps = config["steps"]
        want = {"group": model.trained_as, "size": "M", "seed": model.seed}
        want["held_family"] = model.family
        bad = [f"{k}：{info[k]}，應該是 {v}" for k, v in want.items() if info[k] != v]
        if steps != LAST_STEP[model.trained_as]:
            bad.append(f"steps：{steps}，應該是 {LAST_STEP[model.trained_as]}")
        bad += check_history(config, retest.read_json(path / "metrics.json"), model)
        commit_check, wrong = check_commit(model, config.get("commit"), locked)
        bad += wrong
        info |= {"run": model.run, "exam_group": model.group, "score_source": model.source}
        info |= {"checkpoint": FINAL_STEP if last else SELECTED, "selected_step": info["step"]}
        info["commit_check"] = commit_check
        if last and not bad:
            file = path / f"step-{steps}.pt"
            if not file.is_file():
                return None, ["最後一步的存檔不見了"]
            info |= {"step": steps, "checkpoint_sha256": digest(file)}
        stored, wrong = check_stored_step(path / f"step-{info['step']}.pt", info["step"])
        info["step_in_file"] = stored
        bad += wrong
    except (SystemExit, OSError, KeyError, ValueError, TypeError, AttributeError) as e:
        return None, [f"核對的時候出錯：{e!r}"]
    return info, bad


def strangers(base):
    """新模型的資料夾裡，不是應考模型、也不是已知對照的。"""
    known = {m.run for m in selected_models().values()}
    known |= {f"{mock.NEW_ROOT}/runs/{n}" for n in mock.new_names()}  # 含 3 個分數打亂的對照
    out = []
    for root in (f"{final.ROOT}/runs", f"{mock.NEW_ROOT}/runs", retest.NEW_RUNS):
        if (base / root).is_dir():
            found = sorted(f"{root}/{p.name}" for p in (base / root).iterdir() if p.is_dir())
            out += [n for n in found if n not in known]
    return out


def mock_exams(base):
    """模擬考（2.3-19）正式打分的資料夾：[(種類, 資料夾, 打分紀錄)]。紀錄裡沒有成績。

    資料夾名稱沒有寫在程式裡，所以看 ``student-dense-20261229`` 底下每個 ``result.json`` 的內容：
    要考的模型跟 ``student_mock_exam.all_runs`` 完全一樣才算。有好幾份就每一份都比。
    """
    lists = {unseen: set(mock.all_runs(unseen).values()) for unseen in (False, True)}
    out = []
    for path in sorted((base / mock.NEW_ROOT).glob("*/result.json")):
        doc = retest.read_json(path)
        if doc.get("smoke") is not False or not isinstance(doc.get("runs"), dict):
            continue  # 試跑，或是 ``judge`` 寫的報告
        unseen = next((k for k, v in lists.items() if set(doc["runs"]) == v), None)
        if unseen is None or doc.get("unseen", False) != unseen:
            print(f"  {path.parent}：不是登記的模擬考名單，沒有拿來比")
            continue
        if retest.read_json(path.with_name("plan.json")) != doc:
            raise SystemExit(f"停止：{path.parent} 的 plan.json 和 result.json 不一樣")
        out.append((FINAL_STEP if doc.get("last", False) else SELECTED, path.parent, doc))
    for kind in (SELECTED, FINAL_STEP):
        if not any(k == kind and set(d["runs"]) == lists[False] for k, _, d in out):
            raise SystemExit(
                f"停止：{base / mock.NEW_ROOT} 底下找不到模擬考的打分紀錄（{kind}），"
                "沒辦法核對權重有沒有被換過"
            )
    return out


def check_earlier(name, info, locked, exams):
    """跟更早的紀錄比權重、設定、步數 → (比過哪些, 問題)。"""
    done, bad = [], []
    row = locked.get(info["run"])
    if row:  # 挑中的存檔在 ``describe`` 比過三個檔；最後一步的只比得到設定和訓練紀錄
        keys = ["config_sha256", "metrics_sha256"]
        keys += ["checkpoint_sha256"] if info["checkpoint"] == SELECTED else []
        bad += [f"{k} 跟 12/19 鎖定檔不一樣" for k in keys if info[k] != row[k]]
        if row["step"] != info["selected_step"]:
            bad.append(f"12/19 鎖定檔挑中的是第 {row['step']} 步")
        done.append("12/19 鎖定檔" + ("" if len(keys) == 3 else "（不含最後一步的權重）"))
    for kind, folder, doc in exams:
        row = doc["runs"].get(info["run"])
        if row is None or kind != info["checkpoint"]:
            continue
        keys = ("step", "seed", "held_family")
        keys += ("config_sha256", "metrics_sha256", "checkpoint_sha256")
        bad += [f"{k} 跟模擬考（{folder.name}）記的不一樣" for k in keys if info[k] != row[k]]
        done.append(f"模擬考的打分紀錄（{folder.name}）")
    return done or [NO_RECORD], bad


def check_models(base, models, locked, calibration_sha256, digest, smoke=False, exams=()):
    """核對 ``models``，印出每一個是誰、第幾步；有任何不對就停。"""
    missing = [n for n, m in models.items() if not (base / m.run).is_dir()]
    chosen = [n for n in models if n not in missing][: 1 if smoke else None]
    runs, bad = {}, []
    for name in chosen:
        last = name.endswith(LAST)
        info, problems = describe(base, models[name], locked, calibration_sha256, digest, last)
        if not problems:
            info["earlier_records"], problems = check_earlier(name, info, locked, exams)
        if problems:
            bad.append(name)
            print(f"  {name}：**不能考**：{'；'.join(problems)}")
            continue
        runs[name] = info
        note = "（那時還沒開始教分數）" if before_scores(info) else ""
        print(
            f"  {name}：{info['exam_group']}、種子 {info['seed']}、藏起 {info['held_family']}、"
            f"第 {info['step']} 步{note}；權重比過：{'、'.join(info['earlier_records'])}"
        )
    print(f"核對了 {len(chosen)} 個；少了 {len(missing)} 個：{'、'.join(missing) or '沒有'}")
    if bad:
        raise SystemExit(f"停止：這些模型不能考 {bad}")
    if not runs or (missing and not smoke):
        raise SystemExit("停止：模型要跟名單完全一樣，全部練完才一起考")
    return runs


def before_scores(info):
    """挑到第 10,557 步，而且這種教法後面還要教分數（或標籤）。"""
    return info["step"] == BEFORE_SCORES and info["group"] != "S1"


def load_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def check_reused_scores(old_result, runs, old_lock_sha256, exams):
    """沿用的 12/19 分數檔：{模型: sha256 和鎖定時核對了什麼}。有任何不對就停。

    只碰校準窗和模擬考的窗，不算考卷的成績：

    - 打分紀錄的模型、步數，跟現在核對過權重的那一個一樣。
    - 用校準窗的分數重算原本門檻，跟 12/19 記下的一樣。
    - 校準窗、模擬考的窗、模擬考組偽裝檔的分數，跟模擬考那時候替同一個存檔打的一樣。
    """
    doc = retest.read_json(old_result / "result.json")
    if doc.get("smoke") is not False or doc.get("lock_sha256") != old_lock_sha256:
        raise SystemExit(f"停止：{old_result} 不是照 12/19 那個鎖定檔的正式打分")
    out, bad = {}, []
    for name, info in runs.items():
        path = old_result / retest.score_file(name)
        row = doc["runs"].get(name)
        if row is None or not path.is_file():
            bad.append(f"{name}：沒有 12/19 的打分紀錄或分數檔")
            continue
        keys = ("group", "size", "seed", "held_family", "step")
        bad += [f"{name}：12/19 紀錄的 {k} 不一樣" for k in keys if row.get(k) != info[k]]
        scores = load_arrays(path)
        checks = {"checkpoint": "模型、步數、權重跟 12/19 的鎖定檔一樣"}
        for scale in G.SCALES:
            now = G.q99(G.fuse(part(scores, "cal_a"), part(scores, "cal_b"), scale))
            if not math.isclose(now, row[scale]["q99"], rel_tol=1e-9):
                bad.append(f"{name}：校準窗算出來的門檻跟 12/19 記的不一樣（{scale}）")
        checks["threshold"] = "用校準窗重算的門檻跟 12/19 記的一樣"
        checks["mock_exam"], wrong = compare_mock_scores(name, scores, exams)
        bad += wrong
        checks["exam"] = EXAM_PART
        out[name] = {"sha256": retest.sha(path), "checks": checks}
        print(f"  {name}：12/19 的分數檔 {out[name]['sha256'][:12]}；模擬考：{checks['mock_exam']}")
    if bad:
        raise SystemExit(f"停止：12/19 的分數檔對不上：{'；'.join(bad)}")
    print(f"沿用 {len(out)} 個分數檔。{EXAM_PART}")
    return out


def part(scores, name):
    """分數檔裡一個部分的 {fill／head: 分數}。"""
    return {k.rsplit("|", 1)[1]: v for k, v in scores.items() if k.rsplit("|", 1)[0] == name}


def compare_mock_scores(name, scores, exams):
    """同一個存檔、同一批窗，模擬考和 12/19 各打過一次分：每一窗都要一樣（浮點誤差以內）。

    只有本來就沒在模擬考打過分的模型，才寫「沒有更早的紀錄可比」；打過分但檔案不見了是問題。
    """
    done, bad = [], []
    for kind, folder, doc in exams:
        if kind != SELECTED or name not in doc["runs"]:
            continue
        path = folder / retest.score_file(name)
        if not path.is_file() or not (folder / "scores.json").is_file():
            bad.append(f"{name}：{folder.name} 打過分，但找不到分數檔或 scores.json")
            continue
        if retest.read_json(folder / "scores.json").get(name) != retest.sha(path):
            bad.append(f"{name}：{folder.name} 的分數檔跟它自己記的 sha256 不一樣")
            continue
        theirs, worst = load_arrays(path), 0.0
        for where in ("cal_a", "cal_b", "dev", *(f"rec|{n}" for n in mock.CLEAN)):
            a, b = part(scores, where), part(theirs, where)
            if not a or {k: v.shape for k, v in a.items()} != {k: v.shape for k, v in b.items()}:
                bad.append(f"{name}：{where} 的欄位或窗數跟模擬考（{folder.name}）不一樣")
                continue
            gap = max(float(np.abs(a[c].astype(float) - b[c].astype(float)).max()) for c in a)
            if not gap <= SAME_SCORE:
                bad.append(f"{name}：{where} 的分數跟模擬考（{folder.name}）差到 {gap:.3g}")
            worst = max(worst, gap)
        done.append(f"跟 {folder.name} 的分數一樣，最多差 {worst:.2g}")
    return "；".join(done) or NO_RECORD, bad


def programs():
    return {name: retest.sha(REPO / name) for name in PROGRAMS}


def changed_programs(lock):
    """鎖定以後換過的程式。"""
    now = programs()
    return [k for k in {**lock["programs"], **now} if lock["programs"].get(k) != now.get(k)]


# ---- 鎖定前：每個權重檔真的是那個模型的，而且載得起來 ----


def weight_targets():
    """要核對的存檔：挑中的 193 個、最後一步的 20 個，和沿用分數的 15 個。"""
    return {**selected_models(), **last_models(), **reused_models()}


def shared_file(base, name):
    return base / rr_jobs.SHARED.relative_to(rr_jobs.RUNS) / name


def check_dev_scores(stored, mine, labels, model):
    """重新打的開發集分數跟訓練時存的比 → (每一種分數的最大差, 問題)。"""
    comps = ("fill",) if model.trained_as == "S1" else ("fill", "head")
    if set(stored) != {"labels", "fused", *comps} or set(mine) != set(comps):
        return {}, [f"分數的種類不對：訓練時有 {sorted(stored)}，現在有 {sorted(mine)}"]
    if not np.array_equal(stored["labels"], labels):
        return {}, ["訓練時存的不是這一批開發集的窗（labels 不一樣）"]
    gaps, bad = {}, []
    for c in comps:
        a, b = stored[c].astype(float), mine[c].astype(float)
        if a.shape != b.shape or a.shape != labels.shape:
            bad.append(f"{c} 的形狀不對：訓練時 {a.shape}，現在 {b.shape}")
            continue
        gaps[c] = float(np.abs(a - b).max() / np.abs(a).max())
        if not gaps[c] <= WEIGHT_GAP:  # NaN 也算
            bad.append(f"{c} 跟訓練時存的差 {gaps[c]:.3g}，最多只能差 {WEIGHT_GAP:g}")
    return gaps, bad


def check_dev_record(stored, metrics, step, model, fm_train):
    """訓練時存的開發集分數，要算得出訓練紀錄寫的 AUROC：兩個檔一起被換也看得出來。"""
    row, bad = metrics["development"][str(step)], []
    ignore = fm_train.held_labels(model.family)
    for c, said in row.get("components", {}).items():
        now = fm_train.auc_metrics(stored[c], stored["labels"], None, ignore)["per_class"]
        same = set(now) == set(said["per_class"])
        if not same or any(abs(now[k] - v) > 1e-9 for k, v in said["per_class"].items()):
            bad.append(f"dev-step-{step}.npz 的 {c} 算不出訓練紀錄寫的 AUROC，不是同一個模型的")
    return bad


def verify_one(base, name, model, score_one, labels, fm_train):
    """一個存檔 → (紀錄, 問題)。"""
    folder = base / model.run
    metrics = retest.read_json(folder / "metrics.json")
    step = LAST_STEP[model.trained_as] if name.endswith(LAST) else metrics["selected_step"]
    row = {"run": model.run, "step": step}
    weights, dev = folder / f"step-{step}.pt", folder / f"dev-step-{step}.npz"
    absent = [p.name for p in (weights, dev) if not p.is_file()]
    if absent and name in reused_models():  # 只沿用分數，不重新打分
        return row | {"note": f"沒有 {'、'.join(absent)}，沒辦法核對權重"}, []
    if absent:
        return row, [f"沒有 {'、'.join(absent)}"]
    row |= {"checkpoint_sha256": retest.sha(weights), "dev_step_sha256": retest.sha(dev)}
    stored = load_arrays(dev)
    mine = score_one(name, {"run": model.run, "step": step})
    mine = {k.removeprefix("dev|"): v for k, v in mine.items()}
    row["largest_gap"], bad = check_dev_scores(stored, mine, labels, model)
    return row, bad or check_dev_record(stored, metrics, step, model, fm_train)


def verify_weights(base, dev_uid_sha256, device):
    """載入每個權重檔，只替開發集的窗重新打分。印出每一個的最大差；有任何問題就停。"""
    import student_rerun_eval as rr  # 會匯入 torch

    path = shared_file(base, "dev.npz")
    vocab = np.asarray(retest.read_json(shared_file(base, "manifest.json"))["id_vocab"])
    dev, raw = rr.fm_train.load_windows(path, vocab, ("label", "recording_group"))
    if rr.data.uid_digest(raw["window_uid"]) != dev_uid_sha256:
        raise SystemExit(f"停止：{path} 的窗不是 12/19 鎖定檔記的開發集")
    score_one = retest.scorer(rr, base, {"dev": dev}, vocab, rr.torch.device(device))
    rows, bad = {}, []
    for name, model in weight_targets().items():
        try:
            rows[name], wrong = verify_one(base, name, model, score_one, raw["label"], rr.fm_train)
        except Exception as e:  # torch.load 對壞檔會丟很多種例外；全部看完再一起停
            said = " ".join(str(e).split())[:300] or repr(e)
            rows[name], wrong = {}, [f"載不起來或打不出分數：{said}"]
        gaps = "、".join(f"{c} {g:.2g}" for c, g in rows[name].get("largest_gap", {}).items())
        said = f"**不能用**：{'；'.join(wrong)}" if wrong else rows[name].get("note", "一樣")
        print(f"  {name}：最大差 {gaps or '沒有算'}；{said}", flush=True)
        bad += [name] if wrong else []
    if bad:
        raise SystemExit(f"停止：{len(bad)} 個權重檔有問題：{'、'.join(bad)}")
    out = {"rules": RULES, "tolerance": WEIGHT_GAP, "device": device}
    out |= {"dev_sha256": retest.sha(path), "programs": programs()}
    return out | {"vocab_sha256": retest.sha(shared_file(base, "manifest.json")), "models": rows}


def check_weight_record(base, doc, infos):
    """``verify-weights`` 的結果，要是對現在這一批檔案、用現在這一份程式做的。"""
    want = {"rules": RULES, "tolerance": WEIGHT_GAP, "programs": programs()}
    want["dev_sha256"] = retest.sha(shared_file(base, "dev.npz"))
    want["vocab_sha256"] = retest.sha(shared_file(base, "manifest.json"))
    bad = [k for k, v in want.items() if doc.get(k) != v]
    if list(doc.get("models", ())) != list(weight_targets()):
        raise SystemExit("停止：權重核對結果的模型跟名單不一樣，要重跑 verify-weights")
    for name, info in infos.items():
        row, dev = doc["models"][name], base / info["run"] / f"dev-step-{info['step']}.npz"
        if "note" in row and name in reused_models() and not dev.is_file():
            continue
        now = {k: info[k] for k in ("run", "step", "checkpoint_sha256")}
        now["dev_step_sha256"] = retest.sha(dev) if dev.is_file() else None
        gaps = row.get("largest_gap") or {"沒有": math.inf}
        if any(row.get(k) != v for k, v in now.items()) or not max(gaps.values()) <= WEIGHT_GAP:
            bad.append(name)
    if bad:
        raise SystemExit(
            f"停止：權重核對的結果不是對現在這一批檔案做的，要重跑 verify-weights：{bad}"
        )


def make_lock(base, locked, calibration_sha256, old_lock_sha256, old_result, weights):
    digest = functools.cache(retest.sha)  # 很多模型共用的檔只讀一次
    exams = mock_exams(base)
    extra = strangers(base)
    if extra:
        raise SystemExit(f"停止：有不在名單上的模型 {extra}")
    out = {"rules": RULES, "calibration_sha256": calibration_sha256}
    out |= {"old_lock_sha256": old_lock_sha256, "programs": programs()}
    out["mock_exams"] = {
        folder.name: {"checkpoint": kind, "result_sha256": retest.sha(folder / "result.json")}
        for kind, folder, _ in exams
    }
    for key, models in (
        (SELECTED, selected_models()),
        ("reused", reused_models()),
        (FINAL_STEP, last_models()),
    ):
        out[key] = check_models(base, models, locked, calibration_sha256, digest, exams=exams)
    out["reused_scores"] = check_reused_scores(old_result, out["reused"], old_lock_sha256, exams)
    check_weight_record(base, weights, {**out[SELECTED], **out[FINAL_STEP], **out["reused"]})
    out["weights"] = weights
    scores = out["reused_scores"].items()
    alone = {
        "weights": [
            n for k in (SELECTED, FINAL_STEP) for n, x in out[k].items() if not has_record(x)
        ],
        "mock_exam_scores": [n for n, x in scores if x["checks"]["mock_exam"] == NO_RECORD],
    }
    out["no_earlier_record"] = alone
    for what, key in (("權重", "weights"), ("模擬考的分數", "mock_exam_scores")):
        names = "、".join(alone[key]) or "沒有"
        print(f"{what}{NO_RECORD}的有 {len(alone[key])} 個：{names}")
    rows = {**out[SELECTED], **out["reused"]}.values()
    loose = sum(NO_RECORD in x["commit_check"] for x in rows)
    print(f"提交編號{NO_RECORD}、只檢查格式的有 {loose} 個")
    return out


def has_record(info):
    return info["earlier_records"] != [NO_RECORD]


def plan(
    base,
    locked,
    calibration_sha256,
    old_lock_sha256,
    old_result,
    model_lock,
    last=False,
    smoke=False,
):
    """正式打分前再核對一次。回傳（這一次要考的模型, 要多寫進 plan.json 的欄位）。"""
    kind = FINAL_STEP if last else SELECTED
    extra = {"rules": RULES, "checkpoint": kind, "exam_script_sha256": retest.sha(__file__)}
    if smoke:
        models = last_models() if last else selected_models()
        digest = functools.cache(retest.sha)
        return check_models(base, models, locked, calibration_sha256, digest, smoke=True), extra
    if model_lock is None:
        raise SystemExit("停止：正式考試要給 --model-lock（student_exam.py lock 寫的鎖定檔）")
    lock = retest.read_json(model_lock)
    if not {"programs", "weights"} <= set(lock):
        raise SystemExit(f"停止：{model_lock} 不是這一版 lock 寫的鎖定檔")
    if changed_programs(lock):
        raise SystemExit(f"停止：鎖定以後程式換過：{changed_programs(lock)}")
    now = make_lock(base, locked, calibration_sha256, old_lock_sha256, old_result, lock["weights"])
    if lock != now:
        wrong = [k for k in {**lock, **now} if lock.get(k) != now.get(k)]
        raise SystemExit(f"停止：現在的模型、程式或 12/19 的分數跟鎖定檔不一樣：{wrong}")
    extra |= {"model_lock_sha256": retest.sha(model_lock), "programs": lock["programs"]}
    extra["reused"] = lock["reused"]
    return lock[kind], extra


# ---- 判定前核對打分資料夾 ----


def read_model_lock(path):
    """``lock`` 寫的鎖定檔；名單要跟登記的一樣，每個模型是誰也要對。"""
    if path is None:
        raise GateError("照 2.3-22 判定要給 --model-lock（student_exam.py lock 寫的鎖定檔）")
    if not path.is_file():
        raise GateError(f"找不到 {path}")
    doc = retest.read_json(path)
    if doc.get("rules") != RULES or not {"reused_scores", "programs", "weights"} <= set(doc):
        raise GateError(f"{path}：不是 {RULES} 的模型鎖定檔")
    if changed_programs(doc):
        raise GateError(f"鎖定以後程式換過：{changed_programs(doc)}")
    lists = {SELECTED: selected_models(), "reused": reused_models(), FINAL_STEP: last_models()}
    for key, models in lists.items():
        if list(doc.get(key, ())) != list(models):
            raise GateError(f"{path}：{key} 的名單跟登記的不一樣")
        for name, model in models.items():
            check_info(name, model, doc[key][name], FINAL_STEP if key == FINAL_STEP else SELECTED)
    if set(doc["reused_scores"]) != set(lists["reused"]):
        raise GateError(f"{path}：沿用的 12/19 分數檔跟登記的不一樣")
    return doc


def check_against_lock(folder, doc, kind, lock, lock_sha256):
    """打分紀錄的每一欄都要等於鎖定檔：哪一份鎖定檔、程式、每個模型的步數和三個 sha256。"""
    want = {k: lock[k] for k in ("calibration_sha256", "old_lock_sha256", "programs", "reused")}
    want |= {"model_lock_sha256": lock_sha256, "script_sha256": lock["programs"][SCORER]}
    want["exam_script_sha256"] = lock["programs"][EXAM]
    wrong = [k for k, v in want.items() if doc.get(k) != v]
    for name, row in lock[kind].items():
        found = doc["runs"][name]
        wrong += [f"{name} 的 {k}" for k in {**row, **found} if row.get(k) != found.get(k)]
    if wrong:
        raise GateError(f"{folder} 的打分紀錄跟模型鎖定檔不一樣：{'、'.join(wrong[:5])}")


def saved_hashes(found, lock):
    """{資料夾: {模型: 應該是哪個 sha256}}：12/19 的照鎖定檔，其他照打分時的 ``scores.json``。"""
    out = {}
    for kind, (folder, _) in found.items():
        if kind == OLD:
            rows = {n: x["sha256"] for n, x in lock["reused_scores"].items()}
        elif (folder / "scores.json").is_file():
            rows = retest.read_json(folder / "scores.json")
        else:
            raise GateError(f"{folder}：沒有 scores.json，沒辦法核對分數檔")
        out[folder] = {n.replace("/", "__"): v for n, v in rows.items()}
    return out


def all_scores():
    """這次考試全部的分數檔：[(模型, 有哪些分數)]。挑中的、最後一步的、沿用的、兩張表自己的。"""
    rows = {**selected_models(), **last_models(), **reused_models()}
    out = [(n, ("fill",) if m.trained_as == "S1" else ("fill", "head")) for n, m in rows.items()]
    return [*out, (TWO_TABLES, ("head",))]


def who_is_who(lock):
    """{分數檔的名字: 鎖定檔裡的紀錄}。"""
    rows = {**lock[SELECTED], **lock["reused"], **lock[FINAL_STEP]}
    return {n.replace("/", "__"): x for n, x in rows.items()}


def may_match(a, b):
    """兩個不同的模型，分數可不可以完全相同。三個條件都要成立：

    - 種子相同。
    - 挑中的都是第 10,557 步，還沒開始教分數（或標籤）。
    - 都不教特徵，而且分數頭的形式相同。教特徵的從第 1 步就在教，不算；``S1`` 沒有分數頭，也不算。
    """
    if any((x["checkpoint"], x["step"]) != (SELECTED, BEFORE_SCORES) for x in (a, b)):
        return False
    heads = [UNTAUGHT_HEAD.get(x["group"]) for x in (a, b)]
    return a["seed"] == b["seed"] and heads[0] is not None and heads[0] == heads[1]


def read_folders(folders, need, model_lock):
    """（{種類: (資料夾, 打分紀錄)}, 模型鎖定檔）。

    種類從紀錄自己寫的內容判斷，``need`` 要剛好各一個；打分紀錄要跟鎖定檔完全一樣。
    """
    lock = read_model_lock(model_lock)
    out = {}
    for d in folders:
        doc = retest.read_json(d / "result.json")
        if doc.get("smoke") is not False:
            raise GateError(f"{d}：不是正式打分（smoke 不是 false）")
        if "rules" in doc:
            kind = doc.get("checkpoint")
            if doc["rules"] != RULES or kind not in (SELECTED, FINAL_STEP):
                raise GateError(f"{d}：打分紀錄寫的規則或存檔種類不認得")
            want = last_models() if kind == FINAL_STEP else selected_models()
            if list(doc["runs"]) != list(want):
                raise GateError(f"{d}：打分紀錄的模型跟登記的名單不一樣")
            if retest.read_json(d / "plan.json") != doc:
                raise GateError(f"{d}：plan.json 和 result.json 不一樣")
            for name, model in want.items():
                check_info(name, model, doc["runs"][name], kind)
        elif list(doc["runs"]) == [TWO_TABLES]:
            kind = TWO_TABLES
        elif "lock_sha256" in doc:
            kind = OLD
        else:
            raise GateError(f"{d}：認不出是哪一種打分資料夾")
        if kind in out:
            raise GateError(f"{d} 和 {out[kind][0]} 是同一種打分資料夾（{kind}）")
        out[kind] = (d, doc)
    if set(out) != set(need):
        raise GateError(f"打分資料夾要剛好是 {sorted(need)}，收到 {sorted(out)}")
    main = out[SELECTED][1]
    if out[OLD][1]["lock_sha256"] != main["old_lock_sha256"]:
        raise GateError("12/19 的打分資料夾，跟這次考試核對用的鎖定檔不是同一次")
    if set(main["reused"]) != set(reused_models()):
        raise GateError("打分紀錄裡沿用的模型跟登記的不一樣")
    for name, model in reused_models().items():
        check_info(name, model, main["reused"][name], SELECTED)
    for kind, keys in (
        (FINAL_STEP, ("model_lock_sha256", "old_lock_sha256", "calibration_sha256")),
        (TWO_TABLES, ("calibration_sha256",)),
    ):
        if kind in out:
            wrong = [k for k in keys if out[kind][1].get(k) != main[k]]
            if wrong:
                raise GateError(f"{out[kind][0]} 跟挑中存檔的不是同一次考試：{wrong}")
    for kind in (SELECTED, FINAL_STEP):
        if kind in out:
            check_against_lock(*out[kind], kind, lock, retest.sha(model_lock))
    return out, lock


def check_info(name, model, info, kind):
    """打分紀錄要跟對照表一樣。"""
    want = {
        "run": model.run,
        "exam_group": model.group,
        "group": model.trained_as,
        "seed": model.seed,
        "held_family": model.family,
        "score_source": model.source,
        "size": "M",
        "checkpoint": kind,
    }
    if kind == FINAL_STEP:
        want["step"] = LAST_STEP[model.trained_as]
    else:
        want["step"] = info.get("selected_step")
    for key, value in want.items():
        if key not in info or info[key] != value:
            raise GateError(f"{name}：打分紀錄的 {key} 是 {info.get(key)}，應該是 {value}")
    if type(info["step"]) is not int:
        raise GateError(f"{name}：打分紀錄沒有步數")


def kinds():
    """{模型: 分數該在哪一種打分資料夾}。"""
    out = dict.fromkeys(selected_models(), SELECTED) | dict.fromkeys(last_models(), FINAL_STEP)
    return out | dict.fromkeys(reused_models(), OLD) | {TWO_TABLES: TWO_TABLES}


def locate(run, found, where=None):
    """一個模型的分數在哪個資料夾。只會去登記的那一種資料夾找。``where``：``kinds()`` 的結果。"""
    kind = (where or kinds()).get(run)
    if kind is None:
        raise GateError(f"{run}：不是登記的應考模型")
    if kind not in found:
        raise GateError(f"{run}：沒有給 {kind} 的打分資料夾")
    folder, doc = found[kind]
    if kind == OLD:
        row, want = doc["runs"].get(run), found[SELECTED][1]["reused"][run]
        keys = ("group", "size", "seed", "held_family", "step")
        if row is None or any(row.get(k) != want[k] for k in keys):
            raise GateError(f"{run}：12/19 的打分紀錄跟這次核對的不一樣")
    if not (folder / retest.score_file(run)).is_file():
        raise GateError(f"找不到 {run} 的分數（應該在 {folder}）")
    return folder


# ---- 指令 ----


def models(args):
    selected, last = selected_models(), last_models()
    print(f"# 2.3-22 期末考的名單：挑中存檔 {len(selected)} 個、最後一步存檔 {len(last)} 個。")
    print("# 這個檔是 student_exam.py models 的輸出；正式考試要跟程式裡的完全一樣。")
    print("# 沿用 12/19 分數、不重新打分的（照 2.3-18）：")
    print("\n".join(f"#   {n}" for n in reused_models()))
    print("# 挑中的存檔：")
    print("\n".join(selected))
    print("# 最後一步的存檔（另外打分、另外存，只報不判）：")
    print("\n".join(last))


def groups(args):
    print(json.dumps(gate_groups(), ensure_ascii=False, indent=1))


def read_old_lock(args):
    """12/19 的鎖定檔。``--out`` 已經存在就先停。"""
    if args.out.exists():
        raise SystemExit(f"停止：{args.out} 已經存在，不覆蓋")
    old = args.old_lock or args.base / retest.OLD_LOCK
    doc = retest.read_json(old)
    if doc.get("partial", True):
        raise SystemExit(f"停止：{old} 是試跑的鎖定檔")
    return old, doc


def save(path, made):
    path.parent.mkdir(parents=True, exist_ok=True)
    retest.write_json(path, made)
    print(f"寫好 {path}，sha256 {retest.sha(path)}")


def verify(args):
    _, doc = read_old_lock(args)
    save(args.out, verify_weights(args.base, doc["dev_uid_sha256"], args.device))


def lock(args):
    old, doc = read_old_lock(args)
    if not args.weights.is_file():
        raise SystemExit(f"停止：找不到 {args.weights}，先跑 verify-weights")
    locked = {r["run"]: r for r in doc["runs"]}
    who = (args.base, locked, doc["calibration_sha256"], retest.sha(old))
    save(args.out, make_lock(*who, retest.old_result(old), retest.read_json(args.weights)))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ops = parser.add_subparsers(dest="op", required=True)
    ops.add_parser("models")
    ops.add_parser("groups")
    v = ops.add_parser("verify-weights", help="載入每個權重檔，用開發集跟訓練時存的分數比")
    v.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    k = ops.add_parser("lock", help="核對全部模型，寫鎖定檔")
    k.add_argument("--weights", type=Path, required=True, help="verify-weights 寫的檔")
    for p in (v, k):
        p.add_argument("--base", type=Path, default=rr_jobs.RUNS, help="預設 student-road/runs")
        p.add_argument("--old-lock", type=Path, help=f"預設是 --base 底下的 {retest.OLD_LOCK}")
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    {"models": models, "groups": groups, "verify-weights": verify, "lock": lock}[args.op](args)


if __name__ == "__main__":
    main()
