"""2.3-24 定案以後的補充：清單、記檔、放回的規則、模型檢查、判定、五張表。全部是假資料。"""

import ast
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_student_exam_revised as exam_helper
import test_student_fm as training
import test_student_mock_exam as helper

from canfl.student import data, fm_train
from canfl.student import gates as G
from canfl.teacher import capture

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FAMILIES = data.FAMILIES
LONG, HELD, CLOUD = "S1-long-M-s2", "S1+dense-refill-fuzzing-M-s1", "S1+dense-public-M-s3"
KINDS = (LONG, HELD, CLOUD)
study, public = training.study, training.public  # 真的訓練 4 步用的假資料（fixture）


@pytest.fixture(scope="module")
def cli():
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield importlib.import_module("student_followup")
    finally:
        sys.path.remove(str(SCRIPTS))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value)
    path.write_text(text, encoding="utf-8")


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---- 清單 ----


def option(command, flag):
    words = command.split()
    assert words.count(flag) <= 1
    return words[words.index(flag) + 1] if flag in words else None


def check_line(cli, line, root):
    name, command = line.split("\t")
    record, training, seal = command.split(" && PYTHONPATH")[1:]  # 先記檔，再訓練，最後封存
    assert "scripts/student_followup.py seal" in seal and option(seal, "--name") == name
    assert ("--smoke" in seal) == (root == cli.TRIAL)  # 封存同一個資料夾裡的那一個
    training = training.split(" && ")[0]
    assert "scripts/student_followup.py inputs" in record and option(record, "--name") == name
    assert Path(option(record, "--to")) == root / "inputs"
    assert "-m canfl.student.fm_train" in training
    kind, family, seed = cli.names()[name]
    packs = cli.rr_jobs.STUDY / "K"
    want = {
        "--group": "S1-long" if kind == "S1-long" else "S1+dense",
        "--size": "M",
        "--seed": str(seed),
        "--schedule": "T",
        "--select-scale": "percentile",
        "--shared": str(cli.rr_jobs.SHARED),
        "--calibration": str(cli.rr_jobs.CALIBRATION),
        "--out": f"{root}/runs/{name}",
        "--pack": None if kind == "S1-long" else str(packs / (family or "all")),
        "--held-family": family,
        "--pack-refill": str(packs / "all") if family else None,
        "--fill-source": "public" if kind == "S1+dense-public" else None,
        "--public-windows": str(cli.PUBLIC) if kind == "S1+dense-public" else None,
        **dict.fromkeys(("--pack-subset", "--score-weight", "--feat", "--shuffle-targets")),
    }
    assert {k: option(training, k) for k in want} == want
    return name


def test_forty_jobs(cli, capsys):
    cli.main(["jobs"])
    lines = capsys.readouterr().out.splitlines()
    root = cli.RUNS / "student-followup-20270101"
    found = [check_line(cli, x, root) for x in lines]
    assert found == list(cli.names()) and len(set(found)) == 40
    kinds = [cli.names()[n] for n in found]
    assert sorted(s for k, _, s in kinds if k == "S1-long") == [0, 1, 2, 3, 4]
    assert sorted(s for k, _, s in kinds if k == "S1+dense-public") == [0, 1, 2, 3, 4]
    held = {(f, s) for k, f, s in kinds if k == "S1+dense-refill"}
    assert held == {(f, s) for f in FAMILIES for s in range(5)}
    assert not any("--smoke" in x for x in lines)
    cli.main(["jobs", "--smoke"])
    lines = capsys.readouterr().out.splitlines()
    assert cli.TRIAL.as_posix().endswith("demo-runs/student-followup-smoke-20270101")
    assert len([check_line(cli, x, cli.TRIAL) for x in lines]) == 3
    assert all(x.count("--smoke") == 2 for x in lines)  # 訓練和封存都是試跑的


def test_registered_numbers_follow_the_training_program(cli):
    assert cli.REFILL_WINDOWS == fm_train.REFILL_WINDOWS
    assert cli.ATTACK_SHARE == fm_train.ATTACK_SHARES["attack5"]
    assert cli.ATTACK_SEED == fm_train.ATTACK_SEED
    assert (cli.PUBLIC_WINDOWS, cli.BATCH) == (28_909, data.BATCH)
    source = Path(fm_train.__file__).read_text(encoding="utf-8")
    assert all(f'"{k}":' in source for k in (*cli.REFILL_FIELDS, *cli.FILL_FIELDS))
    assert all(f'"{k}"' in source for k in ("public_mlm", "local_mlm", "fm_score_msg"))
    assert set(cli.held_names()) == {(f, s) for f in FAMILIES for s in range(5)}
    assert cli.held_names()["fuzzing", 3] == "S1+dense-held-fuzzing-M-s3"


def test_the_earlier_records_are_those_of_the_registrations(cli):
    """三份更早的紀錄，檔案自己的 sha256 寫在 2.3-23、2.3-22 的登記文件裡。"""
    docs = SCRIPTS.parent / "docs/steps"
    text = (docs / "2.3-23-student-supplement.md").read_text(encoding="utf-8")
    assert f"`result.json` 的 sha256 是 `{cli.SUPP_REPORT_SHA}`" in text
    text = (docs / "2.3-22-exam-revision.md").read_text(encoding="utf-8")
    assert f"`model-lock.json` 的 sha256 是 `{cli.MODEL_LOCK_SHA}`" in text
    assert f"`judge/result.json` 是 `{cli.JUDGE_SHA}`" in text
    root = cli.RUNS
    assert cli.SUPP_REPORT == root / "student-supp-20261231/report/result.json"
    assert cli.MODEL_LOCK == root / "student-final-20261231/model-lock.json"


def test_the_words_are_those_of_the_registration(cli):
    path = SCRIPTS.parent / "docs/steps/2.3-24-student-followup.md"
    text = path.read_text(encoding="utf-8")
    for part, three in cli.WORDS.items():
        section = text.split(f"## {part}　")[1].split("\n## ")[0]
        for side, words in zip(cli.SIDES, three, strict=True):
            assert f"| {side} | {words} |" in section


# ---- 假的主機資料夾 ----

PACK, NORMALS = 8192, 6749


def columns(uids):
    """窗的每個欄位各一格就夠：這裡只看哪一列是哪一窗。"""
    one = np.asarray(uids)[:, None]
    return {"window_uid": np.asarray(uids), **{k: one * 1.0 for k in data.WINDOW_FIELDS}}


def fake_packs():
    """全部類型的知識包，照登記的數量安排「佔 5%」會抽到的攻擊窗；和 6 份藏起一類的。"""
    rng = np.random.default_rng(0)
    uids = np.sort(rng.choice(np.arange(100_000, 400_000, 2), PACK, replace=False))
    attack = rng.permutation(np.arange(PACK) < PACK - NORMALS)
    attacks = np.flatnonzero(attack)
    family = np.full(PACK, "normal", dtype="<U20")
    family[attacks] = rng.choice(FAMILIES, len(attacks))
    picked = np.random.default_rng(2315).choice(attacks, 355, replace=False)
    counts = fm_train.REFILL_WINDOWS
    family[picked] = np.repeat(list(counts), list(counts.values()))
    out = {None: (uids, attack, family)}
    for f in FAMILIES:
        keep = family != f
        more = rng.choice(np.arange(1, 500_000, 2), (~keep).sum(), replace=False)
        ids = np.concatenate([uids[keep], more])
        order = np.argsort(ids)
        new = np.zeros(len(more), bool)
        labels = (
            np.concatenate([attack[keep], new]),
            np.concatenate([family[keep], np.full(len(more), "normal")]),
        )
        out[f] = (ids[order], *(x[order] for x in labels))
    return out


class FakeRoad:
    """``RoadWindows`` 用到的部分：28,909 個公開正常窗。"""

    hash = "table"

    def __init__(self):
        self.public_normal = np.zeros(60_000, bool)
        self.public_normal[np.random.default_rng(1).permutation(60_000)[:28_909]] = True
        self.recordings = np.full(60_000, "ambient_dyno_reverse")
        self.checked = None

    def vocab(self):
        return np.array([100, 101])

    def raw(self, ids):
        return columns(ids)

    def validate_training(self, ids, part):
        self.checked = (len(ids), part)


@pytest.fixture(scope="module")
def host(cli, tmp_path_factory):
    """訓練會讀的檔、以前記下的雜湊、同種子的舊模型。只讀；要改的測試用 ``base``。"""
    root = tmp_path_factory.mktemp("host")
    build_host(cli, root)
    return root


@pytest.fixture
def base(cli, tmp_path):
    root = tmp_path / "host"
    build_host(cli, root)
    return root


def at(cli, root, path):
    return root / path.relative_to(cli.RUNS)


def build_host(cli, root):
    sha, jobs, old = cli.retest.sha, cli.rr_jobs, cli.tables_cli
    write(at(cli, root, jobs.CALIBRATION), "calibration")
    shared, road = at(cli, root, jobs.SHARED), FakeRoad()
    made = {"local_uid_sha256": "local-uid", "window_table_hash": "table"}
    write(shared / "manifest.json", made | {"id_vocab": [100, 101], "local_seed": 31})
    write(shared / "local.npz", "local")
    label = np.repeat([0, 6], [1000, 760])
    group = np.where(label > 0, "fuzzing_attack_2", "ambient_dyno_reverse")
    np.savez(
        shared / "dev.npz", window_uid=np.arange(1760) + 900_000, label=label, recording_group=group
    )
    table = at(cli, root, old.TABLE)
    table.parent.mkdir(parents=True)
    ids = np.flatnonzero(road.public_normal)
    meta = {
        "windows": 28_909,
        "window_uid_sha256": data.uid_digest(ids),
        "window_table_hash": "table",
    }
    np.savez(table, meta=json.dumps(meta))
    for family, (uids, attack, kinds) in fake_packs().items():
        folder = cli.held_pack(family, root)
        folder.mkdir(parents=True)
        np.savez(folder / "windows.npz", **columns(uids))
        # 同一窗在不同的知識包裡分數故意不同，看得出是從哪一份拿的
        score = uids[:, None] * 1.0 + (0.5 if family else 0)
        np.savez(folder / "fm_msg_nll.npz", window_uid=uids, msg_nll=score)
        groups = np.where(attack, np.char.add(kinds, "_attack_1"), "ambient_dyno_reverse")
        np.savez(
            folder / "labels.npz",
            window_uid=uids,
            is_attack=attack,
            family=kinds,
            recording_group=groups,
        )
        made = {"held_family": family, "window_uid_sha256": data.uid_digest(uids)}
        made |= {"fm_sha256": "teacher", "window_table_hash": "table"}
        made |= {"recordings": {"ambient_dyno_reverse": 1, "max_speedometer_attack_3": 2}}
        write(folder / "manifest.json", made)
        record = {"source_pack_sha256": {"labels.npz": sha(folder / "labels.npz")}}
        record |= {"table_sha256": sha(table)}
        write(at(cli, root, old.PACKS) / (family or "all") / "manifest.json", record)
    cli.make_public(road, root, at(cli, root, cli.PUBLIC), "a" * 40)
    assert road.checked == (28_909, "public")
    for (family, seed), name in cli.held_names().items():
        write_old(cli, root, f"{cli.final.ROOT}", name, family, seed)
    for seed in range(5):
        write_old(cli, root, cli.mock.NEW_ROOT, f"S1+dense-M-s{seed}", None, seed)
    for name in KINDS:
        write_run(cli, root, name)


def write_old(cli, root, home, name, family, seed):
    """同種子的舊模型：設定，和訓練前記下的檔。"""
    pack, shared = cli.held_pack(family, root), at(cli, root, cli.rr_jobs.SHARED)
    paths = {"calibration": at(cli, root, cli.rr_jobs.CALIBRATION)}
    paths |= {f"shared/{f}": shared / f for f in ("manifest.json", "local.npz", "dev.npz")}
    paths |= {f"pack/{f}": pack / f for f in ("manifest.json", "windows.npz", "fm_msg_nll.npz")}
    files = {k: {"path": str(p), "sha256": cli.retest.sha(p)} for k, p in paths.items()}
    write(root / home / "inputs" / f"{name}.json", {"files": files})
    want = cli.lead.expected(cli.supp.PLAIN)
    config = {k: v for k, v in want.items() if k not in cli.lead.SUBSET_FIELDS}
    config |= {"group": "S1+dense", "held_family": family, "seed": seed, "pack": str(pack)}
    config |= {"pack_uid_sha256": read(pack / "manifest.json")["window_uid_sha256"]}
    config |= {"pack_fm_sha256": "teacher", "local_uid_sha256": "local-uid", "commit": "b" * 40}
    config |= {"exclude_dev_recordings": None, "parameters": 598_304, "gpu": "RTX 4060 Ti"}
    config |= {"seeds": {"init": seed}, "local_windows": 112_613, "local_batches_per_pass": 3519}
    write(root / home / "runs" / name / "config.json", config)


def settings(cli, root, name):
    old = read(root / cli.reference_run(name) / "config.json")
    want = cli.expected(name, root, cli.describe_inputs(name, root))
    return old | want | {"commit": "c" * 40}


def results(cli, name):
    kind, family, _ = cli.names()[name]
    seen = [n for n in G.CLASSES10.values() if n.removeprefix("masq_") != family]
    held = [n for n in G.CLASSES10.values() if n not in seen]

    def row(value):
        one = {"macro_auc": value, "per_class": dict.fromkeys(seen, value)}
        parts = ("fill",) if kind == "S1-long" else ("fill", "head")
        return one | {"components": dict.fromkeys(parts, one)}

    steps = cli.lead.CHECKPOINTS
    dev = {str(s): row(0.95 if s in steps[3:5] else 0.9) for s in steps}  # 同分挑前面的
    both = {how: dict.fromkeys(held, {}) for how in ("max", "mean")} if family else {}
    fill, loss = "public_mlm" if kind == "S1+dense-public" else "local_mlm", []
    for step in sorted({*range(100, 12_606, 100), *steps}):  # 第 10,558 步才開始教分數
        both_terms = kind != "S1-long" and step > 10_557
        loss.append({"step": step, fill: 0.1} | ({"fm_score_msg": 0.2} if both_terms else {}))
    found = {"development": dev, "selected_step": steps[3], "loss": loss}
    return found | {"held_family_development": both}


def write_run(cli, root, name, change=None, **changes):
    path = root / cli.ROOT / "runs" / name
    write(path / "config.json", settings(cli, root, name) | changes)
    metrics = results(cli, name)
    if change:
        change(metrics)
    write(path / "metrics.json", metrics)
    for step in (10_941, 12_605):
        write(path / f"step-{step}.pt", f"weights {name} {step}")
    for step in cli.lead.CHECKPOINTS:
        write(path / f"dev-step-{step}.npz", f"scores {name} {step}")
    home = root / cli.ROOT
    write(home / "inputs" / f"{name}.json", cli.describe_inputs(name, root))
    write(home / "seals" / f"{name}.json", cli.describe_seal(name, home))
    return path


# ---- 丙的填空窗 ----


def test_public_windows_are_the_teachers_and_shuffled(cli, base, tmp_path):
    folder = at(cli, base, cli.PUBLIC)
    made, ids = read(folder / "manifest.json"), np.flatnonzero(FakeRoad().public_normal)
    with np.load(folder / "windows.npz") as z:
        assert set(z.files) == {"window_uid", *data.WINDOW_FIELDS}  # 跟 local.npz 一樣
        order = z["window_uid"]
    assert order.tolist() == np.random.default_rng(31).permutation(ids).tolist()
    assert made["windows"] == 28_909 and made["window_uid_sha256"] == data.uid_digest(order)
    with pytest.raises(SystemExit, match="已經存在"):
        cli.make_public(FakeRoad(), base, folder, "a" * 40)
    fewer, other, vocab = FakeRoad(), FakeRoad(), FakeRoad()
    fewer.public_normal[ids[0]] = False
    other.hash = "other"
    vocab.vocab = lambda: np.array([100])
    for road, word in ((fewer, "28908"), (other, "窗總表"), (vocab, "ID 清單")):
        with pytest.raises(SystemExit, match=word):
            cli.make_public(road, base, tmp_path / "new", "a" * 40)
    np.savez(at(cli, base, cli.tables_cli.TABLE), meta=json.dumps({"windows": 28_909}))
    with pytest.raises(SystemExit, match="12/28"):
        cli.make_public(FakeRoad(), base, tmp_path / "new", "a" * 40)
    assert not (tmp_path / "new").exists()


# ---- 訓練前記檔 ----


@pytest.mark.parametrize("family", FAMILIES)
def test_refill_plan_is_what_the_training_program_does(cli, host, family):
    """這裡自己算的一份，跟訓練程式真的放回、拿掉的一模一樣。"""
    found = cli.describe_inputs(f"S1+dense-refill-{family}-M-s0", host)
    held, everything = cli.held_pack(family, host), cli.held_pack(None, host)
    raw, msg, fields = fm_train.refill_pack(held, everything, family)
    assert found["refill"] == fields and set(fields) == set(cli.REFILL_FIELDS)
    assert fields["pack_refill_windows"] == cli.REFILL_WINDOWS[family]
    uids = raw["window_uid"]
    assert len(uids) == PACK and uids.tolist() == sorted(set(uids.tolist()))
    # 哪些放回、哪些拿掉：用集合自己算一次
    packs = {}
    for name, folder in (("held", held), ("all", everything)):
        with np.load(folder / "labels.npz") as z:
            packs[name] = dict(zip(z["window_uid"].tolist(), z["family"].tolist(), strict=True))
    back = set(uids.tolist()) - set(packs["held"])
    gone = set(packs["held"]) - set(uids.tolist())
    assert {packs["all"][u] for u in back} == {family}
    added = sorted(set(packs["held"]) - set(packs["all"]))
    assert gone == set(added[: len(back)]) and len(back) == cli.REFILL_WINDOWS[family]
    # 分數：放回的窗用全部類型那一份的，其他用藏起一類那一份的（假資料多了 0.5）
    extra = msg[:, 0].astype(float) - uids
    assert set(uids[extra == 0].tolist()) == back and set(extra.tolist()) == {0.0, 0.5}
    assert all(np.array_equal(raw[k][:, 0], uids) for k in data.WINDOW_FIELDS)


def change_pack(cli, base, family, **changes):
    path = cli.held_pack(family, base) / "manifest.json"
    write(path, read(path) | changes)


def test_wrong_packs_stop_the_refill(cli, host):
    held = cli.read_pack_index(cli.held_pack("fuzzing", host))
    everything = cli.read_pack_index(cli.held_pack(None, host))

    def plan(a=None, b=None, family="fuzzing", uids=held[1]):
        first = (held[0] | (a or {}), uids, held[2])
        return cli.refill_plan(first, (everything[0] | (b or {}), *everything[1:]), family, "K/all")

    assert plan()["pack_refill_windows"] == 3
    for changes, word in (
        ({"b": {"fm_sha256": "another"}}, "不是同一個老師模型"),
        ({"a": {"window_table_hash": "x"}}, "窗總表"),
        ({"b": {"held_family": "accelerator"}}, "全部類型"),
        ({"a": {"held_family": None}}, "不是藏起"),
        ({"family": "accelerator"}, "不是藏起"),
        ({"uids": everything[1]}, "已經在"),
        ({"uids": held[1][held[1] % 2 == 0]}, "補進來的窗只有 0"),
    ):
        with pytest.raises(SystemExit, match=word):
            plan(**changes)
    few = everything[2] | {"family": np.full(PACK, "fuzzing")}  # 抽到的 355 個全部是這一類
    with pytest.raises(SystemExit, match="要放回 355 窗，登記的是 3"):
        cli.refill_plan(held, (everything[0], everything[1], few), "fuzzing", "K/all")


def test_mock_exam_windows_must_not_be_in_the_pack(cli, host):
    pack = cli.read_pack_index(cli.held_pack(None, host))
    dev = {"window_uid": np.arange(1760) + 900_000, "label": np.repeat([0, 6], [1000, 760])}
    dev["recording_group"] = np.where(dev["label"] > 0, "fuzzing_attack_2", "ambient")
    found = cli.check_overlap([pack], dev)
    assert found == {"checked_windows": PACK, "mock_windows": 1760, "shared": 0}
    inside = dev | {"window_uid": np.append(dev["window_uid"][1:], pack[1][0])}
    with pytest.raises(SystemExit, match="有 1 個也在模擬考裡"):
        cli.check_overlap([pack], inside)
    with pytest.raises(SystemExit, match="有 1 個也在模擬考裡"):
        cli.check_overlap([pack], dev, [900_000])
    group = dev | {"recording_group": np.full(1760, "fuzzing_attack_1")}
    with pytest.raises(SystemExit, match="同一個錄製檔"):
        cli.check_overlap([pack], group)
    for name in ("max_speedometer_attack_1", "max_speedometer_attack_1_masquerade"):
        made = pack[0] | {"recordings": {name: 3}}
        with pytest.raises(SystemExit, match=name):
            cli.check_overlap([(made, *pack[1:])], dev)


def test_inputs_are_recorded_before_training(cli, host, tmp_path, monkeypatch, capsys):
    describe = cli.describe_inputs
    monkeypatch.setattr(cli, "describe_inputs", lambda n, _, d: describe(n, host, d))
    checked = []
    monkeypatch.setattr(cli.tables_cli, "check_calibration", checked.append)
    pack = {f"pack/{f}" for f in ("manifest.json", "windows.npz", "fm_msg_nll.npz", "labels.npz")}
    common = {"calibration", "shared/manifest.json", "shared/dev.npz"}
    want = {
        LONG: common | {"shared/local.npz"},
        HELD: common | {"shared/local.npz"} | pack | {x.replace("pack", "all") for x in pack},
        CLOUD: common | pack | {"public/manifest.json", "public/windows.npz"},
    }
    for name, files in want.items():
        args = ["inputs", "--name", name, "--to", str(tmp_path)]
        cli.main(args)
        found = read(tmp_path / f"{name}.json")
        assert set(found["files"]) == files, name
        assert checked.pop() == found["files"]["calibration"]["sha256"]
        cli.main(args)
        assert "跟上次記的一樣" in capsys.readouterr().out
        write(tmp_path / f"{name}.json", found | {"seed": 9})
        with pytest.raises(SystemExit, match="不一樣"):
            cli.main(args)
    assert found["overlap"]["checked_windows"] > PACK  # 丙：知識包加填空窗都查
    with pytest.raises(SystemExit, match="不是登記的 40 個"):
        cli.main(["inputs", "--name", "S1+dense-M-s0", "--to", str(tmp_path)])
    with pytest.raises(SystemExit, match="就要給 --base、--base-last、--supp"):
        cli.main(["inputs", "--to", str(tmp_path)])


@pytest.mark.parametrize(
    ("name", "key"),
    [
        *((n, k) for n in KINDS for k in ("calibration", "shared/dev.npz")),
        *((n, k) for n in (LONG, HELD) for k in ("shared/local.npz",)),
        *((n, f"pack/{f}") for n in (HELD, CLOUD) for f in ("fm_msg_nll.npz", "labels.npz")),
        *((HELD, f"all/{f}") for f in ("windows.npz", "fm_msg_nll.npz", "labels.npz")),
        (CLOUD, "public/windows.npz"),
    ],
)
def test_changed_inputs_stop_the_training(cli, base, name, key):
    path = Path(cli.describe_inputs(name, base)["files"][key]["path"])
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="停止"):
        cli.read_inputs(name, base, cli.retest.sha)
    assert cli.check_model(base, name)[2]


@pytest.mark.parametrize("name", KINDS)
def test_old_records_without_a_file_stop_the_training(cli, base, name):
    """舊紀錄少了任何一個該比的檔就停；以前會當成不用比。"""
    kind, family, seed = cli.names()[name]
    files = cli.describe_inputs(name, base)["files"]
    apart = {k for k in files if k.startswith(("all/", "public/")) or k == "pack/labels.npz"}
    assert set(files) == {*cli.OLD_KEYS[kind], *apart}  # 每一個檔，不是跟舊紀錄比就是另外核對
    assert "pack/fm_msg_nll.npz" in cli.OLD_KEYS["S1+dense-refill"]
    home, old = (
        (cli.final.ROOT, f"S1+dense-held-{family}-M-s{seed}")
        if family
        else (cli.mock.NEW_ROOT, f"S1+dense-M-s{seed}")
    )
    path = base / home / "inputs" / f"{old}.json"
    good = read(path)
    for key in cli.OLD_KEYS[kind]:
        for value in (None, {"path": "x"}):
            less = {k: v for k, v in good["files"].items() if k != key}
            write(path, {"files": less if value is None else less | {key: value}})
            with pytest.raises(SystemExit, match=f"少了 {key}"):
                cli.read_inputs(name, base, cli.retest.sha)
    write(path, good)
    cli.read_inputs(name, base, cli.retest.sha)


def test_the_whole_pack_needs_its_old_record_too(cli, base):
    """乙放回的窗來自全部類型的知識包：那一份跟 2.3-19 訓練前記下的比。"""
    path = base / cli.mock.NEW_ROOT / "inputs/S1+dense-M-s1.json"
    good = read(path)
    for key in cli.PACK_KEYS:
        write(path, {"files": {k: v for k, v in good["files"].items() if k != key}})
        with pytest.raises(SystemExit, match=f"2.3-19 的 S1.dense 訓練前記下的檔少了 {key}"):
            cli.read_inputs(HELD, base, cli.retest.sha)


# ---- 核對新模型 ----


@pytest.mark.parametrize("name", KINDS)
def test_a_correct_model_passes(cli, host, name):
    steps, extra, bad = cli.check_model(host, name)
    assert bad == [] and (steps[False][0], steps[True][0]) == (10_941, 12_605)
    assert steps[False][1]["checkpoint_sha256"] != steps[True][1]["checkpoint_sha256"]
    fields = {LONG: None, HELD: cli.REFILL_FIELDS, CLOUD: cli.FILL_FIELDS}[name]
    assert extra is None if fields is None else set(extra) == set(fields)


def problems(cli, host, name, config=None, metrics=None):
    """用記憶體裡改過的紀錄檢查，不用複製資料夾。"""
    config = settings(cli, host, name) if config is None else config
    metrics = results(cli, name) if metrics is None else metrics
    original, run = cli.retest.read_json, host / cli.ROOT / "runs" / name
    swapped = {run / "config.json": config, run / "metrics.json": metrics}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(cli.retest, "read_json", lambda p: swapped[p] if p in swapped else original(p))
        m.setattr(cli, "check_seal", lambda *_: [])  # 封存有自己的測試；這裡要看別的檢查抓不抓得到
        return cli.check_model(host, name)[2]


COMMON = {
    "group": "main-dense",
    "seed": 4,
    "steps": 12_605.5,
    "score_from_step": 1,
    "checkpoints": [10_557, 12_605],
    "local_fill": False,
    "select_scale": "q_align",
    "smoke": True,
    "commit": "abc",
    "gpu": "RTX 2080 Ti",
    "held_family": "accelerator",
    "pack": "K/other",
    "pack_uid_sha256": "other",
    "local_uid_sha256": "other",
    "local_windows": 5,
    "parameters": 1,
    "pack_subset": "attack5",  # 這三種都不該有
    "surprise": 1,
}


def test_wrong_settings_are_caught(cli, host):
    only = {
        LONG: {"dense": True, "fill_source": "public", "pack_refill": "K/all"},
        HELD: {
            "pack_refill": "K/other",
            "pack_refill_windows": 4,
            "pack_refill_uid_sha256": "x",
            "pack_removed_uid_sha256": "x",
            "pack_windows": 8191,
            "pack_used_uid_sha256": "x",
            "fill_source": "public",
        },
        CLOUD: {
            "fill_source": "local",
            "fill_windows": 6749,
            "fill_uid_sha256": "x",
            "fill_batches_per_pass": 1,
            "pack_refill": "K/all",
        },
    }
    for name in KINDS:
        right = settings(cli, host, name)
        assert problems(cli, host, name, right) == []
        for key, value in (COMMON | only[name]).items():
            assert problems(cli, host, name, right | {key: value}), (name, key)
        for key in right:  # 少一個欄位也不行
            less = {k: v for k, v in right.items() if k != key}
            assert problems(cli, host, name, less), (name, key)


def test_wrong_metrics_are_caught(cli, host):
    def later(m):
        m["selected_step"] = 11_069  # 同分的後面那一個

    def fewer(m):
        m["development"].pop("12605")

    def terms(m):
        m["loss"][-1]["pack_mlm"] = 0.1

    def classes(m):  # 用了藏起來的類別，或少看一類
        row = m["development"]["10557"]
        row["per_class"] = row["per_class"] | {"extra": 0.9}

    def held(m):
        m["held_family_development"] = {"max": {"accelerator": {}}}

    for name in KINDS:
        for change in (later, fewer, terms, classes, held):
            metrics = results(cli, name)
            change(metrics)
            assert problems(cli, host, name, metrics=metrics), (name, change.__name__)
    local = results(cli, CLOUD)
    local["loss"][-1] = {"step": 12_605, "local_mlm": 0.1, "fm_score_msg": 0.1}
    assert any("loss" in x for x in problems(cli, host, CLOUD, metrics=local))  # 其實練了本地窗


def row_of(metrics, step):
    return next(x for x in metrics["loss"] if x["step"] == step)


def other_fill(m):  # 中間有一筆練的是另一種窗，最後一筆是對的
    row = row_of(m, 5000)
    name = next(k for k in row if k.endswith("_mlm"))
    row["pack_mlm"] = row.pop(name)


def too_early(m):  # 還沒到第 10,558 步就在教分數
    row_of(m, 10_500)["fm_score_msg"] = 0.1


def no_score(m):  # 教分數那一段，中間有一筆沒有教；只練填空的反過來，多了一項
    row = row_of(m, 11_000)
    if row.pop("fm_score_msg", None) is None:
        row["fm_score_msg"] = 0.1


def stopped_early(m):
    m["loss"].pop()


def one_missing(m):
    m["loss"].remove(row_of(m, 700))


def not_a_number(m):
    row_of(m, 300)["step"] = 300
    name = next(k for k in row_of(m, 300) if k.endswith("_mlm"))
    row_of(m, 300)[name] = float("nan")


def empty(m):
    m["loss"] = []


@pytest.mark.parametrize("name", KINDS)
def test_every_loss_record_is_checked(cli, host, name):
    for change, word in (
        (other_fill, "第 5000 步是"),
        (too_early, "第 10500 步是"),
        (no_score, "第 11000 步是"),
        (stopped_early, "最後一筆是第 12600 步"),
        (one_missing, "應該有"),
        (not_a_number, "NaN"),
        (empty, "有 0 筆"),
    ):
        metrics = results(cli, name)
        change(metrics)
        found = problems(cli, host, name, metrics=metrics)
        assert len(found) == 1 and "loss" in found[0] and word in found[0], change.__name__


# ---- 練完當場封存 ----


def test_changes_after_the_seal_are_found(cli, base):
    """練完以後換掉任何一個檔：權重、開發集分數（連沒挑中的那幾步）、設定，都不能打分。"""
    home = base / cli.ROOT
    folder, sealed = home / "runs" / LONG, home / "seals" / f"{LONG}.json"
    assert set(read(sealed)["files"]) == {p.name for p in folder.iterdir()}
    for file in ("step-10941.pt", "step-12605.pt", "dev-step-10941.npz", "dev-step-10557.npz"):
        good = (folder / file).read_bytes()
        (folder / file).write_bytes(good + b" ")
        found = cli.check_model(base, LONG)[2]
        assert found == [f"{file} 跟練完當場記下的不一樣"]
        (folder / file).write_bytes(good)
    (folder / "step-11069.pt").write_bytes(b"extra")
    assert any("存檔不對" in x for x in cli.check_model(base, LONG)[2])
    (folder / "step-11069.pt").unlink()
    assert cli.check_model(base, LONG)[2] == []
    sealed.unlink()
    assert cli.check_model(base, LONG)[2] == ["沒有練完當場記下的檔（seal）"]
    with pytest.raises(SystemExit, match="沒有練完當場記下的檔"):
        with pytest.MonkeyPatch.context() as m:
            m.setattr(cli, "names", lambda: {LONG: ("S1-long", None, 2)})
            cli.plan_models(base)


def real_run(cli, home, name, args):
    """真的練 4 步（S 大小、CPU），照工作清單的順序：記檔、訓練、封存。"""
    fm_train.train(args)
    write(home / "inputs" / f"{name}.json", {"name": name})
    cli.main(["seal", "--name", name, "--smoke"])
    return home / "runs" / name


def test_real_training_is_sealed_and_scored_again(cli, study, public, tmp_path, monkeypatch):
    """訓練程式真的寫出來的檔：損失紀錄、封存、重新打分都通過；換過就停。"""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(cli, "TRIAL", tmp_path)
    runs = {}
    for name in (LONG, CLOUD):
        out = tmp_path / "runs" / name
        if name == LONG:
            args = training.options(study, "S1-long", out, pack=None)
        else:
            args = training.fill_options(study, public, out)
        folder, kind = real_run(cli, tmp_path, name, args), cli.names()[name][0]
        config, metrics = read(folder / "config.json"), read(folder / "metrics.json")
        assert cli.check_losses(config, metrics, kind) == [] and len(metrics["loss"]) == 2
        for step in {metrics["selected_step"], 4}:
            info = {"run": f"runs/{name}", "step": step, "group": kind, "held_family": None}
            info["checkpoint_sha256"] = cli.retest.sha(folder / f"step-{step}.pt")
            info["dev_step_sha256"] = cli.retest.sha(folder / f"dev-step-{step}.npz")
            runs[f"{name}@{step}"] = info
        cli.main(["seal", "--name", name, "--smoke"])  # 沒有變就可以再叫一次
    rr = importlib.import_module("student_rerun_eval")
    vocab, cpu = np.array([100, 101, 102]), torch.device("cpu")
    dev, raw = fm_train.load_windows(study.shared / "dev.npz", vocab, ("label", "recording_group"))
    score_one = cli.retest.scorer(rr, tmp_path, {"dev": dev}, vocab, cpu)

    def check():
        return cli.check_weights(rr, tmp_path, runs, raw["label"], score_one)

    found = check()
    assert found["tolerance"] == 1e-4 and set(found["models"]) == set(runs)
    comps = {n: set(x["largest_gap"]) for n, x in found["models"].items()}
    assert comps[f"{LONG}@4"] == {"fill"} and comps[f"{CLOUD}@4"] == {"fill", "head"}
    assert max(g for x in found["models"].values() for g in x["largest_gap"].values()) < 1e-5
    # 同一個模型，另一組參數：差一點點也要停，並說是哪一個檔
    path = tmp_path / "runs" / LONG / "step-4.pt"
    good, weights = path.read_bytes(), torch.load(path, weights_only=True)
    torch.save({k: v * 1.01 if v.is_floating_point() else v for k, v in weights.items()}, path)
    with pytest.raises(SystemExit) as stopped:
        check()
    assert f"{LONG}@4（{path}）" in str(stopped.value) and "跟訓練時存的差" in str(stopped.value)
    assert CLOUD not in str(stopped.value)
    with pytest.raises(SystemExit, match="記下的跟現在的不一樣"):
        cli.main(["seal", "--name", LONG, "--smoke"])
    # 開發集分數一起換掉：算不出訓練紀錄寫的 AUROC
    path.write_bytes(good)
    dev_file = path.with_name("dev-step-4.npz")
    z = arrays(dev_file)
    np.savez(dev_file, **z | {"fill": -z["fill"]})
    one = {f"{LONG}@4": runs[f"{LONG}@4"]}
    with pytest.raises(SystemExit, match="算不出訓練紀錄寫的 AUROC"):
        cli.check_weights(
            *(rr, tmp_path, one, raw["label"]),
            lambda name, info: {k: -v for k, v in score_one(name, info).items()},
        )


def test_seal_needs_a_finished_training(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "TRIAL", tmp_path)
    with pytest.raises(SystemExit, match="還沒練完"):
        cli.main(["seal", "--name", LONG, "--smoke"])
    with pytest.raises(SystemExit, match="不是登記的 40 個"):
        cli.main(["seal", "--name", "S1+dense-M-s0", "--smoke"])
    assert not (tmp_path / "seals").exists()


def test_plan_has_both_checkpoints_and_needs_every_model(cli, base, monkeypatch):
    with pytest.raises(SystemExit, match="沒有 config.json"):
        cli.plan_models(base)
    first = {n: cli.names()[n] for n in KINDS}
    monkeypatch.setattr(cli, "names", lambda: first)
    plan = cli.plan_models(base)
    assert list(plan) == [cli.run_name(n, x) for n in KINDS for x in (False, True)]
    info = plan[cli.run_name(HELD, True)]
    assert (info["run"], info["last"], info["step"]) == (cli.run_name(HELD), True, 12_605)
    assert (info["part"], info["held_family"], info["seed"]) == ("乙", "fuzzing", 1)
    assert info["windows"]["pack_refill_windows"] == 3
    assert "windows" not in plan[cli.run_name(LONG)]
    record = base / cli.ROOT / "inputs" / f"{LONG}.json"
    write(record, read(record) | {"seed": 9})
    with pytest.raises(SystemExit, match="訓練前記下的檔跟現在的不一樣"):
        cli.plan_models(base)
    record.unlink()
    with pytest.raises(SystemExit, match="沒有訓練前記下的檔"):
        cli.plan_models(base)


# ---- 只能用模擬考 ----


def test_scoring_refuses_other_places(cli, tmp_path, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("不該走到這裡")

    monkeypatch.setattr(cli, "plan_models", never)
    runs = cli.RUNS
    for path in (
        runs / "student-final-20261231/exam",
        runs / "student-final-20261231/mock",
        runs / "student-rerun-20261219/test-20261219/result",
        runs / "student-retest-20261228/exam-two-tables",
        runs / cli.ROOT / "exam",
        runs / cli.ROOT / "final-exam",
    ):
        with pytest.raises(SystemExit, match="期末考"):
            cli.main(["score", "--out", str(path)])
    for path in (tmp_path / "scores", runs / cli.mock.NEW_ROOT / "mock"):
        with pytest.raises(SystemExit, match="只能放在"):
            cli.main(["score", "--out", str(path)])
    cli.refuse_exam(runs / cli.ROOT / "mock")
    cli.refuse_exam(runs / "student-dense-20261229/mock-exam-last")


def test_reports_refuse_folders_with_exam_windows(cli, tmp_path):
    for name in ("scores", "base", "last", "supp"):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "windows.npz", dev_label=np.zeros(3))
    np.savez(tmp_path / "supp/windows.npz", dev_label=np.zeros(3), test_uid=np.arange(3))
    args = [x for n in ("base", "supp") for x in (f"--{n}", str(tmp_path / n))]
    out = ["--out", str(tmp_path / "out")]
    more = ["--scores", str(tmp_path / "scores"), "--base-last", str(tmp_path / "last")]
    with pytest.raises(SystemExit, match="有期末考的窗（test_uid）"):
        cli.main(["report", *args, *more, *out])
    write(tmp_path / "supp/scores.json", {})
    with pytest.raises(SystemExit, match="有期末考的窗（test_uid）"):
        cli.main(["tables", *args, *out, "--exam", "x", "--clean", "x"])
    assert not (tmp_path / "out").exists()


CAL_UIDS = np.arange(200, 208)  # 假的校準窗編號；切兩半是 cal_a、cal_b
DEV_LABEL = np.array([0, 0, 0, 0, 1, 1, 6, 6])
OLD_LAST = "student-final-20261231/runs/S1+dense-held-accelerator-M-s0@last"


class FakeContext:
    """窗總表：編號 0～7 是模擬考的窗，之後每一檔錄製各 3 窗，90 起是考卷。"""

    def __init__(self, exam):
        names = [*helper.CLEAN, "ambient_dyno_reverse"]
        self.segments = [SimpleNamespace(name=f"{n}#0") for n in names]
        seg = np.full(300, 4)
        for i in range(4):
            seg[10 + 3 * i : 13 + 3 * i] = i
        self.table, self.test = np.array([(i,) for i in seg], dtype=[("seg", int)]), exam


def fake_scoring(cli, monkeypatch, root, exam_uids):
    """假的 torch 那一邊；核對權重、算 AUROC 用真的函式。回傳（打過分的窗, 載入過的存檔）。"""
    monkeypatch.setattr(cli, "RUNS", root / "runs")
    original, seen, loaded = cli.retest.read_json, [], []
    lock = {"calibration_sha256": "c", "runs": [1]}
    fake_files = (cli.RUNS / cli.retest.OLD_LOCK, Path("meta"))
    monkeypatch.setattr(cli.retest, "read_json", lambda p: lock if p in fake_files else original(p))
    sha = cli.retest.sha
    monkeypatch.setattr(cli.retest, "sha", lambda p: "sha" if p in fake_files else sha(p))
    monkeypatch.setattr(cli, "read_lock", lambda path: "lock")
    calibration = root / "calibration.npz"
    np.savez(calibration, window_uid=CAL_UIDS, recording_group=np.repeat("a", 8))
    monkeypatch.setattr(cli.rr_jobs, "CALIBRATION", calibration)

    def value(folder, step, x):  # 每個存檔的分數都不同
        return (np.arange(1, len(x.ids) + 1) * (1 + len(folder.name) + step)).astype(float)

    def saved(run, step, group):
        folder = cli.RUNS / run
        folder.mkdir(parents=True, exist_ok=True)
        z = {c: value(folder, step, SimpleNamespace(ids=DEV_LABEL)) for c in cli.components(group)}
        np.savez(folder / f"dev-step-{step}.npz", labels=DEV_LABEL, fused=z["fill"], **z)
        path = folder / "metrics.json"
        metrics = read(path) if path.is_file() else {"development": {}}
        rows = {c: fm_train.auc_metrics(v, DEV_LABEL) for c, v in z.items()}
        metrics["development"][str(step)] = {"components": rows}
        write(path, metrics)
        write(folder / f"step-{step}.pt", "weights")
        write(folder / "config.json", {"group": group})
        info = {"run": run, "step": step, "group": group, "held_family": None}
        return info | {"checkpoint_sha256": "checkpoint"}

    def fresh(rows):  # 計畫是打分的時候才算的，測試中途換過的檔也要算進去
        def digest(x):
            return cli.retest.sha(cli.RUNS / x["run"] / f"dev-step-{x['step']}.npz")

        return {n: x | {"dev_step_sha256": digest(x)} for n, x in rows.items()}

    run = cli.run_name(LONG)
    plan = {run: saved(run, 7, "S1-long"), f"{run}@last": saved(run, 9, "S1-long")}
    held = {OLD_LAST: saved(OLD_LAST.removesuffix("@last"), 12_605, "S1+dense")}
    monkeypatch.setattr(cli, "plan_models", lambda base, smoke: fresh(plan))
    monkeypatch.setattr(cli, "plan_held_last", lambda base, lock, digest, smoke: fresh(held))

    def load_inputs(rr, calibration, lock, smoke):
        assert smoke is True  # 考卷的位置放的是模擬考的窗
        sizes = {"cal_a": 4, "cal_b": 4, "dev": 8, "test": 8}
        sets = {k: SimpleNamespace(name=k, ids=np.zeros(n)) for k, n in sizes.items()}
        for n in (*helper.CLEAN, *G.CLEAN_COUNTS):
            sets[f"rec|{n}"] = SimpleNamespace(name=n, ids=np.zeros(5))
        windows = {"dev_uid": np.arange(8), "dev_label": DEV_LABEL, "test_uid": np.arange(8)}
        windows |= {f"cal_{x}_recording": np.repeat("a", 4) for x in "ab"}
        return windows, sets, "vocab"

    monkeypatch.setattr(cli.retest, "load_inputs", load_inputs)
    index = {n: (np.arange(c), c + 9) for n, c in helper.CLEAN.items()}
    monkeypatch.setattr(cli.mock, "clean_index", lambda context, meta: index)

    def score_windows(model, x, device, head, fill):
        seen.append(x.name)
        found = value(*model, x)
        return {"fill": found, "head": found} if head else {"fill": found}

    def load(path, step, vocab, device):
        loaded.append((path, step))
        return (path, step), read(path / "config.json")["group"] == "S1+dense", True

    cuda = SimpleNamespace(empty_cache=lambda: None)
    real = {k: getattr(fm_train, k) for k in ("calibration_halves", "held_labels", "auc_metrics")}
    context = FakeContext(exam_uids)
    fake = SimpleNamespace(
        verify=lambda lock: None,
        sft=SimpleNamespace(META=Path("meta")),
        data=SimpleNamespace(RoadWindows=SimpleNamespace(load=lambda: context)),
        torch=SimpleNamespace(device=lambda x: x, cuda=cuda),
        load=load,
        fm_train=SimpleNamespace(score_windows=score_windows, **real),
    )
    monkeypatch.setitem(sys.modules, "student_rerun_eval", fake)
    return seen, loaded


def test_scoring_sees_only_the_mock_exam(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "TRIAL", tmp_path)
    seen, loaded = fake_scoring(cli, monkeypatch, tmp_path, np.arange(90, 95))
    out = tmp_path / "mock"
    cli.main(["score", "--out", str(out), "--smoke"])
    assert set(seen) == {"cal_a", "cal_b", "dev", *helper.CLEAN}
    folder, old = cli.RUNS / cli.run_name(LONG), cli.RUNS / OLD_LAST.removesuffix("@last")
    three = [(folder, 7), (folder, 9), (old, 12_605)]  # 挑出來的、最後一步的、沒放回的最後一步
    assert loaded == [*three, *three]  # 先全部核對一次權重，再打分
    assert seen[:3] == ["dev"] * 3 and len(seen) == 3 + 3 * 7
    with np.load(out / "windows.npz") as z:
        assert not any(k.startswith("test") for k in z.files)
    assert (out / cli.retest.score_file(cli.run_name(LONG, True))).is_file()
    assert set(arrays(out / cli.retest.score_file(OLD_LAST))) >= {"dev|fill", "dev|head"}
    runs = read(out / "result.json")["runs"]
    assert set(read(out / "weights.json")["models"]) == set(runs)
    # 打完當場封存，放在分數資料夾外面：每個存檔綁住它自己的分數檔
    seal, sha = read(tmp_path / "seals/scores-mock.json"), cli.retest.sha
    assert seal["files"] == {p.name: sha(p) for p in out.iterdir() if p.is_file()}
    keys = ("step", "checkpoint_sha256", "dev_step_sha256")
    assert seal["models"] == {
        n: {k: x[k] for k in keys} | {"scores_sha256": sha(out / cli.retest.score_file(n))}
        for n, x in runs.items()
    }
    cli.check_score_seal(out)


@pytest.mark.parametrize(
    ("exam_uid", "where"),
    [(4, "dev"), (203, "cal_[ab]"), (11, "correlated_signal_attack_1"), (20, "reverse_light_on")],
)
def test_one_forbidden_window_in_any_set_stops_the_scoring(
    cli, tmp_path, monkeypatch, exam_uid, where
):
    """考卷的一窗混進模擬考、校準、或整段錄製，都不打分。以前只查得到模擬考的窗。"""
    monkeypatch.setattr(cli, "TRIAL", tmp_path)
    seen, _ = fake_scoring(cli, monkeypatch, tmp_path, np.array([exam_uid, 95]))
    with pytest.raises(SystemExit, match=f"{where}.*裡有期末考的考卷，1 窗"):
        cli.main(["score", "--out", str(tmp_path / "mock"), "--smoke"])
    assert seen == [] and not (tmp_path / "mock").exists()


def test_other_calibration_windows_stop_the_scoring(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "TRIAL", tmp_path)
    seen, _ = fake_scoring(cli, monkeypatch, tmp_path, np.arange(90, 95))
    for n, group in ((8, "b"), (6, "a")):  # 錄製檔不一樣、窗數不一樣
        path = tmp_path / "calibration.npz"
        np.savez(path, window_uid=CAL_UIDS[:n], recording_group=np.repeat(group, n))
        with pytest.raises(SystemExit, match="cal_a 跟它的窗編號對不起來"):
            cli.main(["score", "--out", str(tmp_path / "mock"), "--smoke"])
    assert seen == []


def test_other_weights_stop_before_any_score_is_saved(cli, tmp_path, monkeypatch):
    """其中一個存檔打不出訓練當時的開發集分數：全部不打分。"""
    monkeypatch.setattr(cli, "TRIAL", tmp_path)
    fake_scoring(cli, monkeypatch, tmp_path, np.arange(90, 95))
    path = cli.RUNS / OLD_LAST.removesuffix("@last") / "dev-step-12605.npz"
    z = arrays(path)
    np.savez(path, **z | {"head": z["head"] * 1.001})
    with pytest.raises(SystemExit) as stopped:
        cli.main(["score", "--out", str(tmp_path / "mock"), "--smoke"])
    assert OLD_LAST in str(stopped.value) and "step-12605.pt" in str(stopped.value)
    assert cli.run_name(LONG) not in str(stopped.value)
    assert not (tmp_path / "mock").exists()
    np.savez(path, **z | {"head": z["head"] * (1 + 1e-6)})  # 浮點誤差可以
    cli.main(["score", "--out", str(tmp_path / "mock"), "--smoke"])


def test_only_the_registered_sets_are_scored(cli):
    sets = dict.fromkeys(["cal_a", "cal_b", "dev", *(f"rec|{n}" for n in helper.CLEAN)])
    uids, exam_uids = {k: np.arange(5) for k in sets}, np.arange(9, 12)
    cli.refuse_exam_windows({}, sets, uids, exam_uids)
    exam = f"rec|{next(iter(G.CLEAN_COUNTS))}"
    for wrong in (sets | {exam: None}, sets | {"test": None}, {"dev": None}):
        with pytest.raises(SystemExit, match="要打分的窗不對"):
            cli.refuse_exam_windows({}, wrong, uids, exam_uids)
    with pytest.raises(SystemExit, match="要打分的窗不對"):
        cli.refuse_exam_windows({"test_uid": np.arange(3)}, sets, uids, exam_uids)
    for key in sets:
        with pytest.raises(SystemExit, match="沒有窗編號"):  # 說不出是哪幾窗，也不能打分
            cli.refuse_exam_windows({}, sets, uids | {key: np.array([])}, exam_uids)
        with pytest.raises(SystemExit, match="有期末考的考卷，1 窗"):
            cli.refuse_exam_windows({}, sets, uids | {key: np.array([3, 10])}, exam_uids)


# ---- 三個判定 ----


def model(tpr=0.5, classes=None, **more):
    """每一類都一樣的假成績；``classes`` 可以改某幾類誤報 1% 的偵測率。"""
    row = {"tpr_at_fpr1": tpr, "tpr_own": 0.6, "auroc": 0.9}
    per_class = {
        n: row | {"tpr_at_fpr1": (classes or {}).get(n, tpr)} for n in G.CLASSES10.values()
    }
    found = {"tpr10_at_fpr1": tpr, "tpr10_own": 0.6, "fpr_own": 0.02, "auroc10": 0.9}
    alarms = dict(zip(helper.CLEAN, (1, 2, 3, 4), strict=True))
    return found | {"per_class": per_class, "alarms": alarms} | more


def five(values):
    return {s: model(v) for s, v in enumerate(values)}


def for_families(values):
    """乙：每一類都用同一個值；別的類別故意填 0，看錯類別就會算錯。"""
    out = {}
    for f in FAMILIES:
        for s, v in enumerate(values):
            mine = {n: v for n in G.CLASSES10.values() if n.removeprefix("masq_") == f}
            out[f, s] = model(0.0, classes=mine)
    return out


HIGH, LOW = (0.80, 0.81, 0.82, 0.83, 0.84), (0.5,) * 5
MIXED = (0.1, 0.7, 0.7, 0.7, 0.7)  # 平均比 0.5 高，但有一次差很多


def said(cli, long=LOW, refill=LOW, cloud=LOW, full=LOW, none=LOW):
    new = {"S1-long": five(long), "S1+dense-refill": for_families(refill)}
    new["S1+dense-public"] = five(cloud)
    found = cli.verdicts(new, {"S1+dense": five(full), "S1": five(LOW)}, for_families(none))
    return {k: (v["side"], v["words"]) for k, v in found.items()}


def test_each_verdict_has_three_outcomes(cli):
    words, sides = cli.WORDS, cli.SIDES
    # 都一樣：三個都是「包含 0」
    assert said(cli) == {p: (sides[1], words[p][1]) for p in "甲乙丙"}
    # 甲：S1+dense − S1-long
    assert said(cli, full=HIGH)["甲"] == ("區間下限 > 0", "多練填空不能解釋這個進步")
    assert said(cli, long=HIGH)["甲"] == (
        "區間上限 < 0",
        "多練填空就夠，老師模型的分數沒有幫助",
    )
    assert said(cli, long=MIXED)["甲"][1] == "分不出來：不能把進步歸給老師模型的分數"
    # 乙：放回 − 完全沒放回
    assert said(cli, refill=HIGH)["乙"][1] == "放回少量無標籤資料以後，被藏那一類的偵測率變好"
    assert said(cli, none=HIGH)["乙"][1] == "放回以後反而變差"
    assert said(cli, refill=MIXED)["乙"][1] == "分不出來：沒有證據支持更新有用，寫成限制"
    # 丙：本地 − 只在雲端練
    assert said(cli, full=HIGH)["丙"][1] == "車上的資料讓偵測率變好"
    assert said(cli, cloud=HIGH)["丙"][1] == "只在雲端練比較好"
    assert said(cli, cloud=MIXED)["丙"][1] == "在 ROAD 這一台車上看不出差別（不是證明一樣好）"


def test_verdicts_compare_strictly_with_zero(cli):
    """下限只比 0 大一點點，寫成表格是 0.00，判定還是「> 0」：沒有任何容許誤差。"""
    ci = {"low": 1e-7, "high": 0.2, "mean": 0.1}
    tiny = float(np.nextafter(0, 1))
    for low in (1e-7, 1e-14, tiny):
        assert cli.decide("甲", ci | {"low": low})["side"] == "區間下限 > 0"
        assert cli.decide("甲", {"low": -0.2, "high": -low})["side"] == "區間上限 < 0"
        assert cli.decide("甲", {"low": -low, "high": low})["side"] == "區間包含 0"
    for edge in ({"low": 0.0}, {"low": -0.2, "high": 0.0}, {"low": 0.0, "high": 0.0}):
        assert cli.decide("甲", ci | edge)["side"] == "區間包含 0"


def test_an_interval_that_is_not_a_number_has_no_verdict(cli):
    nan, inf = float("nan"), float("inf")
    for low, high in ((nan, nan), (nan, 0.1), (0.1, nan), (0.1, inf), (-inf, 0.1), (0.2, 0.1)):
        with pytest.raises(SystemExit, match="沒辦法判定"):
            cli.decide("乙", {"low": low, "high": high})


def test_interval_and_family_average_by_hand(cli):
    """5 個差 0.30～0.34：平均 0.32，樣本標準差 √0.00025。注入和偽裝先平均，再平均 6 類。"""
    found = cli.verdicts(
        {
            "S1-long": five(LOW),
            "S1+dense-refill": for_families(LOW),
            "S1+dense-public": five(LOW),
        },
        {"S1+dense": five(HIGH), "S1": five(LOW)},
        for_families(LOW),
    )["甲"]["interval"]
    half = 2.776 * 0.00025**0.5 / 5**0.5
    assert (found["low"], found["high"]) == pytest.approx((0.32 - half, 0.32 + half))
    refill = for_families((0.6,) * 5)
    for s in range(5):  # 注入 1.0、偽裝 0.2 → 0.6；fuzzing 只有注入
        both = {"correlated_signal": 1.0, "masq_correlated_signal": 0.2}
        refill["correlated_signal", s] = model(0.0, classes=both)
        refill["fuzzing", s] = model(0.0, classes={"fuzzing": 0.9})
    six = cli.six_mean(cli.by_family(refill))
    assert six[0]["tpr_at_fpr1"] == pytest.approx((5 * 0.6 + 0.9) / 6)
    del refill["fuzzing", 4]
    with pytest.raises(SystemExit, match="6 類 × 5 個種子"):
        cli.by_family(refill)


def test_direction_of_every_other_comparison(cli):
    """另外列的差都是「前 減 後」。"""
    base = {"S1+dense": five((0.9,) * 5), "S1": five((0.4,) * 5)}
    new = {"S1-long": five((0.5,) * 5), "S1+dense-refill": for_families((0.7,) * 5)}
    new["S1+dense-public"] = {s: model(0.8, fpr_own=0.05) for s in range(5)}
    found = cli.details(new, base, for_families((0.2,) * 5))

    def mean(x, key="tpr10_at_fpr1"):
        return x["pairs"][key]["diff"]["mean"]

    assert mean(found["甲"]["S1+dense_minus_S1-long"]) == pytest.approx(0.4)
    assert mean(found["甲"]["S1-long_minus_S1"]) == pytest.approx(0.1)
    assert mean(found["丙"]["S1+dense_minus_public"]) == pytest.approx(0.1)
    assert mean(found["丙"]["S1+dense_minus_public"], "fpr_own") == pytest.approx(-0.03)
    assert mean(found["乙"]["refill_minus_held"], "tpr_at_fpr1") == pytest.approx(0.5)
    assert mean(found["乙"]["full_minus_refill"], "tpr_at_fpr1") == pytest.approx(0.2)
    one = found["乙"]["full_minus_refill"]["families"]["accelerator"]["tpr_at_fpr1"]
    assert one["first"] == [0.9] * 5 and one["second"] == [0.7] * 5
    assert found["乙"]["false_alarms_refill"]["合計"]["windows"] == 1508 * 30
    assert len(found["甲"]["S1-long_minus_S1"]["per_class"]) == 10
    assert found["乙"]["false_alarms_held"]["合計"]["windows"] == 1508 * 30


# ---- 報表從頭到尾 ----

SHAPES = {"S1-long": (3, 0), "S1+dense-refill": (6, 0), "S1+dense-public": (8, 0)}


def refill_info(cli, family):
    values = dict.fromkeys(cli.REFILL_FIELDS, "digest")
    return values | {"pack_refill_windows": cli.REFILL_WINDOWS[family], "pack_windows": PACK}


def write_folder(cli, folder, runs, scores, result):
    """``runs``：{名稱: 紀錄}；``scores``：{名稱: 分數}。"""
    (folder / "scores").mkdir(parents=True)
    clean = {f"clean|{n}|index": i for n, i in helper.INDEX.items()}
    np.savez(folder / "windows.npz", dev_label=helper.LABEL, **clean)
    saved = {}
    for run, z in scores:
        np.savez(folder / cli.retest.score_file(run), **z)
        saved[run] = cli.retest.sha(folder / cli.retest.score_file(run))
    write(folder / "scores.json", saved)
    write_result(folder, result | {"runs": runs})


def write_result(folder, doc):
    write(folder / "result.json", doc)
    write(folder / "plan.json", doc)


CHOSEN, LAST_STEP = {"S1": 9_669, "S1+dense": 11_709}, {"S1": 10_557, "S1+dense": 12_605}
PLACES = {"base": "base", "base_last": "last", "supp": "supp"}


def write_old_model(cli, folder, group, family, seed, scores):
    """一個舊模型的資料夾。``scores``：{步數: 分數檔的內容}，開發集的部分就是訓練時存的。"""
    config = {"group": group, "size": "M", "seed": seed, "held_family": family, "smoke": False}
    write(folder / "config.json", config | {"steps": LAST_STEP[group]})
    dev = {str(s): {"macro_auc": 0.9 if s == CHOSEN[group] else 0.8} for s in scores}
    metrics = {"development": dev, "selected_step": CHOSEN[group]}
    write(folder / "metrics.json", metrics | {"loss": [{"step": LAST_STEP[group]}]})
    for step, z in scores.items():
        write(folder / f"step-{step}.pt", f"{folder.name} {step}")
        mine = {k.removeprefix("dev|"): v for k, v in z.items() if k.startswith("dev|")}
        labels = {"labels": helper.LABEL, "fused": mine["fill"]}
        np.savez(folder / f"dev-step-{step}.npz", **labels, **mine)


def write_lock(cli, root):
    """2.3-22 的模型鎖定檔、2.3-23 的報表，和打分紀錄裡的雜湊：都從現在的檔案算。"""
    sha = cli.retest.sha
    lock = {"selected": {}, "reused": {}, "last": {}, "weights": {"models": {}}}
    rows = {k: {} for k in PLACES}
    for key, run, last, group, family, seed in cli.old_models():
        folder, step = root / "runs" / run, (LAST_STEP if last else CHOSEN)[group]
        row = {"group": group, "seed": seed, "held_family": family, "step": step}
        row |= {f"{k}_sha256": sha(folder / f"{k}.json") for k in ("config", "metrics")}
        row["checkpoint_sha256"] = sha(folder / f"step-{step}.pt")
        rows[key][run] = row
        name = f"{run}@last" if last else run
        place = "last" if last else "reused" if group == "S1" and seed < 3 else "selected"
        lock[place][name] = row | {"run": run, "selected_step": CHOSEN[group]}
        weight = {"run": run, "step": step}
        dev = folder / f"dev-step-{step}.npz"
        lock["weights"]["models"][name] = weight | (
            {"dev_step_sha256": sha(dev)} if dev.is_file() else {"note": "沒有 dev-step"}
        )
    for key, place in PLACES.items():
        doc = read(root / place / "result.json")
        runs = {n: x | rows[key].get(n, {}) for n, x in doc["runs"].items()}
        write_result(root / place, doc | {"runs": runs})
    lock["mock_exams"] = {
        f"mock-{k}": {"checkpoint": k, "result_sha256": sha(root / place / "result.json")}
        for k, place in (("selected", "base"), ("last", "last"))
    }
    write(root / "model-lock.json", lock)
    write_supp_report(cli, root)


def write_supp_report(cli, root):
    report = {
        f"{f}_sha256": {k: cli.retest.sha(root / k / name) for k in ("base", "supp")}
        for f, name in (("scores", "scores.json"), ("windows", "windows.npz"))
    }
    write(root / "supp-report.json", report)


@pytest.fixture(scope="module")
def world(cli, tmp_path_factory):
    """三個舊的分數資料夾和 40 個舊模型、這次的分數資料夾、兩份更早的紀錄。只讀。"""
    root, rng = tmp_path_factory.mktemp("folders"), np.random.default_rng(8)
    helper.write_scores(cli.mock, root / "base")
    helper.write_scores(cli.mock, root / "last", last=True)
    saved = read(root / "last/scores.json")
    for run in saved:  # 最後一步的分數要跟挑出來的不一樣
        path = root / "last" / cli.retest.score_file(run)
        np.savez(path, **{k: v + 0.1 * rng.normal(size=len(v)) for k, v in arrays(path).items()})
        saved[run] = cli.retest.sha(path)
    write(root / "last/scores.json", saved)
    runs = {run: cli.supp.identity(n) for n, run in cli.supp.all_runs().items()}
    held = {run for n, run in cli.supp.all_runs().items() if "held" in n}
    scores = ((run, helper.fake(rng, 3 if run in held else 6, 0)) for run in runs)
    write_folder(cli, root / "supp", runs, scores, {"smoke": False})
    models = {}
    for key, run, last, group, family, seed in cli.old_models():
        found = models.setdefault(run, ((group, family, seed), {}))[1]
        step = (LAST_STEP if last else CHOSEN)[group]
        found[step] = arrays(root / PLACES[key] / cli.retest.score_file(run))
        if family:  # 最後一步還沒打過分，但訓練當時存了開發集的分數
            found[LAST_STEP[group]] = helper.fake(rng, 3, 0)
    for run, (who, found) in models.items():
        write_old_model(cli, root / "runs" / run, *who, found)
    # 12/19 沿用分數的舊模型，有的當時就沒有留開發集的分數
    (root / "runs" / cli.mock.run_path("S1", 0) / f"dev-step-{CHOSEN['S1']}.npz").unlink()
    write_lock(cli, root)
    write_new_scores(cli, root, rng)
    old = {k: root / place for k, place in PLACES.items()}
    write(root / "reused.json", {"folders": cli.folder_hashes(old)})
    return root


def write_new_scores(cli, root, rng):
    """這次的 110 份分數、每個存檔訓練當時的開發集分數，和打完分的封存。"""
    runs, folder = {}, root / "scores"
    for name, (kind, family, _) in cli.names().items():
        for last in (False, True):
            info = cli.identity(name) | {"last": last, "step": 12_605 if last else 11_069}
            if kind == "S1+dense-refill":
                info["windows"] = refill_info(cli, family)
            if kind == "S1+dense-public":
                info["windows"] = {"fill_windows": 28_909, "fill_path": "x"}
            runs[cli.run_name(name, last)] = info | {"run": cli.run_name(name)}
    for name, (family, seed) in cli.held_last_names().items():
        runs[name] = {"group": "S1+dense", "held_family": family, "seed": seed}
        runs[name] |= {"last": True, "step": 12_605, "run": name.removesuffix("@last")}
    weights, scores = {}, {}
    shapes = SHAPES | {"S1+dense": (1, 0)}
    for run, info in runs.items():
        head = info["group"] != "S1-long"
        z = scores[run] = helper.fake(rng, *shapes[info["group"]], head=head)
        info |= {"checkpoint_sha256": f"checkpoint {run}"}
        info["dev_step_sha256"] = write_dev(cli, root / "runs", info, z)
        keys = ("step", "checkpoint_sha256", "dev_step_sha256")
        gaps = dict.fromkeys(cli.components(info["group"]), 1e-7)
        weights[run] = {k: info[k] for k in keys} | {"largest_gap": gaps}
    write_folder(cli, folder, runs, scores.items(), {"smoke": False})
    write(folder / "weights.json", {"tolerance": 1e-4, "models": weights})
    write(root / "seals/scores-scores.json", cli.describe_scores(folder))


def write_dev(cli, base, info, z):
    path = base / info["run"] / f"dev-step-{info['step']}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    mine = {k.removeprefix("dev|"): v for k, v in z.items() if k.startswith("dev|")}
    np.savez(path, labels=helper.LABEL, fused=mine["fill"], **mine)
    return cli.retest.sha(path)


def trust(cli, monkeypatch, root):
    """登記文件寫的 sha256，換成這份假資料的。"""
    monkeypatch.setattr(cli, "SUPP_REPORT_SHA", cli.retest.sha(root / "supp-report.json"))
    monkeypatch.setattr(cli, "MODEL_LOCK_SHA", cli.retest.sha(root / "model-lock.json"))


@pytest.fixture
def folders(cli, world, monkeypatch):
    trust(cli, monkeypatch, world)
    monkeypatch.setattr(cli, "RUNS", world / "runs")
    return world


def copy_world(root, to):
    """用硬連結複製，很快；要改的檔一定先刪掉再寫（``put``），才不會改到原本的。"""
    return Path(shutil.copytree(root, to, copy_function=os.link))


def put(path, value):
    path.unlink(missing_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    elif all(isinstance(v, np.ndarray) for v in value.values()):
        np.savez(path, **value)
    else:
        write(path, value)


# ---- 沿用的舊分數、舊模型 ----


def reused_args(root):
    folders = {k: root / place for k, place in PLACES.items()}
    more = {"supp_report": root / "supp-report.json", "model_lock": root / "model-lock.json"}
    return SimpleNamespace(**folders, **more)


def exchange_scores(cli, folder, a, b):
    """兩個模型的分數檔連同 ``scores.json`` 裡的雜湊一起對調：資料夾自己看不出來。"""
    one, two = (folder / cli.retest.score_file(x) for x in (a, b))
    first, second = one.read_bytes(), two.read_bytes()
    put(one, second)
    put(two, first)
    saved = read(folder / "scores.json")
    put(folder / "scores.json", saved | {a: saved[b], b: saved[a]})


def change_file(cli, folder, run, change):
    path = folder / cli.retest.score_file(run)
    put(path, change(arrays(path)))
    put(folder / "scores.json", read(folder / "scores.json") | {run: cli.retest.sha(path)})


def last_scores_as_selected(cli, root):
    """Codex 重現的第一種：挑出來的資料夾放最後一步的分數，``result.json`` 留原本的。"""
    shutil.rmtree(root / "base/scores")
    shutil.copytree(root / "last/scores", root / "base/scores", copy_function=os.link)
    put(root / "base/scores.json", read(root / "last/scores.json"))


def two_seeds(place, group="S1+dense"):
    def change(cli, root):
        runs = [cli.mock.run_path(group, s) for s in (1, 2)]
        exchange_scores(cli, root / place, *runs)

    return change


def two_held(cli, root):
    names = [f"student-final-20261231/runs/S1+dense-held-{f}-M-s0" for f in FAMILIES[:2]]
    exchange_scores(cli, root / "supp", *names)


def without_head(cli, root):
    def change(z):
        return {k: v for k, v in z.items() if k.endswith("fill")}

    change_file(cli, root / "last", cli.mock.run_path("S1+dense", 3), change)


def with_head(cli, root):
    def change(z):
        return z | {k.replace("fill", "head"): v for k, v in z.items()}

    change_file(cli, root / "last", cli.mock.run_path("S1", 3), change)


def edit_result(place, run_of, **changes):
    def change(cli, root):
        doc, run = read(root / place / "result.json"), run_of(cli)
        doc["runs"][run] = doc["runs"][run] | changes
        for f in ("result.json", "plan.json"):
            put(root / place / f, doc)

    return change


def only_plan(cli, root):
    put(root / "supp/plan.json", read(root / "supp/plan.json") | {"smoke": True})


def model_file(name, run_of, value=b"other"):
    def change(cli, root):
        path = root / "runs" / run_of(cli) / name
        if value is None:
            path.unlink()
        else:
            put(path, value)

    return change


def dense(cli):
    return cli.mock.run_path("S1+dense", 1)


def held(cli):
    return "student-final-20261231/runs/S1+dense-held-fuzzing-M-s4"


NOT_THIS = "不是這個模型打的"
# 名稱: (怎麼改, 停下來的時候要說是哪一個檔, 2.3-23 的報表也跟著改的時候要說什麼)
TAMPERED = {
    "最後一步的分數當成挑出來的": (
        last_scores_as_selected,
        r"base.scores\.json 跟 2.3-23 報表",
        NOT_THIS,
    ),
    "挑出來的，兩個種子對調": (two_seeds("base"), r"base.scores\.json 跟 2.3-23 報表", NOT_THIS),
    "最後一步，兩個種子對調": (two_seeds("last"), rf"S1\+dense-M-s1\.npz {NOT_THIS}", NOT_THIS),
    "S1 最後一步，兩個種子對調": (two_seeds("last", "S1"), rf"S1-M-s2\.npz {NOT_THIS}", NOT_THIS),
    "藏起一類的，兩類對調": (two_held, r"supp.scores\.json 跟 2.3-23 報表", NOT_THIS),
    "S1+dense 只有填空": (without_head, r"S1\+dense-M-s3\.npz（S1\+dense）.*少了.*head", "head"),
    "S1 多了分數頭": (with_head, r"S1-M-s3\.npz（S1）：多了.*head", "head"),
    "2.3-19 的打分紀錄換過": (
        edit_result("base", dense, seed=2),
        "base.result.json 不是 2.3-22 鎖定檔記的那一份",
        "seed 是 2，應該是 1",
    ),
    "2.3-23 的打分紀錄，步數不同": (
        edit_result("supp", held, step=12_605),
        "supp.result.json 的 .*fuzzing-M-s4：step 是 12605，應該是 11709",
        "step",
    ),
    "2.3-23 的打分紀錄，類別不同": (
        edit_result("supp", held, held_family="accelerator"),
        "藏起來的類別不對.*fuzzing-M-s4",
        "藏起來的類別不對",
    ),
    "plan.json 不一樣": (only_plan, "supp.plan.json 跟 result.json 不一樣", "plan.json"),
    "舊模型的設定檔換過": (model_file("config.json", dense, {"group": "C"}), "config.json", "C"),
    "舊模型的訓練紀錄不見": (model_file("metrics.json", held, None), "沒有 .*metrics.json", "沒有"),
    "舊模型的權重換過": (model_file("step-11709.pt", held), "fuzzing-M-s4.step-11709.pt", "鎖定"),
    "最後一步的權重換過": (model_file("step-12605.pt", dense), "S1.dense-M-s1.step-12605.pt", "鎖"),
    "開發集分數換過": (
        model_file("dev-step-12605.npz", dense),
        "dev-step-12605.npz 跟鎖定檔",
        "鎖",
    ),
    "開發集分數不見": (
        model_file("dev-step-11709.npz", held, None),
        "沒有 .*dev-step-11709",
        "沒有",
    ),
}


def test_reused_scores_and_models_agree(cli, folders, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RUNS", folders / "runs")
    found = cli.check_reused(reused_args(folders), cli.retest.sha)
    assert found["models"] == 50 and found["folders"] == read(folders / "reused.json")["folders"]
    assert found["no_dev_scores"] == [cli.mock.run_path("S1", 0)]  # 沒有得比的要寫出來
    assert "可以比的 1 個" in capsys.readouterr().out


@pytest.mark.parametrize("name", TAMPERED)
def test_old_scores_that_do_not_belong_stop(cli, folders, tmp_path, monkeypatch, name):
    change, first, second = TAMPERED[name]
    root = copy_world(folders, tmp_path / "copy")
    monkeypatch.setattr(cli, "RUNS", root / "runs")
    change(cli, root)
    with pytest.raises(SystemExit, match=first):
        cli.check_reused(reused_args(root), cli.retest.sha)
    # 就算 2.3-23 的報表也是照改過的檔寫的，還有第二道
    (root / "supp-report.json").unlink()
    write_supp_report(cli, root)
    trust(cli, monkeypatch, root)
    with pytest.raises(SystemExit, match=second):
        cli.check_reused(reused_args(root), cli.retest.sha)


def test_the_records_themselves_must_be_the_registered_ones(cli, folders, tmp_path, monkeypatch):
    root = copy_world(folders, tmp_path / "copy")
    monkeypatch.setattr(cli, "RUNS", root / "runs")
    for file in ("supp-report.json", "model-lock.json"):
        good = (root / file).read_bytes()
        put(root / file, good + b" ")
        with pytest.raises(SystemExit, match=f"{file} 的 sha256 不是登記文件寫的"):
            cli.check_reused(reused_args(root), cli.retest.sha)
        (root / file).unlink()
        with pytest.raises(SystemExit, match=f"找不到 .*{file}"):
            cli.check_reused(reused_args(root), cli.retest.sha)
        put(root / file, good)


def test_who_an_old_model_is_comes_from_its_own_files(cli, folders, tmp_path):
    """雜湊都對，內容不是登記的那一個：組別、種子、藏起來的類別、挑中的步數、最後一步。"""
    folder = tmp_path / "S1+dense-M-s1"
    shutil.copytree(folders / "runs" / dense(cli), folder)
    config, metrics = (read(folder / f"{k}.json") for k in ("config", "metrics"))

    def check(selected=11_709, **changes):
        write(folder / "config.json", config | {k: v for k, v in changes.items() if k in config})
        write(folder / "metrics.json", metrics | {k: v for k, v in changes.items() if k in metrics})
        row = {f"{k}_sha256": cli.retest.sha(folder / f"{k}.json") for k in ("config", "metrics")}
        row["selected_step"] = selected
        return cli.check_trained(folder, "S1+dense", None, 1, row, cli.retest.sha)

    assert check() == []
    for key, value in (
        ("group", "main-dense"),
        ("seed", 2),
        ("held_family", "fuzzing"),
        ("steps", 10_557),
        ("smoke", True),
        ("size", "S"),
    ):
        found = check(**{key: value})
        assert len(found) == 1 and f"{key} 是 {value}" in found[0]
    assert "selected_step 是 12605，應該是 11709" in check(selected_step=12_605)[0]
    assert "鎖定檔挑中的步數 是 12605" in check(12_605)[0]
    assert "最後一筆損失的步數 是 12600" in check(loss=[{"step": 12_600}])[0]


def test_the_30_last_checkpoints_are_planned(cli, folders, tmp_path, monkeypatch):
    """乙「完全沒放回」的最後一步：設定、訓練紀錄、挑中的權重要等於鎖定檔記的。"""
    lock, sha = read(folders / "model-lock.json"), cli.retest.sha
    plan = cli.plan_held_last(folders / "runs", lock, sha)
    assert list(plan) == [
        f"student-final-20261231/runs/{n}@last" for n in cli.held_names().values()
    ]
    assert len(plan) == 30 and len(cli.plan_held_last(folders / "runs", lock, sha, True)) == 1
    info = plan[f"{held(cli)}@last"]
    assert (info["run"], info["step"], info["last"]) == (held(cli), 12_605, True)
    assert (info["group"], info["held_family"], info["seed"]) == ("S1+dense", "fuzzing", 4)
    path = folders / "runs" / held(cli)
    assert info["checkpoint_sha256"] == sha(path / "step-12605.pt")
    assert info["dev_step_sha256"] == sha(path / "dev-step-12605.npz")
    for i, (file, value) in enumerate(
        (
            ("config.json", {"group": "C"}),
            ("metrics.json", {"development": {"1": {"macro_auc": 0}}, "selected_step": 1}),
            ("step-11709.pt", b"x"),
            ("dev-step-11709.npz", b"x"),
            ("step-12605.pt", None),
            ("dev-step-12605.npz", None),
        )
    ):
        root = copy_world(folders / "runs", tmp_path / str(i))
        if file == "metrics.json":
            value |= {"loss": [{"step": 12_605}]}
        path = root / held(cli) / file
        path.unlink() if value is None else put(path, value)
        with pytest.raises(SystemExit, match=f"fuzzing-M-s4.{file}"):
            cli.plan_held_last(root, lock, sha)


# ---- 報表從頭到尾 ----


def report_args(root, out, **changes):
    paths = {"scores": root / "scores", "base": root / "base", "base-last": root / "last"}
    paths |= {"supp": root / "supp", "reused": root / "reused.json", "out": out}
    paths |= {"supp-report": root / "supp-report.json", "model-lock": root / "model-lock.json"}
    return ["report", *(x for k, v in (paths | changes).items() for x in (f"--{k}", str(v)))]


def test_report_end_to_end(cli, folders, tmp_path):
    out = tmp_path / "report"
    cli.main(report_args(folders, out))
    result, text = read(out / "result.json"), (out / "README.md").read_text(encoding="utf-8")
    base = cli.mock.by_group(*cli.mock.load_scores(folders / "base"))
    models, _, held_last = cli.load_scores(folders / "scores")
    key = "tpr10_at_fpr1"
    main = result["挑出來的存檔"]["甲"]["S1+dense_minus_S1-long"]["pairs"][key]
    assert main["first"] == [base["S1+dense"][s][key] for s in range(5)]
    assert main["second"] == [models[f"S1-long-M-s{s}", False][key] for s in range(5)]
    assert result["判定"]["甲"]["interval"] == main["diff"]
    last = result["最後一步"]["丙"]["S1+dense_minus_public"]["pairs"][key]
    assert last["second"] == [models[f"S1+dense-public-M-s{s}", True][key] for s in range(5)]
    held = cli.supp.load_scores(folders / "supp")[0]
    two = result["挑出來的存檔"]["乙"]["refill_minus_held"]
    one = two["families"]["accelerator"]["tpr_at_fpr1"]
    want = [held[f"S1+dense-held-accelerator-M-s{s}"] for s in range(5)]
    assert one["second"] == [m["per_class"]["accelerator"]["tpr_at_fpr1"] for m in want]
    assert result["判定"]["乙"]["interval"] == two["pairs"]["tpr_at_fpr1"]["diff"]
    assert result["判定"]["乙"]["side"] == "區間下限 > 0"
    # 最後一步也有「放回 − 完全沒放回」，只列、不判
    two = result["最後一步"]["乙"]["refill_minus_held"]["families"]["accelerator"]["tpr_at_fpr1"]
    want = [held_last["accelerator", s] for s in range(5)]
    assert two["second"] == [cli.family_numbers(m, "accelerator")["tpr_at_fpr1"] for m in want]
    want = [models[f"S1+dense-refill-accelerator-M-s{s}", True] for s in range(5)]
    assert two["first"] == [cli.family_numbers(m, "accelerator")["tpr_at_fpr1"] for m in want]
    assert np.mean(two["first"]) > np.mean(two["second"]) and len(result["判定"]) == 3
    assert "放回 − 完全沒放回（只列，不判）" in text and "沒有存" not in text
    assert result["records_sha256"]["model_lock"] == cli.MODEL_LOCK_SHA
    seal = cli.retest.sha(folders / "seals/scores-scores.json")
    assert result["records_sha256"]["score_seal"] == seal
    assert len(result["models"]) == 40 and len(result["reused_models"]) == 80
    assert {f: x["pack_refill_windows"] for f, x in result["放回"].items()} == cli.REFILL_WINDOWS
    assert result["步數"]["S1-long"] == {str(s): 11_069 for s in range(5)}
    assert result["script_sha256"] == cli.retest.sha(SCRIPTS / "student_followup.py")
    for part, x in result["判定"].items():
        assert f"## {part}、" in text and x["words"] in text
    for words in (
        "不挑存檔（最後一步）",
        "28,909",
        "| `max_speedometer` | 141 |",
        "AUROC",
    ):
        assert words in text
    with pytest.raises(SystemExit, match="已經存在"):
        cli.main(report_args(folders, out))


def test_everything_is_checked_before_the_queue_starts(cli, folders, tmp_path, monkeypatch):
    """不給 --name：舊分數、舊模型、40 次的輸入都查過，才寫 reused.json；報表就認這一份。"""
    described, calibration = [], []
    found = {"files": {"calibration": {"sha256": "c"}}}
    monkeypatch.setattr(cli, "describe_inputs", lambda n, *_: described.append(n) or found)
    monkeypatch.setattr(cli.tables_cli, "check_calibration", calibration.append)
    monkeypatch.setattr(cli, "RUNS", folders / "runs")
    paths = {"base": folders / "base", "base-last": folders / "last", "supp": folders / "supp"}
    paths |= {"supp-report": folders / "supp-report.json"}
    paths |= {"model-lock": folders / "model-lock.json"}
    args = ["inputs", *(x for k, v in paths.items() for x in (f"--{k}", str(v)))]
    cli.main([*args, "--to", str(tmp_path)])
    assert described == list(cli.names()) and calibration == ["c"] * 40
    assert read(tmp_path / "reused.json")["folders"] == read(folders / "reused.json")["folders"]
    # 只有舊分數最後一步的那一份放錯，也停
    wrong = [str(folders / "base") if x == str(folders / "last") else x for x in args]
    with pytest.raises(SystemExit, match="不是這一種打分"):
        cli.main([*wrong, "--to", str(tmp_path / "other")])
    # 一次訓練的輸入不對：不寫
    monkeypatch.setattr(cli, "describe_inputs", lambda *_: {}["window_uid_sha256"])
    with pytest.raises(SystemExit, match="缺欄位"):
        cli.main([*args, "--to", str(tmp_path / "other")])
    assert not (tmp_path / "other").exists()


def test_report_stops_when_the_old_scores_changed(cli, folders, tmp_path):
    reused = read(folders / "reused.json")
    reused["folders"]["supp"]["scores.json"] = "other"
    write(tmp_path / "reused.json", reused)
    with pytest.raises(SystemExit, match="跟開跑前記下的不一樣"):
        cli.main(report_args(folders, tmp_path / "out", reused=tmp_path / "reused.json"))
    # 最後一步和挑出來的放反
    swapped = {"base": folders / "last", "base-last": folders / "base"}
    old = {"base": folders / "last", "base_last": folders / "base", "supp": folders / "supp"}
    write(tmp_path / "swapped.json", {"folders": cli.folder_hashes(old)})
    with pytest.raises(SystemExit, match="不是 2.3-22 鎖定檔記的那一份打分紀錄（selected）"):
        args = swapped | {"reused": tmp_path / "swapped.json"}
        cli.main(report_args(folders, tmp_path / "out", **args))
    assert not (tmp_path / "out").exists()


def test_new_scores_are_checked(cli, folders, tmp_path):
    folder = tmp_path / "scores"
    folder.mkdir()
    for f in ("windows.npz", "scores.json", "weights.json"):
        shutil.copyfile(folders / "scores" / f, folder / f)
    good = read(folders / "scores/result.json")
    run = cli.run_name(HELD)
    wrong_family = good["runs"] | {run: good["runs"][run] | {"held_family": "accelerator"}}
    fewer = {k: v for k, v in good["runs"].items() if k != run}
    for doc, word in (
        (good | {"smoke": True}, "正式打分"),
        (good | {"runs": fewer}, "正式打分"),
        (good, "少了"),  # 沒有分數檔
    ):
        write(folder / "result.json", doc)
        with pytest.raises(SystemExit, match=word):
            cli.load_scores(folder)
    write(folder / "result.json", good | {"runs": wrong_family})
    shutil.copytree(folders / "scores/scores", folder / "scores")
    with pytest.raises(SystemExit, match="不是登記的那一個"):
        cli.load_scores(folder)
    write(folder / "result.json", good)
    path = folder / cli.retest.score_file(run)
    whole = arrays(path)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="跟打分時記下的不一樣"):
        cli.load_scores(folder)
    # 少了分數頭：算得出數字，但不是這個模型的分數
    np.savez(path, **{k: v for k, v in whole.items() if k.endswith("fill")})
    saved = read(folder / "scores.json")
    write(folder / "scores.json", saved | {run: cli.retest.sha(path)})
    with pytest.raises(SystemExit, match="少了 .*head"):
        cli.load_scores(folder)
    # 打分以前的權重核對：缺一個、差太多、不是這個存檔、少一種分數
    np.savez(path, **whole)
    write(folder / "scores.json", saved | {run: cli.retest.sha(path)})
    cli.load_scores(folder)
    doc = read(folder / "weights.json")
    row = doc["models"][run]
    for change in (
        None,
        {"largest_gap": {"fill": 0.0, "head": 2e-4}},
        {"largest_gap": {"fill": 0.0}},
        {"checkpoint_sha256": "other"},
    ):
        models = {k: v for k, v in doc["models"].items() if k != run}
        models |= {run: row | change} if change else {}
        write(folder / "weights.json", doc | {"models": models})
        with pytest.raises(SystemExit, match="權重核對跟打分的模型不一樣.*refill-fuzzing-M-s1"):
            cli.load_scores(folder)


# ---- 新的分數檔跟存檔綁在一起 ----


def swap_steps(cli, root):
    """Codex 重現的那一種：``S1-long`` 五個種子，挑中的和最後一步的分數檔全部對調。"""
    for s in range(5):
        name = f"S1-long-M-s{s}"
        exchange_scores(cli, root / "scores", cli.run_name(name), cli.run_name(name, True))


def swap_new(a, b):
    return lambda cli, root: exchange_scores(
        cli, root / "scores", *(cli.run_name(n) for n in (a, b))
    )


def swap_parts(cli, root):
    """甲和丙對調：甲只有填空，丙兩種都有。"""
    swap_new("S1-long-M-s0", "S1+dense-public-M-s0")(cli, root)


def swap_held(cli, root):
    old = list(cli.held_last_names())[:2]
    exchange_scores(cli, root / "scores", *old)


# 名稱: (怎麼換, 連封存也照換過的檔重寫的時候，要說是哪一個檔)
SWAPPED = {
    "挑中的和最後一步對調": (swap_steps, r"S1-long-M-s0\.npz 不是這個存檔打的"),
    "甲的兩個種子對調": (
        swap_new("S1-long-M-s0", "S1-long-M-s1"),
        r"S1-long-M-s1\.npz 不是這個存檔打的",
    ),
    "丙的兩個種子對調": (
        swap_new("S1+dense-public-M-s3", "S1+dense-public-M-s4"),
        r"S1\+dense-public-M-s4\.npz 不是這個存檔打的",
    ),
    "甲和丙對調": (swap_parts, r"S1-long-M-s0\.npz 不是這個存檔打的：分數的種類不對"),
    "沒放回的兩類對調": (swap_held, r"M-s0@last\.npz 不是這個存檔打的"),
}


def stops(cli, root, out, word):
    with pytest.raises(SystemExit, match=word):
        cli.main(report_args(root, out))
    assert not out.exists()


@pytest.mark.parametrize("name", SWAPPED)
def test_exchanged_new_scores_stop_the_report(cli, folders, tmp_path, monkeypatch, name):
    """分數檔連同 ``scores.json`` 的雜湊一起對調。以前照樣出報表，甲的判定整個翻過來。"""
    change, second = SWAPPED[name]
    root, out = copy_world(folders, tmp_path / "copy"), tmp_path / "out"
    monkeypatch.setattr(cli, "RUNS", root / "runs")
    change(cli, root)
    stops(cli, root, out, r"scores\.json 跟 .*scores-scores\.json 封存的不一樣")
    put(root / "seals/scores-scores.json", cli.describe_scores(root / "scores"))  # 第二道
    stops(cli, root, out, second)


def test_the_score_seal_is_needed_and_must_fit(cli, folders, tmp_path, monkeypatch):
    root, out = copy_world(folders, tmp_path / "copy"), tmp_path / "out"
    monkeypatch.setattr(cli, "RUNS", root / "runs")
    seal = root / "seals/scores-scores.json"
    good = read(seal)
    seal.unlink()
    stops(cli, root, out, r"沒有 .*scores-scores\.json（打完分當場的封存）")
    # 另一批的：少一個存檔、換了權重、空的、壞的
    run = cli.run_name(LONG)
    less = {k: v for k, v in good["models"].items() if k != run}
    other = less | {run: good["models"][run] | {"checkpoint_sha256": "other"}}
    for models in (less, other, {}):
        put(seal, good | {"models": models})
        stops(cli, root, out, r"S1-long-M-s2\.npz 跟 .* 封存的不一樣|還有 \d+ 個問題")
    # 整份都是別的資料夾的
    files = {k: "0" * 64 for k in good["files"]}
    models = {k: x | {"scores_sha256": "0" * 64} for k, x in good["models"].items()}
    put(seal, {"files": files, "models": models})
    stops(cli, root, out, r"plan\.json 跟 .* 封存的不一樣")
    for broken in (b"{}", b"[]", b"x"):
        put(seal, broken)
        stops(cli, root, out, "讀不到或缺欄位")
    put(seal, good)
    # 封存以後只改一個檔。分數檔只動校準窗的部分：跟開發集分數比看不出來，靠封存
    path = root / "scores" / cli.retest.score_file(run)
    before, z = path.read_bytes(), arrays(path)
    put(path, z | {"cal_a|fill": z["cal_a|fill"] + 1})
    stops(cli, root, out, r"S1-long-M-s2\.npz 跟 .* 封存的不一樣")
    put(path, before)
    for file in ("plan.json", "result.json", "weights.json", "scores.json"):
        before = (root / "scores" / file).read_bytes()
        put(root / "scores" / file, before + b" ")
        stops(cli, root, out, rf"{file} 跟 .* 封存的不一樣")
        put(root / "scores" / file, before)
    cli.main(report_args(root, out))


OTHER_ROWS = {
    "兩個種子": (("S1-long-M-s0", False), ("S1-long-M-s1", False), "M-s0"),
    "挑中的和最後一步": (("S1-long-M-s0", False), ("S1-long-M-s0", True), "M-s0@last"),
}


@pytest.mark.parametrize("name", OTHER_ROWS)
def test_the_rows_must_name_their_own_model(cli, folders, tmp_path, monkeypatch, name):
    """連打分紀錄裡「是哪個模型資料夾、第幾步」和封存也一起換：名字跟內容對不上，要停。"""
    a, b, word = OTHER_ROWS[name]
    root, out = copy_world(folders, tmp_path / "copy"), tmp_path / "out"
    monkeypatch.setattr(cli, "RUNS", root / "runs")
    a, b = cli.run_name(*a), cli.run_name(*b)
    folder, keys = root / "scores", ("run", *cli.SCORE_KEYS)
    exchange_scores(cli, folder, a, b)
    doc, weights = read(folder / "result.json"), read(folder / "weights.json")
    for rows in (doc["runs"], weights["models"]):
        mine, other = rows[a], rows[b]
        rows[a] = mine | {k: other[k] for k in keys if k in other}
        rows[b] = other | {k: mine[k] for k in keys if k in mine}
    for file, content in (("result", doc), ("plan", doc), ("weights", weights)):
        put(folder / f"{file}.json", content)
    put(root / "seals/scores-scores.json", cli.describe_scores(folder))
    stops(cli, root, out, f"S1-long-{word} 不是登記的那一個")


def test_changed_development_scores_stop_the_report(cli, folders, tmp_path, monkeypatch):
    """訓練當時的 ``dev-step`` 檔，也要是打分時的那一個。"""
    root, out = copy_world(folders, tmp_path / "copy"), tmp_path / "out"
    monkeypatch.setattr(cli, "RUNS", root / "runs")
    path = root / "runs" / cli.run_name(CLOUD) / "dev-step-11069.npz"
    put(path, path.read_bytes() + b" ")
    stops(cli, root, out, r"public-M-s3.dev-step-11069\.npz 跟打分時記下的不一樣")
    path.unlink()
    stops(cli, root, out, r"沒有 .*public-M-s3.dev-step-11069\.npz")


def test_an_existing_score_seal_is_not_overwritten(cli, folders, tmp_path, monkeypatch):
    """同一個資料夾名重打一次：封存要一樣，不一樣就停，原本的不動。"""
    monkeypatch.setattr(cli, "TRIAL", tmp_path)
    fake_scoring(cli, monkeypatch, tmp_path, np.arange(90, 95))
    args = ["score", "--out", str(tmp_path / "mock"), "--smoke"]
    cli.main(args)
    seal = tmp_path / "seals/scores-mock.json"
    good = seal.read_bytes()
    shutil.rmtree(tmp_path / "mock")
    cli.main(args)
    assert seal.read_bytes() == good
    shutil.rmtree(tmp_path / "mock")
    write(seal, read(seal) | {"models": {}})
    other = seal.read_bytes()
    with pytest.raises(SystemExit, match="記下的跟現在的不一樣"):
        cli.main(args)
    assert seal.read_bytes() == other


def test_scoring_that_stopped_before_the_seal_can_be_finished(cli, tmp_path, monkeypatch):
    """110 份都打完、還沒封存就斷電：拿掉 ``result.json`` 再跑一次，不用重打就會補上封存。"""
    monkeypatch.setattr(cli, "TRIAL", tmp_path)
    fake_scoring(cli, monkeypatch, tmp_path, np.arange(90, 95))
    args = ["score", "--out", str(tmp_path / "mock"), "--smoke"]
    cli.main(args)
    seal = tmp_path / "seals/scores-mock.json"
    good = seal.read_bytes()
    times = {p: p.stat().st_mtime_ns for p in (tmp_path / "mock/scores").iterdir()}
    seal.unlink()
    with pytest.raises(SystemExit, match="已經考完了"):
        cli.main(args)
    (tmp_path / "mock/result.json").unlink()
    cli.main(args)
    assert seal.read_bytes() == good and times
    assert all(p.stat().st_mtime_ns == t for p, t in times.items())


def test_scores_exchanged_while_scoring_are_not_sealed(cli, tmp_path, monkeypatch):
    """打到一半中斷，已經打好的兩份連同雜湊被對調，再接著打：不封存。"""
    monkeypatch.setattr(cli, "TRIAL", tmp_path)
    fake_scoring(cli, monkeypatch, tmp_path, np.arange(90, 95))
    out, original = tmp_path / "mock", cli.retest.score_all

    def interrupted(folder, *args):
        original(folder, *args)
        exchange_scores(cli, folder, cli.run_name(LONG), cli.run_name(LONG, True))

    monkeypatch.setattr(cli.retest, "score_all", interrupted)
    with pytest.raises(SystemExit, match="不是這個存檔打的"):
        cli.main(["score", "--out", str(out), "--smoke"])
    assert not (tmp_path / "seals").exists()


@pytest.mark.parametrize("file", ["step-12605.pt", "dev-step-12605.npz"])
def test_known_hashes_are_kept_when_the_last_step_was_chosen(cli, folders, tmp_path, file):
    """乙的舊模型挑中的剛好是第 12,605 步：鎖定檔記的雜湊要比，不能當成不知道。"""
    root, sha = copy_world(folders / "runs", tmp_path / "copy"), cli.retest.sha
    lock, run = read(folders / "model-lock.json"), held(cli)
    folder = root / run
    metrics = read(folder / "metrics.json")
    metrics["development"]["12605"]["macro_auc"] = 0.95
    put(folder / "metrics.json", metrics | {"selected_step": 12_605})
    lock["selected"][run] |= {
        "step": 12_605,
        "selected_step": 12_605,
        "metrics_sha256": sha(folder / "metrics.json"),
        "checkpoint_sha256": sha(folder / "step-12605.pt"),
    }
    lock["weights"]["models"][run]["dev_step_sha256"] = sha(folder / "dev-step-12605.npz")
    assert cli.plan_held_last(root, lock, sha)[f"{run}@last"]["step"] == 12_605
    put(folder / file, (folder / file).read_bytes() + b" ")
    with pytest.raises(SystemExit, match=f"fuzzing-M-s4.{file} 跟鎖定檔記的不一樣"):
        cli.plan_held_last(root, lock, sha)


# ---- 跟訓練時用的那一版比 ----

FROZEN = Path(__file__).parent / "frozen_2_3_24/student_followup.py"
FROZEN_SHA = "316e73ede7c04eddd907d71d1e4a4a541cff37cee1df7701fd1ca455982bb317"
# 第三輪改過、加上的；其他的每一個函式、常數都要跟訓練時用的那一版一模一樣
CHANGED = {"plan_held_last", "score", "check_weight_record", "load_scores", "report"}
ADDED = {"SCORE_FILES", "SCORE_KEYS", "score_seal_path", "describe_scores"}
ADDED |= {"check_score_seal", "check_new_scores"}


@pytest.fixture(scope="module")
def trained_with(cli):
    """40 次訓練開跑時用的 ``student_followup.py``，原封不動。"""
    text = FROZEN.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == FROZEN_SHA
    spec = importlib.util.spec_from_file_location("student_followup_trained_with", FROZEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def statements(path):
    """{名稱: 內容}：檔案最外層的每一個函式、類別、常數；註解和排版不算。"""
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = ast.unparse(node.targets[0])
        out[name or ast.unparse(node)] = ast.dump(node)
    return out


def test_only_scoring_and_the_report_were_changed():
    old, new = statements(FROZEN), statements(SCRIPTS / "student_followup.py")
    assert set(new) - set(old) == ADDED and not set(old) - set(new)
    assert {k for k in old if old[k] != new[k]} == CHANGED
    fixed = {"names", "train_line", "jobs", "make_public", "public", "describe_inputs", "inputs"}
    fixed |= {"describe_seal", "seal", "check_seal", "expected", "write_once", "check_model"}
    assert fixed <= set(old) and not fixed & CHANGED


def test_the_training_part_gives_the_same_output(cli, trained_with, host, tmp_path, capsys):
    old, texts = trained_with, []
    assert list(cli.names().items()) == list(old.names().items())
    for module in (old, cli):
        for args in (["jobs"], ["jobs", "--smoke"]):
            module.main(args)
        texts.append(capsys.readouterr().out)
    assert texts[0] == texts[1] and texts[0].count("\n") == 43
    for name in cli.names():
        found = [json.dumps(m.describe_inputs(name, host)) for m in (old, cli)]
        assert found[0] == found[1], name  # 內容、欄位順序都一樣
        found = [m.expected(name, host, m.describe_inputs(name, host)) for m in (old, cli)]
        assert json.dumps(found[0]) == json.dumps(found[1]), name
    for name in KINDS:
        found = [json.dumps(m.describe_seal(name, host / m.ROOT)) for m in (old, cli)]
        assert found[0] == found[1], name
    for name, module in (("old", old), ("new", cli)):
        module.make_public(FakeRoad(), host, tmp_path / name, "a" * 40)
    for file in ("windows.npz", "manifest.json"):
        assert (tmp_path / "old" / file).read_bytes() == (tmp_path / "new" / file).read_bytes()


def test_records_of_the_training_version_are_accepted(
    cli, trained_with, base, tmp_path, monkeypatch, capsys
):
    """上一版寫的 ``inputs/*.json``、``seals/*.json``，新版打分前的核對要通過。"""
    old, home = trained_with, base / cli.ROOT
    for name in KINDS:
        for place in ("inputs", "seals"):
            (home / place / f"{name}.json").unlink()
        old.write_once(home / "inputs" / f"{name}.json", old.describe_inputs(name, base))
        old.write_once(home / "seals" / f"{name}.json", old.describe_seal(name, home))
    first = {n: cli.names()[n] for n in KINDS}
    monkeypatch.setattr(cli, "names", lambda: first)
    monkeypatch.setattr(old, "names", lambda: first)
    assert cli.plan_models(base) == old.plan_models(base) and len(cli.plan_models(base)) == 6
    # 指令也一樣：上一版封存過的，新版再封存一次是「一樣」
    for module in (old, cli):
        monkeypatch.setattr(module, "TRIAL", home)
    capsys.readouterr()
    cli.main(["seal", "--name", LONG, "--smoke"])
    assert "跟上次記的一樣" in capsys.readouterr().out


def test_the_report_has_the_same_numbers_as_before(
    cli, trained_with, folders, tmp_path, monkeypatch
):
    """正常的分數：新版的報表跟上一版比，只多了封存的 sha256。"""
    trust(trained_with, monkeypatch, folders)
    for name, module in (("old", trained_with), ("new", cli)):
        module.main(report_args(folders, tmp_path / name))
    old, new = (read(tmp_path / x / "result.json") for x in ("old", "new"))
    assert set(new["records_sha256"]) - set(old["records_sha256"]) == {"score_seal"}
    assert old["判定"] == new["判定"] and set(new["判定"]) == {"甲", "乙", "丙"}
    for doc in (old, new):
        doc["records_sha256"].pop("score_seal", None)
        del doc["script_sha256"]
    assert old == new
    texts = [(tmp_path / x / "README.md").read_text(encoding="utf-8") for x in ("old", "new")]
    assert texts[0] == texts[1]


def test_refilled_windows_must_agree_over_seeds(cli):
    infos = {
        n: {"windows": refill_info(cli, f)}
        for n, (kind, f, _) in cli.names().items()
        if kind == "S1+dense-refill"
    }
    assert {f: x["pack_refill_windows"] for f, x in cli.refill_counts(infos).items()} == (
        cli.REFILL_WINDOWS
    )
    infos[HELD] = {"windows": refill_info(cli, "fuzzing") | {"pack_refill_uid_sha256": "other"}}
    with pytest.raises(SystemExit, match="5 個種子放回的窗不一樣"):
        cli.refill_counts(infos)


# ---- 丁 ----


def test_alarm_after_several_windows_by_hand(cli):
    over = [1, 1, 0, 1, 1, 1, 0, 0, 1]
    assert cli.on_alarm(over, 1).astype(int).tolist() == over
    assert cli.on_alarm(over, 2).astype(int).tolist() == [0, 1, 0, 0, 1, 1, 0, 0, 0]
    assert cli.on_alarm(over, 3).astype(int).tolist() == [0, 0, 0, 0, 0, 1, 0, 0, 0]
    assert [cli.alarm_times(cli.on_alarm(over, n)) for n in (1, 2, 3)] == [3, 2, 1]
    assert cli.alarm_times([0, 0]) == 0 and cli.on_alarm([1], 3).tolist() == [False]


def test_correlations_by_hand(cli):
    found = cli.correlations([1, 2, 3, 4], [1, 4, 9, 16])
    assert found["spearman"] == pytest.approx(1) and found["pearson"] == pytest.approx(0.9843740)
    assert cli.ranks(np.array([5, 1, 5, 9])).tolist() == [2.5, 1, 2.5, 4]  # 同分用平均名次
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 9, 200), rng.integers(0, 9, 200)
    assert cli.correlations(a, b)["spearman"] == pytest.approx(stats.spearmanr(a, b)[0])


def one_place(cli, **paths):
    return cli.Files(SimpleNamespace(**paths))


def test_pack_scores_by_hand(cli, tmp_path):
    """100 窗，分數 0～99：最高 5% 是 5 窗、17.6% 是 18 窗。攻擊是最高的 10 窗。"""
    uids, family = np.arange(100), np.repeat(["normal", "accelerator", "fuzzing"], [90, 4, 6])
    np.savez(tmp_path / "fm_scores.npz", window_uid=uids, score_top5=uids * 1.0, teacher_seen=uids)
    labels = {"window_uid": uids, "is_attack": uids >= 90, "family": family}
    np.savez(tmp_path / "labels.npz", **labels, recording_group=family)
    known = {f: cli.retest.sha(tmp_path / f) for f in ("fm_scores.npz", "labels.npz")}
    record = tmp_path / "record.json"
    write(record, {"source_pack_sha256": known})
    files = one_place(cli, pack=tmp_path, pack_record=record)
    found = cli.pack_scores(files)
    assert files.sha256 == {
        str(p): cli.retest.sha(p) for p in (record, *(tmp_path / f for f in known))
    }
    assert (
        found["scores"]["正常窗"]["median"] == 44.5 and found["scores"]["攻擊窗"]["windows"] == 10
    )
    assert found["scores"]["`fuzzing`"]["p90"] == pytest.approx(98.5)
    five_, more = found["tops"]["5%"], found["tops"]["17.6%"]
    assert (five_["windows"], five_["attack_share"]) == (5, 1.0)
    assert five_["inside"] == {"正常窗": 0, "攻擊窗": 5, "`accelerator`": 0, "`fuzzing`": 5}
    assert (more["windows"], more["attack_share"]) == (18, pytest.approx(10 / 18))
    write(record, {"source_pack_sha256": known | {"labels.npz": "other"}})
    with pytest.raises(SystemExit, match="labels.npz"):
        cli.pack_scores(one_place(cli, pack=tmp_path, pack_record=record))
    (tmp_path / "labels.npz").unlink()
    files = one_place(cli, pack=tmp_path, pack_record=record)
    assert cli.attempt(cli.pack_scores, files) == {"沒有存": str(tmp_path / "labels.npz")}


def test_tiles_are_those_of_the_teacher_program(cli, tmp_path):
    (tmp_path / "capture-nll").mkdir()
    n = 128 * 3 + 40
    nll, injected = np.random.default_rng(2).normal(size=n), np.zeros(n, bool)
    injected[-1] = True
    np.savez(tmp_path / "capture-nll/x_0.npz", nll=nll, injected=injected)
    scores, hit = cli.recording(one_place(cli, teacher=tmp_path), "x")
    want = [np.sort(nll[s : s + 128])[-5:].mean() for s in capture.tile(n, 128)]
    assert scores == pytest.approx(want) and hit.tolist() == [False, False, False, True]


Q99 = 5.0


def write_teacher(cli, folder, counts, alarms, extra):
    """整段打分的假錄製：正常窗裡剛好 ``alarms`` 個超過 5.0，後面 ``extra`` 窗是攻擊，都很高。"""
    (folder / "capture-nll").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4)
    for n, count in counts.items():
        level = 1 + rng.random(count)
        level[: alarms[n]] = 6  # 誤報集中在最前面，連在一起
        level = np.concatenate([level, np.full(extra, 9.0)])
        injected = np.repeat(np.arange(len(level)) >= count, 128)
        np.savez(
            folder / "capture-nll" / f"{n}_0.npz", nll=np.repeat(level, 128), injected=injected
        )


@pytest.fixture(scope="module")
def tables_world(cli, tmp_path_factory):
    """丁要的分數檔，全部都在。``new`` 是 2.3-22 考的，``old`` 是 12/19 的。"""
    root, rng = tmp_path_factory.mktemp("saved") / "tables", np.random.default_rng(5)
    sha, uids = cli.retest.sha, rng.permutation(1760)
    level = np.where(helper.LABEL > 0, 8.0, 1.0) + rng.normal(size=1760)
    write_mock_exam(cli, root, rng, uids, level)
    write_exam(cli, root, rng)
    exam_helper.write_clean(root / "clean.npz")
    teacher = root / "teacher"
    write_teacher(cli, teacher, G.CLEAN_COUNTS, G.TEACHER_ALARMS, exam_helper.EXTRA)
    write_teacher(cli, teacher, helper.CLEAN, cli.mock.TEACHER_ALARMS, 50)
    test = np.where(exam_helper.LABEL > 0, 9.0, 1.0)
    reference = root / "teacher-test-reference.npz"
    np.savez(reference, window_uid=np.arange(5000, 8090), score_top5=test, teacher_sha256="t")
    write(reference.with_suffix(".json"), {"q99": Q99})
    lock = {"teacher_reference_sha256": sha(reference)}
    lock["teacher_reference_json_sha256"] = sha(reference.with_suffix(".json"))
    write(root / "lock.json", lock)
    nll, back = np.repeat(level[:, None], 128, axis=1), np.argsort(uids)
    dev = {"dev_idx": uids[back], "dev_nll": nll[back], "dev_label": helper.LABEL[back]}
    np.savez(teacher / "msgscores-dev.npz", **dev)  # 老師模型的檔照窗編號排，學生模型的不是
    pack = root / "pack"
    pack.mkdir()
    ids, attack = np.arange(100), np.arange(100) >= 90
    family = np.where(attack, "fuzzing", "normal")
    np.savez(pack / "fm_scores.npz", window_uid=ids, score_top5=ids * 1.0, teacher_seen=ids)
    np.savez(
        pack / "labels.npz", window_uid=ids, is_attack=attack, family=family, recording_group=family
    )
    known = {f: sha(pack / f) for f in ("fm_scores.npz", "labels.npz")}
    write(root / "record.json", {"source_pack_sha256": known})
    write_records(cli, root)
    return root


def write_mock_exam(cli, root, rng, uids, level):
    """模擬考的分數：``S1+dense`` 的分數頭就是老師模型的分數加一點雜訊；藏起 fuzzing 的都很低。"""
    dense_runs = [cli.mock.run_path("S1+dense", s) for s in range(5)]
    scores = [(run, helper.fake(rng, 8, 0)) for run in dense_runs]
    for _, z in scores:
        z["dev|head"] = level + 0.01 * rng.normal(size=1760)
    held_runs = [
        (f"student-final-20261231/runs/{n}", helper.fake(rng, 0 if f == "fuzzing" else 8, 0))
        for (f, _), n in cli.held_names().items()
    ]
    for name, rows in (("base", scores), ("supp", held_runs)):
        write_folder(cli, root / name, {run: {"step": 11_709} for run, _ in rows}, rows, {})
        clean = {f"clean|{n}|index": i for n, i in helper.INDEX.items()}
        np.savez(root / name / "windows.npz", dev_label=helper.LABEL, dev_uid=uids, **clean)


def write_exam(cli, root, rng):
    """期末考的分數。``S1+dense`` 的檔裡，校準窗和模擬考的部分跟模擬考打的那一份一樣。"""
    for folder in (root / "new", root / "old"):
        exam_helper.write_shared(folder)
        with np.load(folder / "windows.npz") as z:
            more = {f"cal_{x}_recording": np.full(4167, "a") for x in "ab"}
            windows = dict(z) | more
        np.savez(folder / "windows.npz", **windows)
    records = {}
    for g, shift in (("S1+dense", 8), ("C", 7), ("S1", 2)):
        for s in range(5):
            run = cli.mock.run_path(g, s)
            z = exam_helper.score_arrays(rng, cli.sg.SCORES[g], shift)
            for c in cli.sg.SCORES[g]:
                z |= {f"cal_{x}|{c}": rng.normal(size=4167) for x in "ab"}
            if g == "S1+dense":
                z |= arrays(root / "base" / cli.retest.score_file(run))
            folder = root / ("old" if g != "S1+dense" and s < 3 else "new")
            np.savez(exam_helper.score_path(folder, run), **z)
            if folder.name == "new":
                records[run] = cli.retest.sha(exam_helper.score_path(folder, run))
    write(root / "new/scores.json", records)


def write_records(cli, root):
    """2.3-23 的報表、2.3-22 的模型鎖定檔、打分紀錄、判定結果，都從現在的檔案算。"""
    sha, programs = cli.retest.sha, {cli.exam_cli.SCORER: "s", cli.exam_cli.EXAM: "e"}
    write_supp_report(cli, root)
    selected = {n: {"run": n, "step": 7} for n in read(root / "new/scores.json")}
    files = {p.stem: p for d in ("new", "old") for p in (root / d / "scores").iterdir()}
    names = {cli.mock.run_path(g, s) for g in ("C", "S1") for s in range(3)}
    reused = {n: {"sha256": sha(files[n.replace("/", "__")])} for n in sorted(names)}
    lock = {"calibration_sha256": "c", "programs": programs, "selected": selected}
    lock |= {"old_lock_sha256": sha(root / "lock.json"), "reused": {}, "reused_scores": reused}
    write(root / "model-lock.json", lock)
    doc = {k: lock[k] for k in ("calibration_sha256", "old_lock_sha256", "programs", "reused")}
    doc |= {"model_lock_sha256": sha(root / "model-lock.json"), "runs": selected, "smoke": False}
    write_result(root / "new", doc | {"script_sha256": "s", "exam_script_sha256": "e"})
    judge = {"runs": {n: {"sha256": sha(p)} for n, p in files.items()}}
    judge["inputs_sha256"] = {
        "eval_windows": [sha(root / d / "windows.npz") for d in ("new", "old")],
        "clean_windows": sha(root / "clean.npz"),
    }
    write(root / "judge.json", judge)


@pytest.fixture
def saved(cli, tables_world, tmp_path, monkeypatch):
    root = copy_world(tables_world, tmp_path / "tables")
    trust(cli, monkeypatch, root)
    monkeypatch.setattr(cli, "JUDGE_SHA", cli.retest.sha(root / "judge.json"))
    return root


def table_args(root, out):
    paths = {"base": "base", "supp": "supp", "exam": "new", "old-exam": "old", "clean": "clean.npz"}
    paths |= {"old-lock": "lock.json", "model-lock": "model-lock.json", "teacher": "teacher"}
    paths |= {"teacher-reference": "teacher-test-reference.npz", "pack": "pack"}
    paths |= {"pack-record": "record.json", "supp-report": "supp-report.json"}
    paths |= {"judge": "judge.json"}
    return [
        "tables",
        *(x for k, v in paths.items() for x in (f"--{k}", str(root / v))),
        "--out",
        out,
    ]


def run_tables(cli, root, out):
    cli.main([str(x) for x in table_args(root, out)])
    return read(out / "result.json"), (out / "README.md").read_text(encoding="utf-8")


OPENED = []  # 稽核掛鉤裝了就拿不掉，所以只裝一次，用這個清單開關


def watch(event, args):
    if OPENED and event == "open" and isinstance(args[0], str):
        OPENED.append(args[0])


sys.addaudithook(watch)


def test_every_file_that_is_read_is_listed(cli, saved, tmp_path):
    """Python 真的打開過的每一個檔，結果裡都要有它的 sha256；沒讀的不能寫。"""
    OPENED[:] = ["開始"]
    try:
        result, text = run_tables(cli, saved, tmp_path / "out")
    finally:
        found = {Path(x) for x in OPENED[1:] if Path(x).is_relative_to(saved)}
        OPENED.clear()
    assert {Path(k): v for k, v in result["sha256"].items()} == {
        p: cli.retest.sha(p) for p in found
    }
    names = {p.name for p in found}
    assert {"lock.json", "model-lock.json", "judge.json", "supp-report.json"} <= names
    assert {"clean.npz", "msgscores-dev.npz", "record.json", "fm_scores.npz"} <= names
    assert sum(p.parent.name == "scores" for p in found) == 5 + 30 + 15  # 三種分數各讀了幾個
    assert f"{len(found)} 個檔" in text
    # 假資料的模擬考只有 S1+dense：C、S1 的 10 個要寫明沒有跟模擬考比
    notes = result["沒有核對的"]
    assert len(notes) == 10 and all("模擬考的分數不在" in x and x[2:] in text for x in notes)
    assert not any("S1+dense" in x for x in notes)


def test_five_tables_from_saved_scores(cli, saved, tmp_path, monkeypatch):
    before = {p: p.read_bytes() for p in saved.rglob("*") if p.is_file()}
    for name in ("torch", "student_rerun_eval", "canfl.student.fm_train"):
        monkeypatch.setitem(sys.modules, name, None)  # 一匯入就出錯：不能載入模型
    result, text = run_tables(cli, saved, tmp_path / "out")
    assert {p: p.read_bytes() for p in saved.rglob("*") if p.is_file()} == before
    one = result["一"]
    assert list(one) == ["老師模型自己", "`S1+dense`", "`C`", "`S1`"]
    assert one["老師模型自己"]["mean"]["tpr10_at_fpr1"] == 1.0
    assert [one[g]["runs"] for g in one] == [1, 5, 5, 5]
    seeds = [x["tpr10_at_fpr1"] for x in one["`S1`"]["per_seed"].values()]
    assert one["`S1`"]["mean"]["tpr10_at_fpr1"] == pytest.approx(np.mean(seeds))
    assert max(seeds) < 0.9 < one["`S1+dense`"]["mean"]["tpr10_at_fpr1"]
    two = result["二"]["per_seed"]["0"]
    assert two["攻擊窗"]["windows"] == 760 and two["正常窗"]["windows"] == 1508
    assert two["攻擊窗"]["pearson"] > 0.99 and abs(two["正常窗"]["pearson"]) < 0.2
    assert result["二"]["逐訊息"] == "沒有存"
    row = result["三"]["fuzzing"]
    assert min(row["`S1+dense`，全包"]) > 0.9 and max(row["`S1+dense`，藏起那一類"]) < 0.2
    assert min(result["三"]["masq_max_speedometer"]["`S1+dense`，藏起那一類"]) > 0.9
    assert row["老師模型自己"][0] > 0.9
    assert result["四"]["tops"]["5%"]["inside"]["攻擊窗"] == 5
    # 五：老師模型自己的門檻，誤報 0＋8＋1＋5＋12 窗，每一檔都連在一起
    five_ = result["五"]
    assert five_["minutes"] == pytest.approx(5 * 29 / 60)  # 五檔都在第 30 秒開始攻擊
    own = five_["models"]["老師模型自己"]["凍結的"]["自己的門檻"]
    assert [own[n]["windows"] for n in "123"] == [26, 22, 19] and own["1"]["times"] == 4
    assert [own[n]["times"] for n in "23"] == [3, 3]
    assert own["1"]["windows_per_minute"] == pytest.approx(26 / (145 / 60))
    assert own["1"]["attack"]["masq_max_speedometer"] == 1.0
    assert set(own["1"]["attack"]) == {n for n in G.CLASSES10.values() if "masq" in n}
    ours = five_["models"]["`S1+dense`"]["0"]["誤報 1% 的門檻"]["1"]
    assert ours["windows"] == 13 and ours["attack"]["masq_correlated_signal"] == 1.0
    assert set(five_["injected_classes"].values()) == {"沒有存"}
    assert text.count("\n## ") == 6  # 五張表，和讀了哪些檔
    with pytest.raises(SystemExit, match="已經存在"):
        cli.main([str(x) for x in table_args(saved, tmp_path / "out")])


def cells(result):
    """五張表拆成一格一格：{(哪一張, 哪一格): 內容}。"""
    who, seeds = ("老師模型自己", "`S1+dense`", "`C`", "`S1`"), list("01234")
    out = {("一", w): result["一"].get(w, result["一"]) for w in who}
    two = result["二"].get("per_seed")
    out |= {("二", s): two[s] if two else result["二"] for s in seeds}
    out |= {("三", n, column): x for n, r in result["三"].items() for column, x in r.items()}
    out["四",] = result["四"]
    five_ = result["五"].get("models")
    return out | {("五", w): five_[w] if five_ else result["五"] for w in who[:2]}


FULL_COLUMN, HELD_COLUMN, TEACHER = "`S1+dense`，全包", "`S1+dense`，藏起那一類", "老師模型自己"
ALL_SEEDS = {("二", s) for s in "01234"}


def column(title, *families):
    kept = [n for n in G.CLASSES10.values() if not families or n.removeprefix("masq_") in families]
    return {("三", n, title) for n in kept}


def dense_file(folder, group="S1+dense", seed=2):
    return lambda cli: exam_helper.score_path(Path(folder), cli.mock.run_path(group, seed))


# 少了哪一個檔（資料夾）: 哪幾格變成「沒有存」，其他的都要照樣出來、數字不變
GONE = {
    "模擬考的資料夾": ("base", ALL_SEEDS | column(FULL_COLUMN)),
    "模擬考的一個分數檔": (dense_file("base"), {("二", "2")} | column(FULL_COLUMN)),
    "2.3-23 的資料夾": ("supp", column(HELD_COLUMN)),
    "藏起一類的一個分數檔": (
        "supp/scores/student-final-20261231__runs__S1+dense-held-fuzzing-M-s3.npz",
        column(HELD_COLUMN, "fuzzing"),
    ),
    "老師模型的模擬考分數": ("teacher/msgscores-dev.npz", ALL_SEEDS | column(TEACHER)),
    "期末考的正常窗": (
        "clean.npz",
        {("一", w) for w in ("`S1+dense`", "`C`", "`S1`")}
        | {("五", TEACHER), ("五", "`S1+dense`")},
    ),
    "這次期末考的資料夾": (
        "new",
        {("一", w) for w in ("`S1+dense`", "`C`", "`S1`")} | {("五", "`S1+dense`")},
    ),
    "12/19 期末考的資料夾": ("old", {("一", "`C`"), ("一", "`S1`")}),
    "期末考的一個分數檔": (dense_file("old", "C", 1), {("一", "`C`")}),
    "模型鎖定檔": ("model-lock.json", {("一", "`C`"), ("一", "`S1`")}),
    "知識包": ("pack", {("四",)}),
    "知識包的紀錄": ("record.json", {("四",)}),
    "2.3-23 的報表": ("supp-report.json", set()),
    "2.3-22 的判定": ("judge.json", set()),
}


@pytest.fixture(scope="module")
def whole_tables(cli, tables_world, tmp_path_factory):
    with pytest.MonkeyPatch.context() as m:
        trust(cli, m, tables_world)
        m.setattr(cli, "JUDGE_SHA", cli.retest.sha(tables_world / "judge.json"))
        return cells(run_tables(cli, tables_world, tmp_path_factory.mktemp("whole") / "out")[0])


@pytest.mark.parametrize("name", GONE)
def test_a_missing_file_only_empties_its_own_cells(cli, saved, whole_tables, tmp_path, name):
    where, empty = GONE[name]
    path = saved / (where if isinstance(where, str) else where(cli))
    shutil.rmtree(path) if path.is_dir() else path.unlink()
    result, text = run_tables(cli, saved, tmp_path / "out")
    found = cells(result)
    assert {k for k, x in found.items() if isinstance(x, dict) and "沒有存" in x} == empty
    assert {k: x for k, x in found.items() if k not in empty} == {
        k: x for k, x in whole_tables.items() if k not in empty
    }
    assert text.count("\n## ") == 6 and ("沒有存" in text)
    if name in ("模型鎖定檔", "2.3-23 的報表", "2.3-22 的判定"):  # 沒有核對的要寫出來
        assert any(path.name in x for x in result["沒有核對的"]) and "沒有拿來核對" in text


def test_missing_teacher_recordings(cli, saved, tmp_path):
    """老師模型的整段打分不在：哪些窗有注入也不知道，學生模型只剩誤報。"""
    shutil.rmtree(saved / "teacher/capture-nll")
    result, _ = run_tables(cli, saved, tmp_path / "out")
    assert "沒有存" in result["一"][TEACHER] and result["一"]["`S1`"]["runs"] == 5
    assert "沒有存" in result["二"] and "沒有存" in result["三"]["fuzzing"][TEACHER]
    assert min(result["三"]["accelerator"][FULL_COLUMN]) > 0.9
    assert "沒有存" in result["五"]["models"][TEACHER]
    ours = result["五"]["models"]["`S1+dense`"]["0"]["自己的門檻"]["2"]
    assert ours["attack"] == "沒有存" and ours["windows"] >= 0


def test_changed_saved_scores_stop(cli, saved, tmp_path):
    def stops(word):
        with pytest.raises(SystemExit, match=word):
            run_tables(cli, saved, tmp_path / "out")
        assert not (tmp_path / "out").exists()

    reference = saved / "teacher-test-reference.json"
    good = reference.read_bytes()
    put(reference, {"q99": 4.0})
    stops("12/19 鎖定檔記的不一樣")
    old_lock = saved / "lock.json"
    known, digest = read(old_lock), cli.retest.sha(reference)
    put(old_lock, known | {"teacher_reference_json_sha256": digest})
    stops("不是 2.3-22 核對過的 12/19 鎖定檔")  # 連 12/19 的鎖定檔一起改
    put(reference, good)
    put(old_lock, json.dumps(known).encode())
    path = saved / "teacher/capture-nll" / f"{next(iter(G.CLEAN_COUNTS))}_0.npz"
    good, z = path.read_bytes(), arrays(path)
    put(path, z | {"nll": z["nll"] + 5.0})
    stops("老師模型的誤報窗數")
    put(path, good)
    for path, word in (
        (exam_helper.score_path(saved / "new", dense(cli)), "sha256 不一樣"),
        (exam_helper.score_path(saved / "old", cli.mock.run_path("S1", 0)), "模型鎖定檔.*不一樣"),
        (saved / "clean.npz", "跟 2.3-22 判定時用的不一樣"),
        (saved / "judge.json", "不是登記文件寫的"),
        (saved / "model-lock.json", "不是登記文件寫的"),
        (saved / "supp-report.json", "不是登記文件寫的"),
        (saved / "supp/scores.json", "跟 2.3-23 報表記的 sha256 不一樣"),
        (saved / "pack/labels.npz", "12/28 記下的不一樣"),
    ):
        good = path.read_bytes()
        put(path, good + b" ")
        stops(word)
        put(path, good)
    run_tables(cli, saved, tmp_path / "out")


def test_exchanged_saved_scores_are_found(cli, saved, tmp_path):
    """期末考兩個種子的分數檔連同 ``scores.json`` 一起對調：判定結果、模擬考的分數都看得出來。"""
    runs = [cli.mock.run_path("S1+dense", s) for s in (1, 2)]
    exchange_scores(cli, saved / "new", *runs)
    with pytest.raises(SystemExit, match="2.3-22 的判定結果記下的 sha256 不一樣"):
        run_tables(cli, saved, tmp_path / "out")
    (saved / "judge.json").unlink()
    with pytest.raises(SystemExit, match="的分數跟模擬考（base）差到"):
        run_tables(cli, saved, tmp_path / "out")


def test_the_scoring_record_must_fit_the_lock(cli, saved, tmp_path):
    doc = read(saved / "new/result.json")
    for change, word in (
        ({"runs": doc["runs"] | {dense(cli): {"run": dense(cli), "step": 8}}}, "的 step"),
        ({"model_lock_sha256": "other"}, "model_lock_sha256"),
        ({"smoke": True}, "不是正式打分"),
    ):
        for f in ("result.json", "plan.json"):
            put(saved / "new" / f, doc | change)
        with pytest.raises(SystemExit, match=word):
            run_tables(cli, saved, tmp_path / "out")


def test_tables_need_the_right_kinds_of_scores(cli, saved, tmp_path, monkeypatch):
    """``S1+dense`` 的模擬考分數少了分數頭：算得出數字，但不能用。"""
    path = saved / "base" / cli.retest.score_file(dense(cli))
    put(path, {k: v for k, v in arrays(path).items() if k.endswith("fill")})
    records = read(saved / "base/scores.json") | {dense(cli): cli.retest.sha(path)}
    put(saved / "base/scores.json", records)
    (saved / "supp-report.json").unlink()
    write_supp_report(cli, saved)
    trust(cli, monkeypatch, saved)
    shutil.rmtree(saved / "new")
    with pytest.raises(SystemExit, match="少了 .*head"):
        run_tables(cli, saved, tmp_path / "out")
