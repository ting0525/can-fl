"""2.3-25：聯邦報表的測試，全部用假分數。"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import student_federated as fed
import student_mock_exam as mock
import student_retest_eval as retest
import torch

from canfl.student import gates as G
from canfl.types import to_npz

CARS = fed.CAR_NAMES


def fake_windows(seed=0):
    rng = np.random.default_rng(seed)
    classes = rng.permutation(np.resize(list(G.CLASSES10), mock.ATTACK_TOTAL))
    label = np.concatenate([np.zeros(1000, int), classes])
    out = {
        "dev_label": label,
        "dev_car": np.where(label == 0, np.resize(CARS, len(label)), ""),
        "cal_a_car": np.resize(CARS, 4167),
        "cal_b_car": np.resize(CARS, 4167),
    }
    return out | {f"clean|{n}|index": np.arange(k) for n, k in mock.CLEAN.items()}


def fake_scores(windows, shift, noise=1.0, seed=1, head=True):
    """正常窗是標準常態，攻擊窗往上移 ``shift``。"""
    rng = np.random.default_rng(seed)
    z = {}
    for c in ("fill", "head")[: 2 if head else 1]:
        for part in ("cal_a", "cal_b"):
            z[f"{part}|{c}"] = rng.normal(size=len(windows[f"{part}_car"]))
        z[f"dev|{c}"] = rng.normal(size=len(windows["dev_label"])) * noise
        z[f"dev|{c}"] += shift * (windows["dev_label"] > 0)
        for n, k in mock.CLEAN.items():
            z[f"rec|{n}|{c}"] = rng.normal(size=k + 5)
    return z


def test_a_car_uses_only_its_own_calibration_windows():
    w = fake_windows()
    z = fake_scores(w, 4)
    row = fed.car_metrics(z, w, CARS[0])
    other = {k: v.copy() for k, v in z.items()}
    for part in ("cal_a", "cal_b"):
        for c in ("fill", "head"):
            other[f"{part}|{c}"][w[f"{part}_car"] != CARS[0]] += 100
    assert fed.car_metrics(other, w, CARS[0]) == row
    assert fed.car_metrics(other, w, CARS[1]) != fed.car_metrics(z, w, CARS[1])


def test_home_and_other_normal_windows_are_apart():
    w = fake_windows()
    z = fake_scores(w, 4)
    away = (w["dev_label"] == 0) & (w["dev_car"] != CARS[2])
    for c in ("fill", "head"):
        z[f"dev|{c}"][away] += 50
    row = fed.car_metrics(z, w, CARS[2])
    assert row["fpr_other"] == 1.0 and row["fpr_home"] < 0.1


def test_a_model_without_a_score_head_uses_one_score():
    w = fake_windows()
    row = fed.car_metrics(fake_scores(w, 4, head=False), w, CARS[0])
    assert 0.9 < row["auroc10"] <= 1


def test_too_few_calibration_windows_stop():
    w = fake_windows()
    w["cal_b_car"][:] = CARS[1]
    with pytest.raises(SystemExit, match="校準窗太少"):
        fed.car_metrics(fake_scores(w, 4), w, CARS[0])


def table(**values):
    base = dict.fromkeys(fed.KEYS, 0.5)
    wobble = (0, 0.001, -0.001, 0.002, -0.002)
    return {s: base | {k: v + wobble[s] * 0.1 for k, v in values.items()} for s in fed.SEEDS}


def test_verdicts():
    d = table(tpr10_at_fpr1=0.95, tpr10_own=0.96, fpr_other=0.02, auroc10=0.99)
    c = table(tpr10_at_fpr1=0.50, tpr10_own=0.50, fpr_other=0.02, auroc10=0.93)
    b = table(tpr10_at_fpr1=0.95, tpr10_own=0.96, fpr_other=0.10, auroc10=0.99)
    m = table(tpr10_at_fpr1=0.95, tpr10_own=0.96, fpr_other=0.02, auroc10=0.995)
    j = fed.judge(b, c, d, m)
    assert [j[k]["verdict"] for k in "一二三"] == [
        "知識包有用",
        "聯邦有用",
        "AUROC 最多比集中練差 0.01",
    ]
    # 誤報變少，可是 AUROC 也掉了：不算有用
    weak = table(tpr10_at_fpr1=0.95, tpr10_own=0.91, fpr_other=0.02, auroc10=0.97)
    j = fed.judge(b, c, weak, m)
    assert j["二"]["verdict"] == "誤報變少，但 AUROC 可能也掉了"
    assert j["三"]["verdict"] == "AUROC 比集中練差"
    noisy = {s: r | {"auroc10": 0.995 - 0.03 * (s % 2)} for s, r in m.items()}
    assert fed.judge(b, c, noisy, m)["三"]["verdict"] == "分不出來"
    assert fed.judge(d, c, b, m)["二"]["verdict"] == "反而比較差"
    assert fed.judge(d, c, d, m)["二"]["verdict"] == "分不出來"


def test_jobs_are_fifteen_and_smoke_is_apart():
    lines = [fed.train_line(n) for n in fed.names()]
    assert len(lines) == len(set(lines)) == 15
    assert all("--smoke" not in x and f"{fed.ROOT}/runs/" in x for x in lines)
    assert "--smoke" in fed.train_line("D-s0", True) and "-smoke/runs/D-s0" in fed.train_line(
        "D-s0", True
    )
    assert fed.weight_files("B-s1", CARS) == [f"{c}.pt" for c in CARS]
    assert fed.weight_files("D-s1", CARS) == ["global.pt"]


def test_readme_shows_every_group():
    w = fake_windows()
    groups = {
        g: {s: fed.average([fed.car_metrics(fake_scores(w, k, seed=s), w, c) for c in CARS])}
        for g, k in (("B", 3), ("C", 2), ("D", 4))
        for s in (0,)
    }
    groups = {g: {s: v[0] for s in fed.SEEDS} for g, v in groups.items()}
    result = {
        "groups": groups,
        "central": groups["D"],
        "judged": fed.judge(groups["B"], groups["C"], groups["D"], groups["D"]),
        "windows_per_car": {"dev": dict.fromkeys(CARS, 200)},
    }
    text = fed.readme(result)
    assert "聯邦＋知識包" in text and "集中練＋知識包（最後一步）" in text and "1. 知識包" in text


# ---- 從打分的資料夾走到報表 ----


def save_scores(folder, runs, windows, plan):
    (folder / "scores").mkdir(parents=True)
    np.savez(folder / "windows.npz", **windows)
    saved = {}
    for run, z in runs.items():
        path = folder / retest.score_file(run)
        np.savez(path, **z)
        saved[run] = retest.sha(path)
    (folder / "scores.json").write_text(json.dumps(saved))
    who = {run: {} for run in runs}
    (folder / "result.json").write_text(json.dumps({"smoke": False, "runs": who} | plan))


@pytest.fixture
def folders(tmp_path):
    w = fake_windows() | {"dev_uid": np.arange(1760)}
    w |= {f"cal_{h}_recording": np.resize(["x", "y"], 4167) for h in "ab"}
    shift = {"B": 4, "C": 2, "D": 4}
    runs = {}
    for name, (group, seed) in fed.names().items():
        for file in fed.weight_files(name, CARS):
            z = fake_scores(w, shift[group], seed=seed, head=group != "C")
            runs[f"{name}|{file[:-3]}"] = z
    save_scores(tmp_path / "fed", runs, w, {})
    old = {k: v for k, v in w.items() if not k.endswith("_car")}
    dense = {s: run for (g, s, _), run in mock.all_runs().items() if g == fed.CENTRAL}
    central = {run: fake_scores(w, 4, seed=s) for s, run in dense.items()}
    who = {
        run: {"group": g, "seed": s, "step": 12605} for (g, s, _), run in mock.all_runs().items()
    }
    save_scores(tmp_path / "last", central, old, {"last": True, "unseen": False, "runs": who})
    return tmp_path


def make_report(root):
    fed.report(SimpleNamespace(scores=root / "fed", central=root / "last", out=root / "out"))
    return json.loads((root / "out/result.json").read_text())


def test_report_from_saved_scores(folders):
    result = make_report(folders)
    assert sorted(result["central"]) == list("01234")
    assert [result["judged"][k]["verdict"] for k in "一二三"] == [
        "知識包有用",
        "分不出來",  # B、D 的假分數一樣
        "AUROC 最多比集中練差 0.01",
    ]
    assert result["judged"]["三"]["auroc10"]["mean"] == 0  # D 跟集中練的假分數也一樣
    assert "別台車的路況的誤報" in (folders / "out/README.md").read_text("utf-8")


def test_report_refuses_other_central_scores(folders):
    path = folders / "last/result.json"
    good = path.read_text()
    path.write_text(good.replace('"last": true', '"last": false'))
    with pytest.raises(SystemExit, match="最後一步"):
        make_report(folders)
    path.write_text(good.replace('"step": 12605', '"step": 12349'))
    with pytest.raises(SystemExit, match="第 12,605 步"):
        make_report(folders)


def test_every_registered_model_must_be_there(tmp_path):
    def save(name, commit="a" * 40):
        group, seed = fed.names()[name]
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        config = {"group": group, "seed": seed, "smoke": True, "commit": commit}
        config["cars"] = dict.fromkeys(CARS, 1)
        (folder / "config.json").write_text(json.dumps(config))
        (folder / "metrics.json").write_text("{}")
        for file in fed.weight_files(name, CARS):
            (folder / file).write_bytes(name.encode() + file.encode())

    save("B-s0")
    save("C-s0")
    with pytest.raises(SystemExit, match="沒有練完"):
        fed.plan_models(tmp_path, CARS, smoke=True)
    save("D-s0")
    assert len(fed.plan_models(tmp_path, CARS, smoke=True)) == 7
    save("D-s0", commit="b" * 40)
    with pytest.raises(SystemExit, match="不是同一版程式"):
        fed.plan_models(tmp_path, CARS, smoke=True)


def test_report_refuses_changed_scores_and_windows_without_a_car(folders):
    w = dict(np.load(folders / "fed/windows.npz"))
    w["dev_car"][0] = ""
    np.savez(folders / "fed/windows.npz", **w)
    with pytest.raises(SystemExit, match="不屬於任何一台車"):
        make_report(folders)
    w["dev_car"][0] = CARS[0]
    np.savez(folders / "fed/windows.npz", **w)
    (folders / "fed" / retest.score_file("D-s0|global")).write_bytes(b"changed")
    with pytest.raises(SystemExit, match="跟打分時記下的不一樣"):
        make_report(folders)


@pytest.fixture
def platform(folders, monkeypatch):
    """5.2：一場平台（第 60 版），和它要比的那一次正式模擬。"""
    monkeypatch.setattr(fed, "RUNS", folders)
    sizes = dict.fromkeys(CARS, 100)
    sim, server = folders / fed.ROOT / "runs/D-s0", folders / "server"
    sim.mkdir(parents=True), (server / "models").mkdir(parents=True)
    windows = {"local_uid_sha256": "a", "pack_uid_sha256": "b"}
    about = {"group": "D", "seed": 0, "cars": sizes, "share_per_round": 0.3, "rounds": 60}
    about |= windows | {"score_from_round": 51, "pack": "K"}
    (sim / "config.json").write_text(json.dumps(about))
    (sim / "global.pt").write_bytes(b"weights")
    about = {"seed": 0, "cars": list(CARS), "held": sizes, "share": 0.3, "rounds": 60}
    about |= windows | {"scores_from": 50, "pack": {"id": "K"}, "first_round": 0}
    (server / "config.json").write_text(json.dumps(about))
    content = to_npz({"a": np.ones(3, np.float32)}, {"version": 60})
    (server / "models/v060.npz").write_bytes(content)
    path = folders / "fed/result.json"
    plan = json.loads(path.read_text())
    plan["runs"]["D-s0|global"] = {"sha256": retest.sha(sim / "global.pt")}
    path.write_text(json.dumps(plan))
    return folders


def test_one_platform_model_against_the_simulation(platform, monkeypatch):
    """分數一樣要算過，差很多要算沒過；窗、設定、輪數、對照的來源不對都要停。"""
    with np.load(platform / "fed/windows.npz") as z:
        w = dict(z)
    given = {}

    def scorer(shift):
        def score_weights(weights, head):
            given.update(weights, head=head)
            return fake_scores(w, shift, seed=0)

        return lambda: (w, torch, score_weights)

    def run(name):
        line = ["--platform", platform / "server", "--scores", platform / "fed"]
        fed.main(["one", *map(str, line), "--out", str(platform / name)])
        return json.loads((platform / name / "result.json").read_text())

    monkeypatch.setattr(fed, "prepare", scorer(4))  # 跟 D-s0 的假分數一樣
    result = run("same")
    assert result["passed"] and result["auroc10_gap"] == 0 and result["seed"] == 0
    assert result["platform"] == result["simulation"] and given["head"] is True
    assert given["a"].tolist() == [1, 1, 1]
    monkeypatch.setattr(fed, "prepare", scorer(1))
    with pytest.raises(SystemExit, match="沒過"):
        run("worse")
    result = json.loads((platform / "worse/result.json").read_text())
    assert not result["passed"] and result["auroc10_gap"] < -0.01

    def refused(match, path=None, old=None, new=None):
        good = path.read_bytes() if path else b""
        if path:
            path.write_bytes(good.replace(old, new) if old else new)
        with pytest.raises(SystemExit, match=match):
            run("refused")
        if path:
            path.write_bytes(good)

    with pytest.raises(SystemExit, match="不覆蓋"):
        run("same")
    server = platform / "server"
    refused("只有 60 輪、平台 4 輪", server / "config.json", b'"rounds": 60', b'"rounds": 4')
    refused("設定不一樣", server / "config.json", b'"share": 0.3', b'"share": 0.05')
    refused(
        "知識包的窗", server / "config.json", b'"pack_uid_sha256": "b"', b'"pack_uid_sha256": "c"'
    )
    early = to_npz({"a": np.ones(3, np.float32)}, {"version": 4})
    refused("不是第 60 版", server / "models/v060.npz", None, early)
    refused("正式打分", platform / "fed/result.json", b'"smoke": false', b'"smoke": true')
    refused("權重跟正式", platform / fed.ROOT / "runs/D-s0/global.pt", None, b"others")
    w["dev_uid"] = w["dev_uid"][::-1]
    refused("窗跟 2.3-25")
