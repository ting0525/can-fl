"""2.3-25 的事後分析：兩個分數拆開看。全部用假分數。"""

import json

import numpy as np
import pytest
import student_federated as fed
import student_final as final
import student_mock_exam as mock
import student_score_parts as parts
import student_supplement as supp
import student_teacher_compare as compare
from test_student_federated import fake_scores, fake_windows, save_scores

from canfl.student import gates as G

CARS = fed.CAR_NAMES
KINDS = {n: k for k, n in G.CLASSES10.items()}


@pytest.fixture
def folders(tmp_path):
    """B 的填空遇到別台車的路況會亂報，老師教的分數不會；沒教過的那一類，老師教的分數抓不到。"""
    w = fake_windows() | {"dev_uid": np.arange(1760)}
    w |= {f"cal_{h}_recording": np.resize(["x", "y"], 4167) for h in "ab"}
    normal = w["dev_label"] == 0
    runs = {}
    for name, (group, seed) in fed.names().items():
        for file in fed.weight_files(name, CARS):
            z = fake_scores(w, 6, seed=seed, head=group != "C")
            if group == "B":
                z["dev|fill"][normal & (w["dev_car"] != file[:-3])] += 4
            runs[f"{name}|{file[:-3]}"] = z
    save_scores(tmp_path / "fed", runs, w, {})
    old, held = {k: v for k, v in w.items() if not k.endswith("_car")}, {}
    for name, (_, family, seed) in final.names().items():
        z = fake_scores(w, 6, seed=10 + seed)
        for n in compare.classes_of(family) if family else ():
            z["dev|head"][w["dev_label"] == KINDS[n]] -= 6
        held[f"{final.ROOT}/runs/{name}"] = z
    who = {f"{final.ROOT}/runs/{n}": supp.identity(n) for n in final.names()}
    save_scores(tmp_path / "supp", held, old, {"runs": who})
    return tmp_path


def run(root):
    out = root / "out"
    parts.main(["--fed", str(root / "fed"), "--supp", str(root / "supp"), "--out", str(out)])
    return json.loads((out / "result.json").read_text("utf-8"))


def test_each_score_by_itself(folders):
    result = run(folders)
    one, two, three = (result[k] for k in "一二三")
    for way in ("both", "fill"):
        assert one[way]["D-B"]["fpr_other"]["high"] < -0.5  # 聯邦的好處在填空
    assert one["head"]["D-B"]["fpr_other"]["mean"] == 0
    assert two["both-head"]["tpr_at_fpr1"]["low"] > 0.5  # 沒教過的靠填空
    assert abs(two["both-fill"]["tpr_at_fpr1"]["mean"]) < 0.2
    assert set(two["families"]) == {n for _, n, _ in final.names().values() if n}
    assert three["D-B"]["fpr_other"]["high"] < -0.5
    text = (folders / "out/README.md").read_text("utf-8")
    assert "沒有先登記" in text and "只用填空" in text and "沒有真的練過" in text


def test_both_scores_give_the_registered_numbers(folders):
    one = run(folders)["一"]["both"]["groups"]
    windows, models = parts.read_fed(folders / "fed")
    for group in parts.GROUPS:
        for seed in parts.SEEDS:
            rows = [fed.car_metrics(z, windows, c) for c, z in models[group, seed].items()]
            want = fed.average(rows)
            assert one[group][str(seed)] == {k: want[k] for k in parts.FED_KEYS}


def test_other_windows_or_models_stop(folders):
    path = folders / "supp/result.json"
    good = path.read_text()
    path.write_text(good.replace('"held_family": "fuzzing"', '"held_family": "accelerator"'))
    with pytest.raises(SystemExit, match="別的模型"):
        run(folders)
    path.write_text(good)
    w = dict(np.load(folders / "supp/windows.npz"))
    w[f"clean|{next(iter(mock.CLEAN))}|index"][0] += 1
    np.savez(folders / "supp/windows.npz", **w)
    with pytest.raises(SystemExit, match="窗不一樣"):
        run(folders)


def test_nothing_is_overwritten(folders):
    (folders / "out").mkdir()
    with pytest.raises(SystemExit, match="不覆蓋"):
        run(folders)
