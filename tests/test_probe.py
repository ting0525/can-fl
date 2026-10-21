import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from canfl.data.split import Block
from canfl.teacher.probe import (
    LinearHead,
    binary_metrics,
    count_features,
    evaluate,
    predict_proba,
    save_head,
    windows_with_groups,
)


def test_count_features_whole_window_and_last_64_bins():
    counts = np.zeros((600, 2), np.uint16)
    counts[:, 0] = 1
    counts[512 - 64 : 512, 1] = 4  # 第一個窗口的最後 64 格
    f = count_features(counts, np.array([0]))
    assert f.shape == (1, 4)
    assert np.allclose(f[0], [1.0, 0.5, 1.0, 4.0])


def test_evaluate_false_positive_and_detection_rate():
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 3])
    y_pred = np.array([0, 0, 0, 1, 1, 0, 3, 3])
    r = evaluate(y_true, y_pred)
    assert r["false_positive_rate"] == 0.25  # 4 個正常窗口，1 個被判成攻擊
    assert r["detection_rate"] == 0.75  # 4 個攻擊窗口，3 個被判成某種攻擊
    assert r["confusion"][2] == [0, 0, 0, 1, 0]


def test_linear_head_matches_sklearn_and_survives_saving(tmp_path):
    # 跟 sklearn 的 LogisticRegression 是同一個目標函數，解出來的機率應該一樣
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 6)) * [1, 2, 3, 4, 5, 6] + 10
    y = rng.integers(0, 5, size=300)
    x[y == 2, 0] += 3  # 讓資料有一點可分的訊號
    ref = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, tol=1e-10, max_iter=10000))
    ref.fit(x, y)
    head = LinearHead(0.5).fit(x, y)
    assert np.allclose(head.predict_proba(x), ref.predict_proba(x), atol=1e-3)

    save_head(tmp_path / "head.npz", head, "B", "F5")
    with np.load(tmp_path / "head.npz") as saved:
        assert str(saved["feature"]) == "F5"
        assert np.allclose(predict_proba(saved, x), predict_proba(head.params(), x))


def test_binary_metrics_counts_misses_per_attack():
    y5 = np.array([0, 0, 0, 0, 1, 1, 2, 3, 4, 4])
    pred = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 0], bool)
    score = np.array([0.1, 0.2, 0.6, 0.3, 0.9, 0.8, 0.4, 0.7, 0.9, 0.35])
    r = binary_metrics(y5, pred, score)
    assert (r["false_positives"], r["false_negatives"]) == (1, 2)
    assert r["false_positive_rate"] == 0.25
    assert r["recall"] == round(4 / 6, 4)
    assert r["detection_by_attack"] == {"dos": 1.0, "fuzzy": 0.0, "gear": 1.0, "rpm": 0.5}


def test_windows_with_groups_numbers_each_continuous_range():
    blocks = [
        Block(0, 0, 1000, "public"),
        Block(0, 1000, 2000, "public"),  # 跟前一塊相連，算同一組
        Block(0, 2000, 3000, "test"),
        Block(0, 3000, 4000, "public"),
    ]
    injected = np.zeros(4000, np.int64)
    starts, labels, groups = windows_with_groups(blocks, "public", injected, ["dos"])
    # 2000 格的範圍可以切 (2000 - 512) // 64 + 1 = 24 個窗口，1000 格的切 8 個
    assert np.bincount(groups).tolist() == [24, 8]
    assert starts[groups == 1].min() == 3000
    assert (labels == 0).all()
