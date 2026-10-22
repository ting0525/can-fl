import numpy as np
import torch

from canfl.data.split import Block
from canfl.student.data import STUDENT_BINS, eval_windows, gather, pooled_local
from canfl.student.model import StudentLSTM, input_stats
from canfl.student.train import cpu_latency, fit_student, predict_proba


def _blocks():
    # 一個片段 0..3000 格：前段公開、中段本地（IID 給第 0 台、Non-IID 給第 4 台）、後段測試
    return [
        Block(0, 0, 1000, "public"),
        Block(0, 1000, 2000, "local", car_iid=0, car_noniid=4),
        Block(0, 2000, 3000, "test"),
    ]


def test_eval_windows_are_the_last_64_bins_of_teacher_windows():
    injected = np.zeros(3000, bool)
    injected[2600] = True
    starts, y = eval_windows(_blocks(), injected, ["gear"], "test")
    assert starts[0] == 2000 + 512 - 64
    # 有注入的那一格落在哪些窗口的最後 64 格，那些窗口就是攻擊
    hit = (starts <= 2600) & (2600 < starts + STUDENT_BINS)
    assert (y[hit] == 3).all() and (y[~hit] == 0).all()


def test_pooled_local_collects_every_car():
    injected = np.zeros(3000, bool)
    starts, y, cars = pooled_local(_blocks(), injected, ["normal"], "iid", 1.0)
    assert len(starts) == 1000 // STUDENT_BINS
    assert set(cars.tolist()) == {0}
    _, _, cars = pooled_local(_blocks(), injected, ["normal"], "noniid", 1.0)
    assert set(cars.tolist()) == {4}


def test_gather_shape():
    counts = np.arange(200 * 3, dtype=np.uint16).reshape(200, 3)
    x = gather(counts, np.array([0, 10]))
    assert x.shape == (2, STUDENT_BINS, 3) and x.dtype == np.float32
    assert x[1, 0, 0] == counts[10, 0]


def test_normalization_travels_with_the_weights():
    rng = np.random.default_rng(0)
    x = rng.poisson(3, size=(50, STUDENT_BINS, 4)).astype(np.float32)
    mean, std = input_stats(x)
    model = StudentLSTM(4, 2, mean=mean, std=std)
    state = model.state_dict()
    assert np.allclose(state["mean"].numpy(), mean) and np.allclose(state["std"].numpy(), std)
    other = StudentLSTM(4, 2)
    other.load_state_dict(state)  # FedAvg 換權重時，標準化的數字也一起換
    xt = torch.from_numpy(x[:3])
    assert torch.allclose(model(xt), other(xt))


def test_fit_student_learns_a_rate_increase_on_one_channel():
    rng = np.random.default_rng(0)
    x = rng.poisson(2, size=(500, STUDENT_BINS, 3)).astype(np.float32)
    y = rng.integers(0, 2, size=500)
    x[y == 1, -20:, 1] += 20  # 攻擊：最後 20 格第 1 個通道多了很多訊息
    stats = input_stats(x[:100])
    model, epoch, history = fit_student(x[:400], y[:400], 2, stats, (x[400:], y[400:]), epochs=20)
    assert 1 <= epoch <= 20 and len(history) == 20
    acc = (predict_proba(model, x[400:], "cpu").argmax(axis=1) == y[400:]).mean()
    assert acc > 0.9


def test_cpu_latency_restores_thread_count():
    before = torch.get_num_threads()
    r = cpu_latency(StudentLSTM(29, 2), 29, runs=20)
    assert r["median_ms"] > 0 and r["threads"] == 1
    assert torch.get_num_threads() == before
