# 介面規格

> **狀態：參考用的初稿**（2026-11-04，Claude 寫）。規劃改成 6 個 Part 之後（D27），介面不再是獨立小項，用到時在各小項定稿：第 1 節在 1.1、第 2 節在 2.2、第 3 節在 2.3、第 4 節在 2.4、第 5 節在 4.2、第 6 節在 5.2、第 7 節在 4.5。
> 依據：`docs/proposal.md` 第 3、4、6 節，決策 D25（研究問題與對照組）、D26（指標與實驗情境）。
>
> **D32（2026-11-06）之後這份有多處過時**，寫的還是 POC 的做法：每 10 ms 訊息數和 ROAD 訊號值（第 1、10 節）、MOMENT 老師和軟標籤＋溫度蒸餾（第 2、3、8 節）、`StudentLSTM` 和輸入標準化 buffer（第 0、3、4 節）、每 10 ms 判斷和「超過 10 ms 算漏掉」（第 3、7 節）。現在的做法以 D32 和 `docs/implementation-plan.md` 為準：輸入是報文序列（ID＋位元組＋時間間隔），老師是 ModernBERT 遮蓋填空的異常分數，學生是小 Transformer，每個窗口判斷一次，延遲目標待討論。**平台的部分（第 5、6 節，第 7 節的事件格式）不受影響。** 各節在對應小項定稿時改寫。

模組之間只靠這 7 個介面溝通。介面定好，每個模組都能用「假的對方」（第 8 節）各自開發，最後用最小幅度的修改串起來。

## 0. 共通約定

| 項目 | 約定 |
|---|---|
| 權重 | `Weights = dict[str, np.ndarray]`（float32），鍵是學生模型 `state_dict()` 的名字（D32 起是小 Transformer；POC 的 `StudentLSTM` 還有 `mean`、`std` 兩個輸入標準化的 buffer，新學生要不要保留在 2.3 定） |
| 檔案 | 一律 npz。說明資料放在 `meta` 這個鍵，內容是 JSON 字串（沿用 POC 知識包的做法） |
| 時間 | unix 秒（float）。主機一、主機二都要開 NTP 校時 |
| 標籤 | `y` 存五類索引：0 normal、1 dos、2 fuzzy、3 gear、4 rpm（ROAD 在 1.2 定）。學生學二分類，`y != 0` 就是攻擊（D23） |
| 編號 | 車 `car00`–`car09`；輪次 `round` 從 0 起；模型版本 `version` 從 0 起，v0 是初始模型 |
| 檢查碼 | sha256，由模型倉庫算好放在平台 API 的回應裡，車端下載後核對 |
| 共用型別 | `Weights`、`TrainConfig`、`TrainResult` 放在 `canfl/types.py`，兩邊都從這裡 import |

## 1. 資料檔格式（資料 → 老師、學生、車端）

> **D32（2026-11-06）**：輸入改成報文序列，這一節的 `bins.npz`（每 10 ms 訊息數）和 ROAD 的 `signals` 不再用。1.1 改成匯出報文檔（`ts`、`can_id`、`dlc`、`data` [N, 8]、`injected`，跟下面的重播檔同一套欄位），窗口在讀的時候才切；做 1.1 時把這一節改寫定稿。

1.1 產生，放在主機一 `~/data/can-fl/fl/<資料集>/`；車端只拿到自己那份。

| 檔案 | 內容 | 誰用 |
|---|---|---|
| `bins.npz`＋`meta.json` | 沿用 POC：`counts` [總格數, 通道] uint16、`injected` [總格數] uint16；meta 有通道名稱、各片段的位置 | 1.1、2.2 |
| `split-seed{s}.json` | 沿用 POC 的塊清單；車號改成 0–9；`part` 多一種 `val` | 1.1、2.2 |
| `cars/{setting}-{fraction}-seed{s}/car{k}.npz` | 一台車的本地窗口：`x` [N, 64, 通道] uint16、`y` [N] int8 | 車端 |
| `eval/val-seed{s}.npz`、`eval/test-seed{s}.npz` | 驗證、測試窗口（老師窗口的最後 64 格，跟 POC 一樣）：`x`、`y` | 2.1 評估各版本；Part 3 挑超參數只看 val |
| `replay/test-seed{s}.npz` | 測試塊的原始訊息：`ts` float64、`can_id` uint16、`data` [N, 8] uint8（payload；ROAD 車上要用它即時解碼訊號，D31）、`injected` uint8 | 4.3、6.3 重播 |

- **`val` 從公開的塊裡按塊挑 1/4**，老師（2.2）完全不用，從切分上就避開 POC 的驗證洩漏（提案第 9 節）。比例變成公開／驗證／本地／測試＝15／5／60／20（D18 原本是 20／60／20）。
- ROAD（1.2）在 `bins.npz` 多一個 `signals` [總格數, 訊號數] float32，其他欄位不變。訊號對齊到 10 ms 用「保持上一個值」，不用未來的資料，車上線上算出來才會一樣（D31）。
- 10 台車的 Non-IID 怎麼分在 1.1 定（POC 是 5 台、每台一種攻擊）。

```python
z = np.load("cars/noniid-0.1-seed0/car03.npz")
z["x"].shape, z["y"].shape        # (N, 64, 29) (N,)
json.loads(str(z["meta"]))
# {"dataset": "car-hacking", "setting": "noniid", "fraction": 0.1, "seed": 0,
#  "car": 3, "channels": ["0002", ..., "unknown", "total"], "git_commit": "..."}
```

## 2. 知識包格式（老師 → 學生、協調器）

> **D32**：知識包改成公開窗口（原始報文）＋老師的異常分數；`teacher_logits` 改成連續的異常分數，`meta` 的老師改記 ModernBERT 的版本。做 2.2 時改寫定稿。

> **D30 之後**：老師改成正常資料上自監督的異常分數老師。知識包的 `logits` 改成 `score`（[M] float32，老師的異常分數）；`target` 改成 `teacher_score` 或 `attack_label`（上限對照）。2.2 定稿時改正式內容。

沿用 POC 的 `canfl.distill.pack`，改三點：只用公開塊（不含 `val`）、加 `target`、加 `pack_id`。

| 鍵 | 內容 |
|---|---|
| `x` | [M, 64, 通道] uint16，公開窗口（老師窗口的最後 64 格） |
| `logits` | [M, 2] float32，交叉擬合的老師分數；`target` 是 `true_label` 時沒有這個鍵 |
| `label` | [M] int8，五類真實標籤 |
| `starts`、`groups` | 追溯用 |
| `meta` | `pack_id`、`target`（`teacher_logits` 或 `true_label`）、資料集、切分種子、老師（名稱、MOMENT revision）、`held_out`（零日用，拿掉哪種攻擊）、`git_commit` |

- **RQ2 上限對照**（D25）：同一批窗口，`target: true_label`，學生把 `label != 0` 當成 one-hot 目標。POC 的 `fit_mixed` 已經支援。
- `pack_id` 例：`car-hacking-seed0-t2`、`car-hacking-seed0-true`、`car-hacking-seed0-t2-x1-gear`。
- 存 logits 不存機率，溫度由學生端決定（沿用 D23）。

## 3. 訓練和偵測函式（學生 → 車端代理）

> **D32**：學生改成小 Transformer（一條報文一個詞元），`Weights` 的鍵改成新模型的 `state_dict`，`init_weights` 改吃 ID 對照表；`score` 每個窗口呼叫一次（不是每 10 ms 一格）。做 2.3 時改寫定稿。

> **D30 之後**：車端沒有攻擊標籤。`train_local` 的本地資料只有 `x`（正常流量），學生學預測下一格加上老師的異常分數；`y` 只在上限對照和評估用；`score` 輸出異常分數。2.3 定稿時改正式內容。

2.3 在 `canfl.student.api` 提供。只吃 numpy，不碰網路、不依賴 Flower。

```python
def init_weights(n_channels: int, input_stats: tuple[np.ndarray, np.ndarray], seed: int) -> Weights:
    """v0。input_stats 是公開窗口 log1p 後的平均和標準差（沿用 POC 的 input_stats）。"""

def train_local(weights: Weights, x: np.ndarray, y: np.ndarray, pack: dict | None,
                cfg: TrainConfig, max_seconds: float | None = None) -> TrainResult:
    """從 weights 開始訓練 cfg.epochs 輪。
    pack 是 None：只用本地資料（FedAvg）。有 pack：本地用交叉熵，公開窗口用 λ·T²·KL。
    max_seconds 有值：時間快到就停在當下那一批（弱設備少做，D25）。"""

def score(weights: Weights, x: np.ndarray) -> np.ndarray:
    """x 是 [N, 64, 通道] 的訊息數，回傳 [N] 攻擊機率。"""
```

```python
@dataclass
class TrainConfig:
    epochs: int
    batch: int = 128
    lr: float = 1e-3
    T: float = 1.0
    lam: float = 1.0
    seed: int = 0

@dataclass
class TrainResult:
    weights: Weights
    n_held: int          # 本地窗口數，聚合權重用（D25）
    n_trained: int       # 實際訓練過的本地窗口次數，一個窗口跑兩輪算 2
    epochs_done: float   # 0.4 表示只做了 40%
    train_s: float
    loss: float
```

偵測的串流部分（收報文、切窗口、排隊、背景換模型、量延遲）是 4.3 的事；4.3 每個窗口呼叫一次 `score`（D32；原本是每 10 ms 一格）。

## 4. 聚合函式（聚合 → 協調器）

2.4 在 `canfl.fl.aggregate` 提供。

```python
def aggregate(updates: list[tuple[Weights, int]]) -> Weights:
    """updates 是 (權重, n_held)。每個鍵依 n_held 加權平均（D25）。updates 不能是空的。"""
```

`mean`、`std` 也一起平均；每台車都一樣（來自公開資料），平均後不變。一筆更新都沒有的情況由協調器處理（第 5 節）。

## 5. 平台 API（協調器 ↔ 車端代理）

控制訊息走傳輸層（4.1：先做 HTTP 版，IoTtalk 版最後才換）；模型和知識包一律走 HTTP。

| 呼叫 | 方向 | 內容 |
|---|---|---|
| `heartbeat` | 車 → 雲 | 送車號、在用的版本；回傳目前的狀態。讀輪次和心跳合成一個呼叫 |
| `GET /models/{version}`、`GET /packs/{pack_id}` | 雲 → 車 | 下載 npz |
| `upload` | 車 → 雲 | 一個 npz：權重＋`meta`（車、輪次、基底版本、`n_held`、`n_trained`、`epochs_done`、`train_s`、`loss`）；回傳收或不收 |
| `alert` | 車 → 雲 | 偵測到攻擊：車、時間、分數。只記錄，不影響訓練 |

```json
// heartbeat 送出
{"car": "car03", "in_use_version": 4, "t": 1762239000.12}
// heartbeat 回傳（狀態）
{"run": "rq1-car-hacking-S2-platform-seed0", "status": "running",
 "round": 5, "version": 5, "seconds_left": 41.3,
 "model": {"version": 5, "url": "/models/5", "sha256": "..."},
 "pack": {"id": "car-hacking-seed0-t2", "url": "/packs/car-hacking-seed0-t2", "sha256": "..."},
 "train": {"epochs": 1, "batch": 128, "lr": 0.001, "T": 1.0, "lam": 1.0},
 "check_version": true, "adaptive_work": true, "heartbeat_s": 2}
// upload 回傳
{"accepted": false, "reason": "stale"}      // reason：ok、stale、duplicate、finished
```

指令是「狀態」不是「事件」：伺服器不主動推，車定時讀狀態，斷線回來讀一次就能跟上。

### 協調器的規則

| 情況 | 處理 |
|---|---|
| 開一輪 | 輪次 r、版本 v，截止時間＝開始時間＋`deadline_s` |
| 收到更新 | `check_version` 開：**只收 `round == r` 的**（同一輪的基底版本一定是 v），其他回 `stale`。關：只要實驗還在跑都收，包括從舊版本訓練出來的 |
| 同一台車同一輪第二筆 | 回 `duplicate`，只算第一筆 |
| 剛好在截止那一刻才到 | 以協調器收到的時間為準，截止前收到就算 |
| 結束一輪 | 截止時間到，或所有在線的車都交了。有更新就 `aggregate` 出 v+1；一筆都沒有就版本不變，直接開 r+1 |
| 等全部到齊（參考組） | 沒有截止時間，等所有加入過的車都交了才結束；離線的車會卡住整個車隊，這正是要比的 |
| 在線判斷 | 超過 3 次心跳間隔沒收到心跳就算離線 |
| 實驗結束 | 到 `max_time_s`，狀態回 `finished` |

### 車端代理的規則

| 情況 | 處理 |
|---|---|
| 狀態的版本比手上新 | 下載、核對 sha256、背景載入後一次切換 |
| 這一輪還沒交 | 從狀態的版本開始訓練。`adaptive_work` 開：`max_seconds`＝剩下秒數－上傳預留；關：做完全部輪數 |
| 訓練到一半輪次換了 | `check_version` 開：放棄，下載新模型重來。關：照樣做完上傳 |
| 連不上 | 下次心跳再試；連回來那一刻記 `reconnect`，是追上時間的起點 |

### 五組實驗設定（D25、D26）

| 組 | 截止時間 | `check_version` | `adaptive_work` |
|---|---|---|---|
| 等全部到齊（參考） | 無 | — | 關 |
| FedAvg＋截止時間（主要對照） | 有 | 關 | 關 |
| 平台 | 有 | 開 | 開 |
| 消融：拿掉版本檢查 | 有 | 關 | 開 |
| 消融：拿掉弱設備少做 | 有 | 開 | 關 |

**FedAvg＋截止時間＝兩個機制都沒有**：截止前收到什麼就聚合什麼，包括從舊版本訓練出來的更新；每台車不管快慢都做一樣多。

### 傳輸層（4.1）

```python
class Transport(Protocol):
    def heartbeat(self, msg: dict) -> dict: ...
    def upload(self, data: bytes) -> dict: ...
    def download(self, path: str) -> bytes: ...
    def alert(self, msg: dict) -> None: ...
# 連不上時丟 ConnectionError，由車端代理處理
```

| 實作 | 用途 |
|---|---|
| `MemoryTransport` | 測試用，直接呼叫同一個程序裡的協調器 |
| `HttpTransport` | 實驗用 |
| `FaultyTransport`（5.3） | 包在別的傳輸層外面，照故障排程製造斷線和晚到；車端程式不知道自己被注入故障 |
| `IoTtalkTransport`（4.6） | 最後才做，只換控制訊息，大檔案照走 HTTP |

### 模型倉庫（4.2）

每次實驗一個資料夾 `~/data/can-fl/runs/<run>/`：`models/v{n}.npz`（每個版本都留，2.1 評估、4.5 算指標）、`updates/r{round}-{car}.npz`、`coordinator.jsonl`、`config.yaml`。知識包放 `~/data/can-fl/knowledge/`，不覆蓋 POC 的舊檔。

## 6. 部署和實驗設定（車隊環境 → 車端代理、協調器）

**車端**：每台一份，5.2 產生、放進 K8s ConfigMap。

```yaml
car: car03
cpu: 0.25                                # Pod 的 limits.cpu；三級：1、0.5、0.25（D26）
server: http://<主機一>:8000
data: /data/cars/noniid-0.1-seed0/car03.npz
faults: /data/faults/S2-seed0.json       # 沒有就不注入故障
detect: false                            # RQ3 才開，開的時候要給 replay
replay: null
heartbeat_s: 2
log: /logs/<run>/car03.jsonl
```

**協調器**：每次實驗一份，6.2 的排程器產生。

```yaml
run: rq1-car-hacking-S2-platform-seed0
mode: deadline                           # deadline 或 wait_all
deadline_s: 60                           # 6.1 實測後定
check_version: true
adaptive_work: true
max_time_s: 1200                         # 6.1 實測後定
cars: 10
pack: car-hacking-seed0-t2               # null＝不蒸餾
train: {epochs: 1, batch: 128, lr: 0.001, T: 1.0, lam: 1.0}
seed: 0
```

**故障排程**：5.3 產生，同一個種子產生同一份。

```json
[{"car": "car03", "kind": "offline", "start_s": 120.0, "end_s": 300.0},
 {"car": "car07", "kind": "late", "start_s": 60.0, "end_s": 120.0, "delay_s": 45.0}]
```

只有兩種：`offline`（期間所有呼叫都連不上；中途加入＝從 0 秒離線到加入的時間）、`late`（期間的上傳延後 `delay_s` 秒才送出）。時間從實驗開始算；所有組別用同一份排程；「離線 k 輪」＝k × 截止時間（6.1 定），由 5.3 換算（D31）。S0–S9 的參數見提案 3.2。

## 7. 紀錄格式（協調器、車端代理 → 實驗工具）

JSON Lines，一行一筆事件。共同欄位：`t`（unix 秒）、`run`、`src`（`coordinator` 或車號）、`event`。

| event | 誰寫 | 其他欄位 |
|---|---|---|
| `run_start` | 協調器 | 完整的實驗設定 |
| `round_start` | 協調器 | `round`、`version`、`deadline` |
| `update` | 協調器 | `car`、`round`、`base_version`、`accepted`、`reason`、`n_held`、`n_trained`、`epochs_done`、`train_s` |
| `aggregate` | 協調器 | `round`、`new_version`（沒有更新時是 null）、`cars` |
| `car_online`、`car_offline` | 協調器 | `car` |
| `run_end` | 協調器 | `reason` |
| `reconnect` | 車 | `offline_s` |
| `model_switch` | 車 | `from_version`、`to_version`、`download_s`、`load_s` |
| `train_done` | 車 | `round`、`base_version`、`n_trained`、`epochs_done`、`train_s`、`loss`、`abandoned` |
| `upload` | 車 | `round`、`accepted`、`reason` |
| `detect_stats` | 車（`detect` 開） | 每 10 秒一筆：窗口數、p50、p99、最大值（ms）、超過時限的窗口數（時限待討論，D32 前是 10 ms）、換模型時漏掉的窗口數 |
| `alert` | 車（`detect` 開） | `bin`（重播的第幾格）、`score` |

```json
{"t": 1762239012.41, "run": "rq1-car-hacking-S2-platform-seed0", "src": "coordinator",
 "event": "update", "car": "car07", "round": 4, "base_version": 4, "accepted": false,
 "reason": "stale", "n_held": 800, "n_trained": 320, "epochs_done": 0.4, "train_s": 41.8}
```

**F1 不在實驗中算**：模型倉庫留著每個版本，4.5 事後用 2.1 把每個版本在測試集上評估一次，再配合 `model_switch` 算車隊平均 F1、配合 `reconnect` 算追上時間（定義見提案 3.1）。

## 8. 開發時用的假對方

| 模組 | 小項 | 假的對方 |
|---|---|---|
| 聚合 | 2.4 | 隨機產生的權重 |
| 模型倉庫、協調器 | 4.2 | 假車：用 `MemoryTransport` 上傳隨機權重，可以設定晚到、重複上傳 |
| 車端代理 | 4.3 | 假協調器（回固定的狀態）；假 `train_local`（睡幾秒、回傳加了雜訊的權重） |
| 偵測 | 4.3 | 隨機權重的學生；用 POC 的 Car-Hacking 原始檔重播 |
| 傳輸層 | 4.1 | `MemoryTransport` 本身就是測試用的 |
| 資料 | 1.1、1.2 | 不需要 |
| 老師 | 2.2 | 1.1 匯出的 Car-Hacking 報文（D32 起不用 POC 的 MOMENT 特徵快取） |
| 學生 | 2.3 | POC 的窗口；不給知識包也能跑 |
| 車隊部署 | 5.2 | 空容器：只印出設定、睡覺 |
| 故障注入 | 5.3 | 包住 `MemoryTransport`，檢查排程有照時間生效 |
| 量測和結果表 | 4.5 | 用腳本產生的假紀錄 |

## 9. 程式放哪（建議）

| 小項 | 位置 |
|---|---|
| 共用型別 | `canfl/types.py` |
| 2.4 聚合、單機聯邦模擬 | `canfl.fl.aggregate`、`canfl.fl.simulate` |
| 4.2 模型倉庫和協調器 | `canfl.fl.store`、`canfl.fl.coordinator` |
| 4.3 車端代理和偵測 | `canfl.car.agent`、`canfl.car.detector` |
| 4.1 傳輸層、5.3 故障注入 | `canfl.transport`（`memory`、`http`、`faulty`） |
| 1.1、1.2 資料 | `canfl.data`（加 `export`，產生第 1 節的檔案） |
| 2.2 知識包 | `canfl.distill.pack` 改版 |
| 2.3 學生 | `canfl.student.api` |
| 5.2 車隊部署 | `deploy/k8s/` |
| 2.1、4.5 指標和結果表 | `canfl.metrics` |

## 10. 留給各小項決定

| 項目 | 小項 |
|---|---|
| 10 台車的 Non-IID 怎麼分 | 1.1 |
| ROAD 注入版和偽裝版成組切分（D32 起不用訊號） | 1.2 |
| 截止時間、每輪本地 epochs、上傳預留秒數、實驗長度 | 6.1 實測後 |
| HTTP 用什麼框架 | 4.1 |
| 主機二的 Pod 怎麼連到主機一的協調器（主機一的協調器跑在 WSL 裡，要從外面連得到） | 4.1、5.2 |
