# 介面規格

> **狀態：參考用的初稿**（2026-11-04，Claude 寫）。規劃改成 6 個 Part 之後（D27），介面不再是獨立小項，用到時在各小項定稿：第 1 節在 1.1、第 2 節在 2.2、第 3 節在 2.3、第 4 節在 2.4、第 5 節在 4.2、第 6 節在 5.2、第 7 節在 4.5。
> 依據：`docs/proposal.md` 第 3、4、6 節，決策 D25（研究問題與對照組）、D26（指標與實驗情境）。
>
> **D32（2026-11-06）之後這份有多處過時**，寫的還是 POC 的做法：每 10 ms 訊息數和 ROAD 訊號值（第 1、10 節）、MOMENT 老師和軟標籤＋溫度蒸餾（第 2、3、8 節）、`StudentLSTM` 和輸入標準化 buffer（第 0、3、4 節）、每 10 ms 判斷和「超過 10 ms 算漏掉」（第 3、7 節）。現在的做法以 D32 和 `docs/implementation-plan.md` 為準：輸入是報文序列（ID＋位元組＋時間間隔），老師是 ModernBERT 遮蓋填空的異常分數，學生是小 Transformer，每個窗口判斷一次，延遲目標待討論。**平台的部分（第 5、6 節，第 7 節的事件格式）不受影響。** 各節在對應小項定稿時改寫。
>
> **2027-01-01：第 0、4、5、6、7 節照實作定稿**（模組 4.1、4.2、4.3a、5.3；紀錄在 `docs/steps/4.1-1-platform.md`）。第 1～3、8、10 節還是舊稿，衝突時以定稿的這幾節為準。

模組之間只靠這 7 個介面溝通。介面定好，每個模組都能用「假的對方」（第 8 節）各自開發，最後用最小幅度的修改串起來。

## 0. 共通約定

| 項目 | 約定 |
|---|---|
| 權重 | `Weights = dict[str, np.ndarray]`（float32），鍵是學生模型 `FMStudent.state_dict()` 的名字 |
| 檔案 | 一律 npz。說明資料放在 `meta` 這個鍵，內容是 JSON 字串。寫檔時鍵照名字排序，所以同樣的內容會寫出一樣的位元組，一個版本只有一個檢查碼 |
| 時間 | unix 秒（float）。主機一、主機二都要開 NTP 校時 |
| 標籤 | `y` 存五類索引：0 normal、1 dos、2 fuzzy、3 gear、4 rpm（ROAD 在 1.2 定）。學生學二分類，`y != 0` 就是攻擊（D23） |
| 編號 | 車用 `scripts/student_fm_cars.json` 的名字（`car1_road_A`…）；輪次 `round` 從 0 起；模型版本 `version` 從 0 起，v0 是初始模型。單機模擬（2.3-25）的輪次從 1 起，所以模擬的第 1 輪就是平台的第 0 輪 |
| 檢查碼 | sha256，由模型倉庫算好放在平台 API 的回應裡，車端下載後核對 |
| 共用型別 | 放在 `canfl/types.py`：`Weights`；`TrainConfig(share, scores)`＝這一輪練自己幾成的窗、要不要加知識包的分數；`TrainResult(weights, n_held, n_trained, done, train_s, loss)`，`done`＝這一輪的步數做了幾成 |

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

## 3. 訓練和偵測（車端）

> 2027-01-01 照寫好的程式重寫。原本的 `init_weights`、`train_local`、`score`（每 10 ms 一格、五類機率）是 D32 以前的做法，沒有用到。

`Weights`＝學生模型 `state_dict` 的每個陣列。車端只讀自己的資料夾（第 6 節）。

**訓練**：`canfl.car.trainer.StudentTrainer(資料夾, 種子).train(權重, 第幾輪, TrainConfig)`，回傳 `TrainResult`。算的東西全部呼叫單機模擬的 `fm_fed.one_round`，所以跟模擬逐位元一樣。

**偵測是另一個程式**（`python -m canfl.car.detector run --config detector.yaml`），綁在別的核心上。

| 步驟 | 誰做 | 做什麼 |
|---|---|---|
| 交接 | 訓練的程式，`detector.Calibrator` | 每拿到一版新的全域模型，先用自己的校準窗算好對齊（A 半的第 50、99 百分位）和門檻（B 半的第 99 百分位），跟權重寫成一個檔 `v<版本>.npz`，再改名。算法跟打分的程式一樣（`gates.fuse`、`gates.q99`） |
| 換模型 | 偵測的程式，`detector.Judge` | 兩窗之間看有沒有新的檔，有就整份換掉。所以新的模型一定配自己的門檻 |
| 重播 | `detector.Stream` | 這台車自己的行車紀錄，照原本的速度一遍一遍播；錄製中間有洞的地方接起來播，不空等（`joints` 記有幾處）。同一個 ID 隔多久用錄製時算好的，跟訓練時一樣 |
| 判斷 | `detector.Judge(一窗)` | 填空分數；這一版練過知識包的話，再加第二個分數。各自對齊、取最大值，超過門檻就是警報 |
| 來不及 | `detector.replay` | 每一窗到的時間在開始時就定好，程式慢了也不會往後延；換模型的時間也算在等待裡。輪到的時候已經等超過 `max_wait_s`（1 秒）就不判斷，記成漏掉。結束的那一刻以前到的每一窗都要有帳 |

## 4. 聚合函式（聚合 → 協調器）

`canfl.fl.aggregate`，只用 numpy。

```python
def aggregate(updates: list[tuple[Weights, int]]) -> Weights:
    """updates 是 (權重, n_held)。每個鍵依 n_held 加權平均（D25）。updates 不能是空的。"""
```

更新照「設定裡車的順序、輪次」排好再加總，不管誰先到，所以同樣的更新一定算出同樣的模型。算法和順序都跟單機模擬（`fm_fl.average`）一樣。一筆更新都沒有的情況由協調器處理（第 5 節）。

## 5. 平台 API（協調器 ↔ 車端代理）

Python 內建的 HTTP 伺服器，不用框架。沒有登入、沒有加密，只能在實驗室的封閉網路裡用。

| 呼叫 | 方向 | 內容 |
|---|---|---|
| `POST /heartbeat` | 車 → 雲 | JSON：車號、實驗名稱、種子、在用的版本；回傳目前的狀態。讀輪次和心跳合成一個呼叫 |
| `GET /models/{version}`、`GET /packs/{pack_id}` | 雲 → 車 | 下載 npz。伺服器的其他檔案都拿不到 |
| `POST /updates` | 車 → 雲 | 一個 npz：權重＋`meta`（`car`、`run`、`seed`、`round`、`base_version`、`n_held`、`n_trained`、`done`、`train_s`、`loss`）；回傳收或不收 |
| `POST /alerts` | 車 → 雲 | 偵測到攻擊：車、時間、分數。只記錄，不影響訓練 |
| `GET /state` | 監看程式 | 跟心跳一樣的狀態，但不算任何一台車的心跳 |

```json
// heartbeat 送出
{"car": "car1_road_A", "run": "full-s0", "seed": 0, "in_use_version": 4}
// heartbeat 回傳（狀態）
{"run": "full-s0", "status": "running",
 "round": 5, "version": 5, "seconds_left": 41.3,
 "model": {"version": 5, "url": "/models/5", "sha256": "...", "scores": false},
 "pack": {"id": "K-all", "url": "/packs/K-all", "sha256": "..."},
 "train": {"share": 0.3, "scores": false, "first_round": 0},
 "check_version": true, "adaptive_work": true, "heartbeat_s": 2}
// updates 回傳
{"accepted": false, "reason": "stale"}
```

- `model.scores`：這一版有沒有練過知識包的分數。沒有的話，偵測不能用第二個分數。跟 `train.scores`（這一輪要不要練）不一樣：第一個加知識包的輪次，手上的模型還沒練過。
- `train.first_round`：這一場從第幾輪開始。車子第一次訓練以前，先把前面那幾輪會抽到的窗和遮蓋抽過、丟掉，後面練的窗才會跟從頭跑的模擬一樣。
- `status`：`waiting`（還沒到齊）、`running`、`finished`。`seconds_left` 是這一輪和整場剩下的時間裡比較短的那一個；兩個都沒有限制就是 null。
- `reason`：`ok`、`stale`、`duplicate`、`finished`、`unknown_car`（車名、實驗名稱或種子不是這一場的）、`invalid`（檔案壞掉、形狀不對、權重裡有 NaN、輪次或版本對不上、窗數跟車隊的檔不一樣、實驗還沒開始）。
- 伺服器自己出錯（例如硬碟滿了、已經公布的模型讀不到）回 500，整場實驗就此作廢，之後每個呼叫都失敗，不會從寫到一半的狀態接著算。
- 更新傳到一半斷線，伺服器不回答，車子就會再送一次。

指令是「狀態」不是「事件」：伺服器不主動推，車定時讀狀態，斷線回來讀一次就能跟上。

### 協調器的規則

| 情況 | 處理 |
|---|---|
| 開始 | 設定裡的車**同時都在線**才開始，在那之前是 `waiting`，也不收更新 |
| 開一輪 | 輪次 r、版本 v，截止時間＝開始時間＋`deadline_s`（加知識包的輪次可以另外給 `deadline_scores_s`） |
| 收到更新 | `check_version` 開：**只收 `round == r` 的**，其他回 `stale`。關：只要實驗還在跑都收，包括從舊版本訓練出來的 |
| 同一台車、同一個訓練輪次的第二筆 | 回 `duplicate`，整場實驗只算一次。伺服器收了、但回覆在路上不見時，車子會再送，這時可能已經換輪。`check_version` 關的時候，同一台車晚到的舊更新和這一輪的新更新是不同的兩筆，都會算進去 |
| 剛好在截止那一刻才到 | 以協調器收到的時間為準，截止前收到就算 |
| 結束一輪 | 截止時間到，或所有在線的車都交了**這一輪**的更新。有更新就 `aggregate` 出 v+1；一筆都沒有就版本不變，直接開 r+1。`wait_deadline` 開：一定等到截止時間，不提早結束（4.4-3） |
| 等全部到齊（參考組） | 沒有截止時間，等所有的車都交了才結束；離線的車會卡住整個車隊，這正是要比的 |
| 在線判斷 | 超過 3 次心跳間隔沒收到心跳就算離線 |
| 知識包 | `round >= scores_from` 的輪次，`train.scores` 是 true |
| 寫檔失敗 | 整場作廢、停下來 |
| 實驗結束 | 做完 `rounds` 輪，或到 `max_time_s`，狀態回 `finished`。`max_time_s` 到的時候，有截止時間的組把已經收到的平均掉；等全部到齊的組，到齊了才平均。每台車拿到最後一版以後，用心跳說「知道了」（`done`），伺服器才關；最多等 `--linger-s` 秒（預設 120） |

### 車端代理的規則

| 情況 | 處理 |
|---|---|
| 心跳 | 自己一條執行緒。下載、載入、訓練都不會擋住它。下載完發現狀態又變了，就照新的狀態重新決定 |
| 狀態的版本比手上新 | 下載、核對 sha256、載入後一次切換。檢查碼不對就當成沒連上，再抓一次 |
| 這一輪還沒練過 | 從狀態的版本開始訓練。`adaptive_work` 開：時間上限＝剩下秒數－收到狀態以後已經花掉的－上傳預留，時間快到就停在當下那一步；連一步都來不及（用上一次量到的一步要多久估）就跳過這一輪。關：做完全部步數 |
| 訓練到一半輪次換了 | `check_version` 開：放棄，下載新模型重來。關：照樣做完上傳 |
| 手上的狀態已經過了那一輪的截止時間 | 不下載、不開工，等下一次心跳（下載很慢、或心跳斷了的時候會遇到） |
| 連不上 | 訓練照常；上傳一直重試到連得上，或這一輪已經沒有人要（記 `upload_given_up`）。連回來那一刻記 `reconnect`。超過 `patience_s` 都連不上就結束 |
| 實驗結束 | 拿最後一版、等背景的工作停下來、告訴伺服器，才離開。這時候斷線就一直試，大約兩分鐘（`farewell_s`；最後一次呼叫自己的逾時另外算）。背景出過錯就用錯誤結束 |
| 更新被退回 `invalid` 或 `unknown_car` | 用錯誤結束。安靜地等下去的話，等全部到齊的那一輪永遠不會結束 |
| 伺服器不是這一場的 | 直接結束，不會混進別的實驗 |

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
# 連不上、逾時、伺服器錯誤一律丟 ConnectionError，由車端代理處理
```

| 實作 | 用途 |
|---|---|
| `canfl.transport.memory.MemoryTransport` | 測試用，直接呼叫同一個程序裡的協調器 |
| `canfl.transport.http.HttpTransport` | 實驗用 |
| `IoTtalkTransport`（4.6） | 最後才做，只換控制訊息，大檔案照走 HTTP |

**故意製造的斷線在 4.4-3 用（使用者 1/2 決定加回來）；晚到、慢車還是先不用，程式和測試留著。** 它不在車端的傳輸層做，改在伺服器收到呼叫的地方做（`canfl.fl.faulty.FaultyCoordinator`，5.3）：故障和它的輪次用同一把鎖一起判斷，才不會剛好在換輪的時候錯開。車端看到的就是連線斷掉或很慢，不知道是注入的。

### 模型倉庫（4.2）

每次實驗一個資料夾：`models/v{版本}.npz`（每個版本都留，事後評估用）、`updates/r{收到時的輪次}-{車}-from-r{訓練的輪次}.npz`、`coordinator.jsonl`、`config.json`。先寫暫存檔再改名，已經有的檔不覆蓋。

## 6. 部署和實驗設定（車隊環境 → 車端代理、協調器）

**車隊的檔案**：`python -m canfl.fleet.export` 產生，每台車只拿自己的資料夾。

| 檔案 | 內容 |
|---|---|
| `fleet.json` | 有哪些車、窗數、來源的雜湊、知識包和第 0 版模型的 sha256 |
| `cars/<車>/` | `car.json`（車名、編號、ID 對照表、模型大小、下面兩個檔的 sha256）、`local.npz`、`calibration.npz`，都只有這台車的窗 |
| `packs/<編號>.npz` | 知識包：窗＋老師模型的逐訊息分數 |
| `init/seed<s>.npz` | 第 0 版模型，跟單機模擬同一個種子的一樣 |
| `init/round<r>.npz` | 有寫 `--later` 才有：單機模擬第 r 輪的全域模型，給從中間接著跑的實驗 |

伺服器和車端啟動時都先核對 sha256，拿錯檔就不啟動。ROAD 只限學術使用：這些檔只留在實驗室的機器，不進 Git。

**車端**：每台一份，`python -m canfl.car --config car.yaml`。

```yaml
run: full-s0
car: car1_road_A
server: http://server:8000
data: /data/car                 # 這台車自己的資料夾，別的都不給
seed: 0
log: /logs/car1_road_A.jsonl
threads: 1                      # CPU 執行緒數。要跟單機模擬逐位元比較，兩邊要一樣
device: cpu
reserve_s: 5                    # 弱設備少做時，留給上傳的秒數
patience_s: 900                 # 這麼久都連不上伺服器就結束，不會一直掛著
models: /dev/shm/can-fl/run1    # 交接給偵測的資料夾，要是新的；不寫就不交接。放記憶體，不要放 SD 卡
```

**偵測**：每台一份，`python -m canfl.car.detector run --config detector.yaml`。用 `taskset` 綁在跟訓練不同的核心上。

```yaml
data: /data/car                 # 跟訓練的程式同一個資料夾
models: /dev/shm/can-fl/run1
out: /logs/detector             # 結束才寫：windows.npz（每一窗一列）、detector.json
threads: 2
seconds: 600                    # 跑幾秒；或寫 until: <檔名>，那個檔出現就結束（一開始不能已經有）
max_wait_s: 1.0
```

只偵測、不訓練的時候，用 `python -m canfl.car.detector prepare` 做一次交接的檔。

**協調器**：每次實驗一份，`python -m canfl.fl --config run.yaml --out runs/<run>`。只要 numpy 和 pyyaml，不用 torch。

```yaml
run: full-s0
fleet: /data/fleet
pack: K-all                     # null＝不蒸餾
seed: 0
start: null                     # 接著模擬跑：init/round50.npz（`canfl.fleet.export --later` 匯出的）
first_round: 0                  # 那個模型已經練了幾輪，要跟檔案裡寫的一樣。只能在加知識包以前接
rounds: 60                      # 總共到第幾輪，不是再跑幾輪
scores_from: 50                 # 第幾輪（從 0 算）起加知識包的分數
share: 0.30
deadline_s: 120                 # 實測後定；null＝等全部到齊
deadline_scores_s: 240          # 加知識包的那幾輪，工作量約兩倍；不寫就跟 deadline_s 一樣
wait_deadline: false            # true＝一定等到截止時間才平均，在線的車都交了也不提早
check_version: true
adaptive_work: true
heartbeat_s: 2
max_time_s: null
faults: /config/faults-s0.json  # 故障排程；沒有就不注入故障
```

**故障排程**有兩種，輪次都從 0 算，同一個種子產生同一份。

**一、一段一段斷線**：`canfl.fleet.faults.stretches(車, 輪數, 種子)`，4.4-3 用的。單機模擬可以照著做，所以能逐位元比。

```json
{"seed": 0, "rounds": 60, "cut": "upload", "away": 18, "stretches": 4,
 "offline": {"car1_road_A": [4, 5, 6, 7, 8, 9, 15, 32, "…"]}, "late": {"car1_road_A": []}, "slow": []}
```

- 每台車離線的輪數一樣多（60 輪裡 18 輪），拆成 4 段；每段至少 1 輪，兩段之間至少隔 1 輪，第 1 輪一定在線。段的長短、位置各自均勻抽，每台車自己抽自己的。
- `"cut": "upload"`：一段的第一輪，車子照常拿到模型、練滿，**第一次上傳這一輪的更新時才斷**，那一份就送不到。之後到這一段結束，心跳和上傳全部失敗。這樣車子在離線前練了什麼只看排程，不看那台機器多快。
- 兩邊共用的換算都在 `faults.py`：`work`（哪幾輪白練、哪幾輪不做）、`arrived`（每一輪誰的更新算數）、`in_use`（每一輪車上在用第幾輪拿到的模型）、`learned_in`（哪一輪起全域模型學過老師教的分數）。

**二、每一輪各自抽**：`canfl.fleet.faults.plan(車, 輪數, 種子)`，還沒用過。

```json
{"seed": 0, "rounds": 60, "share_offline": 0.3, "share_late": 0.2,
 "offline": {"car1_road_A": [2, 9, 10]}, "late": {"car1_road_A": [4]},
 "slow": ["car2_road_B", "car5_bench_other"]}
```

- `offline`：伺服器在那一輪的時候，這台車的心跳和上傳全部失敗。
- `late`：這台車**為那一輪練的更新**，要等伺服器關掉那一輪才送到。心跳照常。
- `slow`：整場都給比較少 CPU 的車。程式不會讓它變慢，要由開車的人（K8s 的 CPU 上限）照著設。
- **2027-01-01 的規劃改成照輪次排，不照秒排（原本 D31 是照秒）**：三組每一輪花的時間不一樣，照輪次排，三組才會在同樣的輪次少掉同樣的車。
- 三組的起始種子一樣，但訓練被中斷以後，用掉的窗和亂數不會退回去。所以有故障的時候，三組不保證每一輪練到同樣的窗。

## 7. 紀錄格式（協調器、車端代理 → 實驗工具）

JSON Lines，一行一筆事件。共同欄位：`t`（unix 秒）、`mono`（這台機器開機以來的秒數，不會因為校時跳動；同一台機器上的程式用同一個）、`src`（`coordinator` 或車號）、`event`；車的紀錄另外有 `run`。

| event | 誰寫 | 其他欄位 |
|---|---|---|
| `run_start` | 協調器 | 完整的實驗設定 |
| `round_start` | 協調器 | `round`、`version`、`deadline` |
| `update` | 協調器 | `car`、`round`（收到時的輪次）、`base_round`（訓練的輪次）、`accepted`、`reason`、`n_held`、`n_trained`、`done`、`train_s`、`loss`、`bytes` |
| `aggregate` | 協調器 | `round`、`new_version`（沒有更新時是 null）、`cars`、`base_rounds` |
| `car_online`、`car_offline` | 協調器 | `car`、`round` |
| `fault_plan`、`fault` | 協調器 | 整份排程；每一次注入的 `kind`（`offline`、`late`）、`car`、`round`；離線的另外有 `at`（`upload`＝第一次上傳的時候斷的、`round`＝這一輪一開始就連不上），晚到的有 `held_s`（被扣住幾秒） |
| `run_end` | 協調器 | `reason`、`rounds` |
| `reconnect` | 車 | `offline_s` |
| `model_switch` | 車 | `from_version`、`to_version`、`download_s`、`load_s` |
| `pack` | 車 | `id`、`bytes`、`download_s`、`load_s`：拿到知識包的那一次 |
| `calibrated` | 車 | `version`、`seconds`、`threshold`：算好一版模型的對齊和門檻，交給偵測 |
| `train_done` | 車 | `round`、`base_version`、`n_held`、`n_trained`、`done`、`train_s`、`loss`、`abandoned`；放棄的那一次只有 `round`、`base_version`、`train_s`、`abandoned` |
| `upload` | 車 | `round`、`accepted`、`reason`、`upload_s` |
| `upload_given_up` | 車 | `round`：練好了但一直送不出去，後來那一輪已經沒有人要，自己丟掉 |
| `end` | 車 | `version`：正常結束時在用的版本 |
| `usage` | 車、協調器 | 程式結束時寫一次：`cpu_s`（用掉的 CPU 秒數）、`max_rss_mib`（記憶體最高用量）。在容器裡另外有 `pod_cpu_s`、`pod_peak_mib`、`pod_received_mib`、`pod_sent_mib`，算的是整個容器 |

偵測的程式不寫這個檔，結束時才寫自己的：`windows.npz`（每一窗：當時的版本；該到、輪到、做完的時間，漏掉的沒有做完；分數；警報）和 `detector.json`（開始的時間、換了哪幾版、用哪幾顆核心、用量）。`scripts/detector_report.py` 配上車的紀錄，分成訓練中、校準中、其他來算。警報先不送伺服器。

**偵測率和 AUROC 不在實驗中算**：模型倉庫留著每個版本，事後把每個版本在模擬考上評估一次，再配合 `model_switch`、`reconnect` 算每台車幾秒追上。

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
| 2.4 聚合、單機聯邦模擬 | `canfl.fl.aggregate`、`canfl.student.fm_fed` |
| 4.2 模型倉庫和協調器 | `canfl.fl.store`、`canfl.fl.coordinator` |
| 4.3 車端代理、訓練和偵測 | `canfl.car.agent`、`canfl.car.trainer`、`canfl.car.detector` |
| 4.1 傳輸層、5.3 故障注入 | `canfl.transport`（`memory`、`http`）、`canfl.fl.server`、`canfl.fl.faulty`、`canfl.fleet.faults` |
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
| 主機二的 Pod 怎麼連到主機一的協調器（主機一的協調器跑在 WSL 裡，要從外面連得到） | 4.1、5.2 |
