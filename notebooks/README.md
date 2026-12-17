# CAN-FL 訓練流程 Jupyter Notebooks（資料 → 老師 → 知識包 → 學生）

3 份 Notebook 依序串接，從原始 ROAD 資料一路做到學生主方法 main-M 的開發集結果。每一步都呼叫正式程式（`canfl.student`、`canfl.teacher`），設定跟定案版一樣；每份最後一步會跟主機二上的定案檔對照。

## 執行順序

| 順序 | 檔案 | 讀入 | 輸出（在 `~/data/can-fl/demo-runs/nb-pipeline/`） | 對應的正式程式 |
|---:|---|---|---|---|
| 1 | `01_data_preprocessing.ipynb` | 原始 ROAD（`~/data/can-fl/raw/road/`） | `shared/`（`local.npz`、`dev.npz`、`calibration.npz`、`manifest.json`） | `prepare.prepare_shared`、`followup_packs.expanded_local` |
| 2 | `02_teacher_training.ipynb` | ROAD v2 窗口表 | `teacher/`（老師權重、`config.json`、`train.json`）、`K/all/`（8,192 窗無標籤知識包） | `run.py train`、`fm_pack.build` |
| 3 | `03_student_training.ipynb` | 01 的 `shared/`＋02 的 `K/all/` | `student-main-m/`（存檔點、`dev-step-*.npz`、`config.json`、`metrics.json`） | `fm_train.train`（main、M、msg32、排程 T） |

## 開關

| 開關 | 在哪 | 說明 |
|---|---|---|
| `SMOKE_TEST` | 02、03 | `True`（預設）幾分鐘跑通；`False` 正式版。**02 和 03 要設成一樣**，03 才找得到知識包 |
| `USE_FINAL_TEACHER` | 02 | `False`：Step 4、5 用 Step 3 剛練的老師；`True`：略過訓練，改用定案老師 `scr-data-ep3-s0-20261127`（會比對 SHA256，只有主機二有） |
| `USE_PIPELINE_OUTPUTS` | 03 | `True`：接 01、02 的輸出；`False`：接主機二的定案資料和定案知識包 |

- 正式版的輸出資料夾已經存在就停下，不覆蓋；快速測試的資料夾（`*-smoke`）會先清掉再寫。01 的 `shared/` 已存在時只比對、不重寫。
- 所有輸出都在 `demo-runs/nb-pipeline/`，不動正式的 `runs/`、`knowledge/`。

## 跟定案版一不一樣（2026-12-17 在主機二實跑）

| 部分 | 結果 |
|---|---|
| 01 `shared/` | `local.npz`、`dev.npz`、`calibration.npz` 每個陣列跟定案版逐格相同，manifest 的雜湊全部相同 |
| 02 挑窗口 | 訓練窗順序、選存檔點的 300 窗，雜湊跟正式程式 `run.py train` 算出來的完全相同 |
| 02 老師評估（定案老師） | 跟定案參考值完全相同：門檻 5.7730、AUROC 0.9723／0.9510、偵測率 76.9%、誤報 2.50%，12 類各自相同 |
| 02 知識包（定案老師） | 窗口、標籤逐格相同；老師分數最大差 0；特徵 32 維每維相關係數 1.000000（平均差 0.00001）；PCA 保留都是 73.6092% |
| 02 Step 3 重練老師 | 做法相同，結果只會接近：訓練前的驗證損失完全相同（4.109917），之後 GPU 運算的非確定性讓數字慢慢分開。第 400 步驗證損失：定案 1.8003、notebook 1.8164、**正式程式重跑 1.8289**（偏得更多），所以差異不是 notebook 造成的。要拿定案老師往下做，設 `USE_FINAL_TEACHER = True` |
| 03 學生（定案的輸入） | 設定、輸入全部相同；前 300 步的損失跟定案版到小數 6 位相同，之後一樣因為 GPU 非確定性分開。合併 AUROC：定案 0.99998、notebook 0.99978、正式程式重跑 0.99993；挑到的存檔點三者都不同（12,221／12,349／10,941） |
| 03 學生（接 01＋02 的輸出） | 合併 AUROC 0.99993、誤報 0.8%，在同樣的範圍內 |

同一個種子重跑不會一模一樣（`docs/hosts.md`、D39），連正式程式自己重跑也一樣，所以論文的數字還是以定案的紀錄為準。跑過的 notebook（含輸出）在主機二 `~/data/can-fl/demo-runs/nb-verify-20261217/executed/`。

## 測試集

- 03 只用開發集（1,760 窗）和校準集（8,334 窗），不碰測試集（3,090 窗）。
- **02 的 Step 4 會用測試集評估老師**（定案老師本來就在這 3,090 窗上考過，參考值在 `results/student-road-d25-20261129/stage4/teacher-test-reference.json`）。不想碰測試集就略過 Step 4，Step 5 不依賴它。

## 怎麼開

主機二（定案檔都在這台，對照步驟才會執行）：從筆電先跑 `bash scripts/host2_sync.sh` 複製程式，再在主機二：

```bash
cd ~/can-fl
uv run --with jupyter --with matplotlib jupyter lab --no-browser --port 8888
```

主機一：`cd ~/can-fl && git pull` 後用同一行指令。**WSL 在 SSH 登出後會關（D15）**，正式版要跑好幾個小時，請在主機一本機開的 WSL 視窗裡啟動，或用 `scripts/host1_job.sh start jupyter '<上面那行>'`。主機一沒有定案檔，對照步驟會略過。

正式版大約要多久（主機二 RTX 4060 Ti）：

| 步驟 | 時間 |
|---|---|
| 01 | 讀資料、寫檔，約 30 秒（報文已經快取過） |
| 02 Step 3 訓練老師 | 約 2 小時 15 分鐘 |
| 02 Step 4 評估（11,424 窗） | 約 40 分鐘 |
| 02 Step 5 知識包（8,192 窗） | 約 35 分鐘 |
| 03 學生 12,605 步 | 約 4 分鐘（GPU 閒置時） |
