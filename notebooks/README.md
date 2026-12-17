# CAN-FL 訓練流程：三份可以單獨交接的 Jupyter Notebook

只要這三份 notebook 加上 **ROAD 資料集**，就能從原始資料一路做完：資料切分 → 老師（ModernBERT）訓練、評估、知識包 → 學生（主方法 main-M）訓練、開發集驗證、測試。不需要 `can-fl` repo 的其他檔案：所有程式都寫在 notebook 裡，是從 `src/canfl` 原封不動抄過來的。

## 需要準備

| 項目 | 說明 |
|---|---|
| ROAD 資料集 | Zenodo 10462796（CC BY 4.0），解壓後要有 `road/ambient/` 和 `road/attacks/`，各自有 `capture_metadata.json` 和 `.log` 檔 |
| GPU | NVIDIA，建議 16 GB（測試用的是 RTX 4060 Ti 16 GB）。02 預設只用顯存的 10/16（`GPU_FRACTION`），老師訓練峰值約 8 GB；顯存小於 16 GB 的卡把 `GPU_FRACTION` 改成 `1.0` |
| Python | 3.11 |
| 套件 | 見下方 |
| 網路 | 第一次跑 02 時會從 Hugging Face 下載 `answerdotai/ModernBERT-base` |

```bash
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
pip install transformers==4.57.6 numpy==1.26.4 matplotlib ipykernel
```

## 執行順序

先在每份的 Step 0 改兩個路徑：`ROAD_DIR`（資料集）和 `WORK_DIR`（輸出，三份要一樣）。

| 順序 | 檔案 | 做什麼 | 輸出（在 `WORK_DIR`） |
|---:|---|---|---|
| 1 | `01_data_preprocessing.ipynb` | 讀 ROAD、標注入報文、v2 切分、切 128 條窗口、匯出各集合 | `data/`：`local`、`dev`、`calibration`、`test`、`public` 五個 `.npz` 和 `manifest.json` |
| 2 | `02_teacher_training.ipynb` | 訓練 ModernBERT 老師、在測試集評估、做 8,192 窗的知識包 | `teacher/`（權重、`config.json`、`train.json`）、`K/all/`（知識包） |
| 3 | `03_student_training.ipynb` | 訓練學生、挑存檔點、定門檻，最後可選擇考測試集 | `student-main-m/`（存檔點、`metrics.json`，考過測試集會有 `test-metrics.json`） |

## 開關（在 Step 0）

| 開關 | 在哪 | 說明 |
|---|---|---|
| `SMOKE_TEST` | 02、03 | `True`（預設）用很少的資料幾分鐘跑通；`False` 正式版。**02 和 03 要一樣** |
| `USE_FINAL_TEACHER` | 02 | `True` 時略過訓練，改用 `FINAL_TEACHER_DIR` 的定案老師（要另外拿到那個資料夾，會比對 SHA256） |
| `USE_PIPELINE_OUTPUTS` | 03 | `False` 時改接主機二的定案資料和定案知識包（只在主機二能用） |
| `RUN_TEST_SET` | 03 | `True` 才會用測試集評估學生。**照事前登記，測試集只在最後考一次** |

- 正式版的輸出資料夾已經存在就停下、不覆蓋；快速測試的資料夾會先清掉再寫。01 的 `data/` 已存在時只比對、不重寫。
- 02 的 Step 4 會用測試集評估老師（定案老師本來就在這 3,090 窗考過）。不想碰測試集就略過 Step 4，Step 5 不依賴它。

## 要多久（RTX 4060 Ti，GPU 閒置時）

| 步驟 | 快速測試 | 正式版 |
|---|---|---|
| 01（第一次要解析原始檔） | 約 1 分鐘 | 約 1 分鐘 |
| 02 Step 3 訓練老師 | 約 2 分鐘（整份 02） | 約 2 小時 15 分鐘 |
| 02 Step 4 評估老師（11,424 窗） | 同上 | 約 40 分鐘 |
| 02 Step 5 知識包（8,192 窗） | 同上 | 約 35 分鐘 |
| 03 學生 12,605 步 | 約 30 秒 | 約 4 分鐘 |

## 跟定案版一不一樣（2026-12-17 在主機二實測）

測試時只放這三份 notebook，用一個沒有 `can-fl` 程式、只裝了上面套件的乾淨 Python 環境，從原始 ROAD 檔跑起：

| 部分 | 結果 |
|---|---|
| 01 資料 | `local`、`dev`、`calibration` 每個陣列跟定案版逐格相同，窗口表和各集合的雜湊全部相同 |
| 02 挑訓練窗、驗證窗 | 雜湊跟正式程式 `run.py train` 完全相同 |
| 02 老師評估（定案老師） | 跟定案完全相同：門檻 5.7730、AUROC 0.9723／0.9510、偵測率 76.9%、誤報 2.50%，12 類各自相同 |
| 02 知識包（定案老師） | 窗口、標籤逐格相同；老師分數最大差 0；特徵相關係數 1.000000；PCA 保留都是 73.6092% |
| 02 重練老師 | 訓練前的驗證損失完全相同（4.109917），之後因 GPU 非確定性慢慢分開 |
| 03 學生（定案的輸入） | 設定、輸入全部相同；前 300 步損失到小數 6 位相同；開發集 AUROC 0.99998（定案 0.99998） |
| 03 學生（接 01＋02 的輸出） | 開發集 AUROC 0.99996、誤報 1.4%（定案 0.99998、1.2%） |
| 03 測試集那一步 | 程式路徑用開發集驗證過能跑；**測試集本身沒有跑** |

GPU 運算有非確定性，同一個種子重練老師或學生，結果只會接近、不會一模一樣；正式程式自己重跑也是這樣。論文的數字以定案紀錄為準。各份 notebook 最後的對照步驟只在主機二（有定案檔）會執行，別台會略過。

## 改了 `src/canfl` 之後

notebook 是由 `scripts/build_notebooks.py` 從 `src/canfl` 產生的。程式有改就在 repo 根目錄重新產生：

```bash
python scripts/build_notebooks.py
```
