# CAN-FL 正式版一條龍手動訓練 Jupyter Notebooks

本資料夾提供 **3 份依序串接**的 Jupyter Notebook，讓你從原始 ROAD 資料集一路手動執行並檢視每一步成果，完成資料前處理、正式版老師模型、K 階段無標籤知識包與正式版學生模型（`Main-M`）的訓練與驗證。

## 執行順序與分工

| 順序 | 檔案 | 讀入 | 輸出（存於 `~/data/can-fl/demo-runs/nb-pipeline/`） |
|---:|---|---|---|
| **1** | `01_data_preprocessing.ipynb` | 原始 ROAD 錄檔（`~/data/can-fl/raw/road/`） | `shared/`（`local.npz`、`dev.npz`、`calibration.npz`、`manifest.json`） |
| **2** | `02_teacher_training.ipynb` | ROAD v2 視窗表（承接 01） | `teacher/best/`（老師權重）＋ `K/all/`（8,192 窗無標籤知識包：`windows.npz`、`fm_scores.npz`、`fm_feat_msg32.npz`） |
| **3** | `03_student_training.ipynb` | `01` 的 `shared/` ＋ `02` 的 `K/all/` | `student-main-m/`（各 checkpoint 與開發集評估結果） |

## 啟動方式（主機一 WSL 或主機二）

```bash
cd ~/can-fl
git pull
uv run --with jupyter --with matplotlib jupyter lab --no-browser --port 8888
```

## 安全與彈性開關

- **快速驗證 vs 正式全量**：`02` 與 `03` 預設皆為 `SMOKE_TEST = True`（2–3 分鐘跑通整條流程）；要跑完整正式版時，把兩份的 `SMOKE_TEST` 改成 `False` 即可。
- **不覆蓋正式目錄**：所有輸出皆寫入 `~/data/can-fl/demo-runs/nb-pipeline/`，絕不動到正式 `runs/` 或 `knowledge/`。
- **自由切換既有定案檔**：
  - `02` 的 Step 5 提供 `USE_TRAINED_TEACHER_FOR_PACK` 開關（`True` 用剛練完的老師；`False` 用已定案老師 `scr-data-ep3-s0-20261127`）。
  - `03` 的 Step 0 提供 `USE_PIPELINE_OUTPUTS` 開關（`True` 接 `01`/`02` 輸出；`False` 改接主機二既有正式目錄）。
- **測試集保護**：`03` 學生 Notebook 嚴格只使用開發集（1,760 窗）與校準集（8,334 窗），不讀取鎖定的測試集（3,090 窗）。
