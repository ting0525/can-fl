# 正式版老師與學生模型手動訓練 Jupyter Notebooks

本資料夾提供兩份可**逐步執行、即時檢視每一步成果**的 Jupyter Notebook，直接呼叫 `src/canfl/` 裡的正式模組，超參數與流程 100% 對齊定案版本。

## 檔案列表

| 檔案 | 對應正式模型 | 可檢視的每一步成果 |
|---|---|---|
| `01_teacher_formal_training.ipynb` | 定案老師 `scr-data-ep3-s0-20261127`（ModernBERT-base，3 epochs） | ROAD v2 切分統計 → 文字化 `ibg` 與切 4 段預覽 → 15% 整條遮蔽預覽 → 訓練／驗證 NLL 收斂圖 → 8 組輪流遮 Top-5 分數分佈與 `q99` → 測試集整體與 12 類逐類 AUROC |
| `02_student_formal_training.ipynb` | 定案集中式主方法 `Main-M`（FMStudent-M，602,432 參數，排程 T） | 4 塊資料載入與指紋核對 → K 階段知識包檢視 → 單條報文 94 維編碼預覽 → 單一步驟雙路徑 Loss 解剖 → 排程 T 兩階段 Loss 與 `fill/head/fused` 曲線 → A/B 校準融合開發集結果與 CPU 延遲 |

## 使用方式（主機一 WSL 或主機二）

```bash
cd ~/can-fl
# 確認環境有 jupyter 與 matplotlib（若尚未安裝可用 uvx 或在 venv 安裝）
uv run --with jupyter --with matplotlib jupyter lab --no-browser --port 8888
```

## 安全規則

- 兩份 Notebook 預設皆為 **`SMOKE_TEST = True`**（1–2 分鐘快速跑通全部步驟）；要跑完整正式版時，在 Step 0 把 `SMOKE_TEST = False` 即可。
- 輸出權重與紀錄預設寫入 `~/data/can-fl/demo-runs/`，**不會覆蓋**正式 `runs/` 或 `knowledge/` 目錄。
- 學生 Notebook 嚴格只使用開發集（1,760 窗）與校準集（8,334 窗），**不讀取鎖定的測試集（3,090 窗）**。
