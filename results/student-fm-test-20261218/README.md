# 2.3-14 集中式 FM 引導 Student 測試集（12/18，只跑一次）

事前登記、執行紀錄和完整表格：[docs/steps/2.3-14-student-fm-centralized-test.md](../../docs/steps/2.3-14-student-fm-centralized-test.md)。程式：`scripts/student_fm_test.py`。

| 檔案 | 內容 |
|---|---|
| `lock.json` | 開跑前的鎖定檔：93 個 checkpoint、設定、校準檔、老師參考分數、ROAD 中繼資料和程式的 sha256（本檔 sha256 `d5356cba…`） |
| `dryrun-dev-result.json` | 同一支程式只用開發集的試跑（`run --smoke`），跟訓練紀錄的差全部是 0 |
| `test-result.json` | 正式測試：每個模型的測試指標、留一類結果、13 段偽裝錄製的 Moriano 結果，`summary` 有種子平均、配對差和兩項判定 |
| `run.log` | 正式執行的紀錄（563 秒） |

逐窗分數（`scores/*.npz`）只在主機二 `~/data/can-fl/student-road/runs/student-fm-guided-20261129/T-test-20261218/result/`，不進 git。

## 重點

| 指標（3 種子） | 只填空 S1 | 主方法 | 真實標籤 C | 老師 |
|---|---|---|---|---|
| 10 類 macro AUROC | 0.921 | **0.999** | 0.995 | 0.983 |
| 偽裝 5 類（含冷卻液） | 0.863 | 0.910 | 0.895 | **0.946** |
| q99 偵測率／誤報率 | 29.7%／1.6% | **95.2%／0.9%** | 95.2%／2.8% | 76.9%／2.5% |
| 沒看過的攻擊（6 家族平均） | — | 0.935（5 種子） | 0.913 | — |
| Moriano 規則（測試 5 段） | 0.957 | 0.765 | 0.830 | 0.970 |

兩項判定都通過：開發到測試的落差 0.0006（≤ 0.021）；沒看過的攻擊，主方法 − C ＝ +0.026（≥ −0.01）。
