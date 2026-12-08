# 實驗 4　留出錄製驗收

使用四段錄製中未用過的 17,112 個正常評估窗，攻擊分數只使用開發集的 760 窗。全域 q99 保留 4,233 個其他錄製的正常校準窗。逐錄製 q99 用各段的獨立校準窗。

| 模型 | 合併 AUROC | 17,112 窗全域 q99 FPR | 17,112 窗逐錄製 q99 FPR |
|---|---:|---:|---:|
| 原 Teacher | 0.976373 | 4.39% | 4.20% |
| 留出 Teacher | 0.910535 | 12.14% | 3.37% |
| B | 0.989055 | 3.78% | 4.26% |
| C | 0.997027 | 1.72% | 3.45% |

## 逐錄製

| 錄製 | 評估／校準窗 | 模型 | 全域 q99 FPR | 逐錄製 q99 FPR | AUROC |
|---|---:|---|---:|---:|---:|
| `ambient_dyno_drive_benign_anomaly` | 1,077／251 | 原 Teacher | 19.68% | 22.93% | 0.892497 |
| `ambient_dyno_drive_benign_anomaly` | 1,077／251 | 留出 Teacher | 31.38% | 2.41% | 0.822900 |
| `ambient_dyno_drive_benign_anomaly` | 1,077／251 | B | 0.37% | 30.08% | 0.997470 |
| `ambient_dyno_drive_benign_anomaly` | 1,077／251 | C | 0.74% | 26.12% | 0.996469 |
| `ambient_dyno_drive_extended_short` | 906／102 | 原 Teacher | 6.29% | 4.75% | 0.971523 |
| `ambient_dyno_drive_extended_short` | 906／102 | 留出 Teacher | 29.36% | 9.05% | 0.828034 |
| `ambient_dyno_drive_extended_short` | 906／102 | B | 4.12% | 9.60% | 0.993487 |
| `ambient_dyno_drive_extended_short` | 906／102 | C | 4.23% | 5.92% | 0.994402 |
| `ambient_highway_street_driving_long` | 12,954／3,240 | 原 Teacher | 1.68% | 1.41% | 0.990023 |
| `ambient_highway_street_driving_long` | 12,954／3,240 | 留出 Teacher | 9.27% | 2.14% | 0.922555 |
| `ambient_highway_street_driving_long` | 12,954／3,240 | B | 4.02% | 1.64% | 0.987872 |
| `ambient_highway_street_driving_long` | 12,954／3,240 | C | 1.31% | 1.61% | 0.998541 |
| `ambient_dyno_drive_extended_long` | 2,175／508 | 原 Teacher | 12.18% | 11.26% | 0.938631 |
| `ambient_dyno_drive_extended_long` | 2,175／508 | 留出 Teacher | 12.55% | 8.78% | 0.916707 |
| `ambient_dyno_drive_extended_long` | 2,175／508 | B | 3.91% | 4.86% | 0.990083 |
| `ambient_dyno_drive_extended_long` | 2,175／508 | C | 3.60% | 2.15% | 0.989376 |

留出 Teacher 減原 Teacher 的合併 AUROC 差為 **-0.065838**。留出 Teacher 的 14,908 個訓練窗與原 Teacher 的 28,909 窗也有資料量差異。攻擊窗沿用開發組，整體 AUROC 描述錄製替換後的結果。新 Student 的 B、C 欄以三種子平均。

執行 commit `fabbd97140b3ddfc9e4ee7402d1bf4ed9338148b`，窗口清單 SHA-256 `7389c0146a8e05dd2193954767cec8d342b96bacc592f2e70d1d1b8216770ce0`。逐窗分數及權重保留於主機二。指標 JSON 可查各模型 q99、逐段誤報數及比例。

[彙整 JSON](summary.json) · [新 Teacher 設定](fold-teacher-config.json) · [新 Teacher 訓練紀錄](fold-teacher-training.json)

## 結果解讀

- 留出 Teacher 的合併 AUROC 從原 Teacher 的 **0.976373** 降至 **0.910535**。以全域 q99 告警，誤報率從 **4.39%** 升至 **12.14%**。逐錄製校準使留出 Teacher 的誤報率降至 **3.37%**。這項對照同時改變錄製覆蓋與 Teacher 的正常訓練資料量。
- 逐錄製校準在 Student 上方向相反。B 的整體誤報率由 **3.78%** 升至 **4.26%**，C 由 **1.72%** 升至 **3.45%**。例如 `benign_anomaly` 由全域改為逐錄製門檻後，B 從 **0.37%** 升至 **30.08%**、C 從 **0.74%** 升至 **26.12%**。同一錄製也可能有校準與評估時段的分數差異。
- B、C 的合併 AUROC 為 **0.989055**、**0.997027**。兩組選模及本項評估共用開發攻擊窗，因此這個比較聚焦於未見正常錄製。固定門檻的實際效果由正常誤報率補充，未見攻擊效果另參見第 3 階段的留一家族評估。

主機二於台灣時間 16:04:24 完成。兩個 Teacher 及 Student 評估程序皆正常退出。由保存的 8 份逐窗分數獨立重算 UID 對齊、全域及逐錄製 q99、誤報數與 AUROC。  
[逐模型指標 JSON](evaluation/) · [留出包 manifest](fold-pack-manifest.json) · [留出訓練與開發資料 manifest](fold-shared-manifest.json)
