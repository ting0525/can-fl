# CAN-FL 專案進度

更新日期為 **2026-11-28**。目前工作分支為 **`2.2-teacher`**，研究主線使用 ROAD v2、ModernBERT Teacher 與規劃中的邊端 Student。

## 目前階段

| 模組 | 狀態 | 成果或下一步 |
|---|---|---|
| ROAD v2 資料與評估 | 已完成 Teacher 所需流程 | 正常錄製按時間塊分組，攻擊錄製整檔分組。[切分紀錄](steps/2.2-13-road-split-v2.md) |
| ModernBERT Teacher | 訓練與比較已完成，準備交接 | 1.5 epochs 三種子結果及 3 epochs 單種子結果已上傳。[Teacher 交接](teacher-handoff.md) |
| 知識蒸餾 | 11/30–12/27，接續項目 | 確認 checkpoint 與公開窗口打分方式，產出新版知識包並驗證 Student 的打分。 |
| Student 集中式訓練 | 12/28–1/10，待知識蒸餾驗收 | 比較有／無蒸餾，建立集中式基準。 |
| Student 聯邦訓練 | 1/11–1/24，待集中式基準 | 單機多車比較 FedAvg 與 FedAvg＋蒸餾。 |
| 補跑與整理 | 1/25–1/31 | 核對模型、設定、逐輪曲線與最終比較表。 |

## Teacher 的主要證據

- **1.5 epochs** 的三種子整體測試 AUROC 為 **0.9480 ± 0.0018**，五類偽裝等權平均為 **0.9064**。校準 q99 門檻的測試偵測率為 **60.4%**，誤報率為 **2.10%**，均為三種子平均。[逐種子與逐類數據](../results/teacher-road-screen/seeds.md)
- **3 epochs** 的 seed 0 在相同 ROAD v2 測試窗口上，整體 AUROC 由 **0.9467** 升至 **0.9723**，五類偽裝等權平均由 **0.9032** 升至 **0.9457**。3 epochs 的跨種子變異與校準 q99 表現仍待驗證。[逐類對照與原始紀錄](../results/teacher-road-screen/ep3-20261127.md)
- 文獻表可查各研究的報告數字、窗口、訓練標籤與評估條件。按 Moriano 規則重算的結果來自較早的 Teacher，最新版 `scr-data` 仍待依該規則重算。[文獻數據](../results/literature/README.md)

## 資料入口

- [實驗結果索引](../results/README.md)｜設定、訓練紀錄、評估指標與歷次重算。
- [實驗步驟](steps/)｜資料切分、模型對照、篩選及重現方式。
- [說法與證據](claims/README.md)｜論文論點、依據與限制。
- [實作規劃](implementation-plan.md)｜模組規劃與介面設計。已完成的實驗以此進度頁與結果檔為準。
