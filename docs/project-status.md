# CAN-FL 專案進度

更新日期為 **2026-11-30**。預設分支 **`main`** 收錄現行 ROAD v2、ModernBERT Teacher 與邊端 Student 的實驗紀錄。

## 目前階段

| 模組 | 狀態 | 成果或下一步 |
|---|---|---|
| ROAD v2 資料與評估 | 已完成 Teacher 所需流程 | 正常錄製按時間塊分組，攻擊錄製整檔分組。[切分紀錄](steps/2.2-13-road-split-v2.md) |
| ModernBERT Teacher | 訓練與比較已完成，準備交接 | 1.5 epochs 三種子結果及 3 epochs 單種子結果已上傳。[Teacher 交接](teacher-handoff.md) |
| 知識蒸餾 | 第 0–4 階段均已完成 | 72 個 Student 訓練與一次保留測試完成。混合包蒸餾 B 的偽裝五類 AUROC 0.9505 ± 0.0278，整體 0.9814 ± 0.0096，q99 誤報率 2.00%、偵測率 88.60%。[正式結果](../results/student-road-d25-20261129/stage4/README.md) |
| Student 集中式訓練 | 2.3-11 集中式階段完成（開發集），等使用者確認聯邦學習設定 | FM 引導的主方法（填空＋FM 分數＋FM 特徵、不看標籤的知識包）選定 M 大小。開發集 AUROC 0.9999，比無 FM 的 S1 高 0.070；沒見過的攻擊家族 0.943（S1 0.911、真實標籤 C 0.913）；換錄製誤報 3.22%。[結果](../results/student-fm-guided-20261129/README.md) · [執行紀錄](steps/2.3-12-student-fm-guided-centralized.md) |
| Student 聯邦訓練 | 1/11–1/24，待集中式基準 | 單機多車比較 FedAvg 與 FedAvg＋蒸餾。 |
| 補跑與整理 | 1/25–1/31 | 核對模型、設定、逐輪曲線與最終比較表。 |

## Teacher 的主要證據

- **1.5 epochs** 的三種子整體測試 AUROC 為 **0.9480 ± 0.0018**，五類偽裝等權平均為 **0.9064**。校準 q99 門檻的測試偵測率為 **60.4%**，誤報率為 **2.10%**，均為三種子平均。[逐種子與逐類數據](../results/teacher-road-screen/seeds.md)
- **3 epochs** 的 seed 0 在相同 ROAD v2 測試窗口上，整體 AUROC 由 **0.9467** 升至 **0.9723**，五類偽裝等權平均由 **0.9032** 升至 **0.9457**。三種子開發集 10 類 macro AUROC 為 **0.993333 ± 0.000426**，seed 1、2 皆高於 0.9757。三個校準 q99 已取得。[逐類對照](../results/teacher-road-screen/ep3-20261127.md) · [三種子確認](../results/student-road-d25-20261129/README.md)
- 文獻表可查各研究的報告數字、窗口、訓練標籤與評估條件。按 Moriano 規則重算的結果來自較早的 Teacher，最新版 `scr-data` 仍待依該規則重算。[文獻數據](../results/literature/README.md)

## 資料入口

- [實驗結果索引](../results/README.md)｜設定、訓練紀錄、評估指標與歷次重算。
- [實驗步驟](steps/)｜資料切分、模型對照、篩選及重現方式。
- [說法與證據](claims/README.md)｜論文論點、依據與限制。
- [實作規劃](implementation-plan.md)｜模組規劃與介面設計。已完成的實驗以此進度頁與結果檔為準。
