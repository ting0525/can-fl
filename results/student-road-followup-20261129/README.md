# ROAD Student 後續實驗

實驗 5、1、2、3、4 依序完成。實驗 1–4 由主機二使用乾淨 commit `fabbd97140b3ddfc9e4ee7402d1bf4ed9338148b` 執行，最後一項於 2026-11-29 16:04:24（台灣時間）正常退出。所有新 Student 設定比較及選模使用開發資料。實驗 4 另外驗收四段留出錄製的正常窗，使用 760 個開發攻擊窗。

| 實驗 | 主要結果 | 完整報告 |
|---|---|---|
| 5 誤報來源 | 固定模型的 985 個共同正常窗上，逐錄製 q99 使 B 的 FPR 由 1.35% 增至 5.08%。 | [實驗 5](exp5/README.md) |
| 1 早停與擴包 | 126 組、3,024 個 checkpoint 完成。B 的留類開發 AUROC 為 P0 0.9415、P1 0.9079、P2 0.9354，選 P0。 | [實驗 1](exp1/README.md) |
| 2 逐報文蒸餾 | 24 組完成。B-dense 留類開發 AUROC 0.8366、E-dense 開發 macro AUROC 0.5745。 | [實驗 2](exp2/README.md) |
| 3 本地正常填空 | 15 組完成。台架對照 AUROC 由 0.4711 升至 0.9254，寬模型三遍 CPU 平均 7.88 ms／窗。 | [實驗 3](exp3/README.md) |
| 4 留出錄製 | 兩個 Teacher 和六個 Student 評估完成。留出 Teacher 的合併 AUROC 0.9105、全域 q99 FPR 12.14%、逐錄製 q99 FPR 3.37%。 | [實驗 4](exp4/README.md) |

[事前登記](../../docs/steps/2.3-5-student-road-followup-preregistration.md)
