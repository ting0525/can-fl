# 實驗結果檔

主機上的結果抓回筆電後放這裡（D21）。模型權重、每個窗口的分數（`scores.npz`）、整段打分的逐條分數不進 git，留在主機和筆電的 `~/data/can-fl/teacher-road/`。說明和表格在 `docs/steps/` 各步的紀錄。

- [專案進度與目前主結果](../docs/project-status.md)
- [文獻數據、比較條件和可下載 CSV](literature/README.md)
- [教師模型交接與重現入口](../docs/teacher-handoff.md)

| 資料夾 | 步驟 | 內容 |
|---|---|---|
| [teacher-road/](teacher-road/) | 2.2-9、2.2-10 | ROAD v1 的模型、遮蓋率、輸入欄位、分段、分數聚合及簡單基準對照。每次訓練保留 `config.json`、`train.json`、`metrics.json`。[結果摘要](teacher-road/summary.md) |
| [teacher-road-lit/](teacher-road-lit/) | 2.2-11 | v1 Teacher 依 Moriano、Koltai、Blevins 規則重算，含時間間隔消融。[評估紀錄](../docs/steps/2.2-11-literature-comparison.md) |
| [teacher-road-v2/](teacher-road-v2/) | 2.2-13 | v2 台架＋上路、僅台架、僅 highway_long、簡單基準、29 段錄製逐檔結果、切分統計與誤報稽核。[結果摘要](teacher-road-v2/summary.md) |
| [teacher-road-lit-v2/](teacher-road-lit-v2/) | 2.2-13 | 既有 v2 Teacher 依 Moriano、Koltai、Blevins 規則重算。 |
| [teacher-road-screen/](teacher-road-screen/) | 2.2-14、2.2-16 | [開發集篩選](teacher-road-screen/dev.md)、[錄製隔離](teacher-road-screen/fold-nll.md)、[凍結後測試](teacher-road-screen/final.md)、[門檻與混淆矩陣](teacher-road-screen/basic-metrics.md)、[三種子比較](teacher-road-screen/seeds.md)。 |
| [2026-11-27 的四個候選設定](teacher-road-screen/variants-20261127.md) | Teacher 收尾 | 3 epochs、遮蓋 10%、學習率 5e-5、每窗切 2 段，各跟 `scr-data-s0` 比開發集 AUROC；只有 3 epochs 接著打測試集 |
| [2026-11-27 的 3 epochs 對照](teacher-road-screen/ep3-20261127.md) | Teacher 收尾 | 同一個 ROAD v2 測試集的 1.5／3 epochs、seed 0 比較，含 12 類 AUROC 及主機匯出的設定、訓練紀錄和原始結果 |
| [2026-11-28 Student 試跑](student-road-pilot-20261128/README.md) | 2.3-0 | 純分數回歸、Student 正常錄製留出、兩模型共同留出及同窗口 Teacher 診斷，含結果 JSON、歷史腳本與來源雜湊。 |
| [ROAD Student D25](student-road-d25-20261129/README.md) | 2.3-0 至 2.3-4 | Teacher 確認、72 個 Student 訓練、六家族留出和一次正式保留測試。[正式結果與逐類比較](student-road-d25-20261129/stage4/README.md) |
| [ROAD Student 後續實驗 5](student-road-followup-20261129/exp5/README.md) | 2.3-5、2.3-6 | 探索性第二次分析。依錄製拆解正常窗誤報，並比較全域與逐錄製 q99。 |
| [student-fm-guided-20261129/](student-fm-guided-20261129/README.md) | 2.3-11、2.3-12 | FM 引導的 Student 集中式階段：C1a 特徵與排程、C1b 六組 × 兩種大小、C1c 不看標籤對 P0、C2 留一類與換錄製、大小檢查。最終選 M，主方法-M 開發集 0.9999、沒見過家族 0.943、換錄製誤報 3.22%。[執行紀錄](../docs/steps/2.3-12-student-fm-guided-centralized.md) |
| [moriano-rerun/](moriano-rerun/) | 2.2-15 | [重現與規則對照](moriano-rerun/compare.md)，包括逐窗口稽核、highway_long Teacher 對照與 TTW。[數據](moriano-rerun/compare.json) |

舊 POC 與 Car-Hacking 結果仍可從 [GitHub 封存結果](https://github.com/ting0525/can-fl/tree/7fc39ccd7a6a8127eb5383ecfe3c96c54e355c56/results)查閱，包含 S06–S12b、早期蒸餾和 Car-Hacking Teacher。標記資訊見 [分支與 tag](../docs/branches.md)。
