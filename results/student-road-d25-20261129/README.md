# ROAD Student 蒸餾實驗

| 階段 | 驗收 | 檔案 |
|---|---|---|
| 0 | 封存 11/28 試跑與留出診斷，登記比較組及評估規則 | [試跑結果](../student-road-pilot-20261128/README.md) · [事前登記](../../docs/steps/2.3-0-student-road-preregistration.md) |
| 1 | 3 epochs Teacher 確認通過，主機二兩包及六組 GPU 冒煙驗收完成 | [Teacher 確認表](teacher-gate.md) · [判定 JSON](teacher-gate.json) · [主機二建包與冒煙](stage1/README.md) · [實作紀錄](../../docs/steps/2.3-1-student-road-implementation.md) |
| 2 | 六組 seed 0 訓練完成，開發集 24 個 checkpoint 已獨立重算 | [開發結果、差值與紀錄](stage2/README.md) |
| 3 | 72 個工作、288 個開發 checkpoint 及六個留類包驗收完成 | [三種子及留類開發結果](stage3/README.md) |
| 4 | 72 個凍結 checkpoint 在同一份保留測試評估一次，兩套分數均已重算指標 | [正式結果與逐類比較](stage4/README.md) · [全部結果表](stage4/final-summary.md) |

| Teacher | 訓練設定與紀錄 | 開發及校準 |
|---|---|---|
| ep3 seed 0（蒸餾用） | [設定](teacher-seed0-config.json) | [結果](teacher-seed0-confirmation.json) · [開發集在校準 q99 的偵測率](teacher-seed0-development-at-calibrated-q99.json) |
| ep3 seed 1 | [設定](teacher-seed1-config.json) · [訓練過程](teacher-seed1-training.json) | [結果](teacher-seed1-confirmation.json) |
| ep3 seed 2 | [設定](teacher-seed2-config.json) · [訓練過程](teacher-seed2-training.json) | [結果](teacher-seed2-confirmation.json) |
