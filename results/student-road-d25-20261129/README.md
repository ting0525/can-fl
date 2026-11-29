# ROAD Student 蒸餾實驗

| 階段 | 驗收 | 檔案 |
|---|---|---|
| 0 | 封存 11/28 試跑與留出診斷，登記比較組及評估規則 | [試跑結果](../student-road-pilot-20261128/README.md) · [事前登記](../../docs/steps/2.3-0-student-road-preregistration.md) |
| 1 | 3 epochs Teacher 確認通過。主機二正式建包及冒煙測試等待可部署的乾淨 commit | [確認表](teacher-gate.md) · [機器可讀判定](teacher-gate.json) · [實作與驗收](../../docs/steps/2.3-1-student-road-implementation.md) |
| 2–4 | 正式 Student 訓練、留一類與保留測試待執行 | [評估規則](../../docs/steps/2.3-0-student-road-preregistration.md) |

| Teacher | 訓練設定與紀錄 | 開發及校準 |
|---|---|---|
| ep3 seed 0（蒸餾用） | [設定](teacher-seed0-config.json) | [結果](teacher-seed0-confirmation.json) · [開發集在校準 q99 的偵測率](teacher-seed0-development-at-calibrated-q99.json) |
| ep3 seed 1 | [設定](teacher-seed1-config.json) · [訓練過程](teacher-seed1-training.json) | [結果](teacher-seed1-confirmation.json) |
| ep3 seed 2 | [設定](teacher-seed2-config.json) · [訓練過程](teacher-seed2-training.json) | [結果](teacher-seed2-confirmation.json) |
