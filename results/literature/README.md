# ROAD 文獻數據與比較

原文數據可下載 [road-benchmarks.csv](road-benchmarks.csv)。每列保留研究、方法、資料範圍、指標、統計方式、窗口設定與來源位置。比例類指標以 0–1 小數儲存，處理時間以毫秒儲存，吞吐量以窗口／秒儲存。`approximate` 表示原文只提供約值，`range_min` 和 `range_max` 為原文報告的範圍端點。

## ROAD 五類偽裝攻擊 AUROC

本研究欄位使用 ROAD v2、每窗 128 筆、Top-5 NLL。1.5 epochs 欄彙整三個種子。3 epochs 欄是 seed 0。各篇文獻依原作者的設定評估，並列用於查閱與討論。

| 偽裝攻擊 | 本研究 1.5 epochs 三種子平均 | 本研究 3 epochs seed 0 | Moriano 逐類最佳平均 | Moriano 單設定最高 | PhantoMasq 36 組平均 | PhantoMasq 單設定最高 |
|---|---:|---:|---:|---:|---:|---:|
| 相關訊號 | 0.824 | 0.9385 | 0.71 | 0.88 | 0.999 | 1.000 |
| 冷卻液溫度 | 0.723 | 0.8030 | 0.66 | 1.00 | 0.831 | 0.889 |
| 速度表 | 0.993 | 0.9946 | 0.64 | 0.74 | 0.988 | 0.999 |
| 倒車燈關 | 0.997 | 0.9972 | 0.68 | 0.76 | 0.913 | 0.949 |
| 倒車燈開 | 0.995 | 0.9954 | 0.59 | 0.69 | 0.888 | 0.936 |
| 五類等權平均 | **0.9064** | **0.9457** | **0.6560** | **0.8140** | **0.9238** | **0.9546** |

最後一列由本研究就各欄五類值等權彙整。單設定最高欄的設定可隨類別不同。本研究完整來源為 [1.5 epochs 三種子資料](../teacher-road-screen/seeds.json)及 [3 epochs 逐類對照](../teacher-road-screen/ep3-20261127.md)。

| 研究 | 數字的評估條件 | 原始來源 |
|---|---|---|
| Moriano 等，2026 | JISA 期刊。四種無監督方法、解碼訊號、13 段偽裝錄製。每段先算 AUROC、同類取平均，掃描 180 組時間窗口。逐類最佳平均取四方法中最高的跨設定平均，單設定最高取 Table 2 中的最高值。 | [期刊版本](https://doi.org/10.1016/j.jisa.2026.104392) · [原文 Table 2](https://arxiv.org/html/2406.13778v3#S5.T2) |
| Ameen 等，PhantoMasq，2026 | arXiv 預印本。兩層 GCN 有監督訓練，輸入 ID 轉移圖與解碼訊號。同一錄製的各區段先按時間做 70/30，再分別切窗。每段 36 組窗口設定，每組 5 種子。 | [原文 §VI、§VII、Table III–V](https://arxiv.org/html/2611.26094v1#S6) |
| Shahriar 等，CANShield-Ens，2023 | IEEE IoT Journal。多時間尺度自編碼器集成。§VI-B 將 ROAD AUROC 描述為約 1.00。原文未公布與上表同形式的精確逐類 AUROC，CSV 保留約值與原文定位。 | [期刊版本](https://doi.org/10.1109/JIOT.2023.3303271) · [原文 §VI-B](https://pmoriano.com/docs/IEEE-IOTJ-23.pdf#page=12) |

## 其他文獻對照

| 文獻 | 代表性原文結果 | 本研究的重現或規則對照 |
|---|---|---|
| Moriano 等，2026 | Table 2 四方法逐類最佳平均後，五類等權 AUROC **0.656**。 | 依 Moriano 規則，既有 12 段正常錄製 Teacher **0.881 ± 0.022**，只用 highway_long 的 Teacher **0.914 ± 0.015**。以重建前處理重跑的文獻方法得到 **0.664**。[重現表與稽核](../moriano-rerun/compare.md) |
| Koltai 等，2026 | ROAD MBA-OCSVM 的 bACC／F1／MCC 為 **96.49%／96.32%／93.28%**。Table III 的訊號類模型是該研究的重新實作。 | v1 Teacher 依其 1 秒窗口規則，主分析的 F1 **88.3%**，門檻用測試集最佳 F1。[原文 Table III](https://arxiv.org/html/2606.30430v1#S5) · [專案評估](../../docs/steps/2.2-11-literature-comparison.md) |
| Blevins 等，2021 | Binning 逐報文 AUC-PR **0.8763**，事後最佳 F1 約 **0.990**。Mean AUC-PR **0.6890**，事後最佳 F1 約 **0.986**。AUC-PR 採原文含訓練離群值的結果。 | v1 Teacher 依其標籤規則的 AUC-PR 為 **0.230 ± 0.011**。被攻擊 ID 在攻擊時段的正常報文也會被標為正例。[原文 Table II 與 §III](https://www.ndss-symposium.org/wp-content/uploads/autosec2021_23013_paper.pdf) · [專案評估](../../docs/steps/2.2-11-literature-comparison.md) |

更多論文的設計、指標與實驗證據見 [ROAD 文獻調查](../../docs/lit-survey-20261107-road.md)、[基礎模型調查](../../docs/lit-survey-20261116-fm-road.md)、[邊端文獻調查](../../docs/lit-survey-20261113-edge.md)及[說法與證據](../../docs/claims/README.md)。
