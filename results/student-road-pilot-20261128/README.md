# 2026-11-28 ROAD Student 試跑與留出診斷

這四項是正式 D25 消融前的單種子實驗。用途是確認分數蒸餾可運作、檢查正常工況泛化，以及釐清留出 Teacher 分數偏低的原因。最新 Teacher 仍是 `scr-data-ep3-s0-20261127`。正式 Student 規格與階段關卡見 [事前登記](../../docs/steps/2.3-0-student-road-preregistration.md)。

| 實驗 | 資料及結果 | 證據與程式 |
|---|---|---|
| 純 MSE 試跑 | 用最新 Teacher 蒸餾 1,248 個公開窗口。開發集 Student／Teacher pooled AUROC 為 0.9972／0.9934，10 類 macro AUROC 為 0.9973／0.9938。全體、正常、攻擊窗口的 Spearman 分別為 0.7984、0.2561、0.3373。 | [指標](pilot/metrics.json) · [知識包稽核](pilot/pack-audit.json) · [程式](pilot/pilot.py) |
| Student 正常錄製留出 | 固定最新 Teacher，各留出兩份台架及一份上路正常錄製。兩組共用 760 個驗證攻擊窗口。24 epochs 的原取樣／留出 AUROC 分別為 0.9943／0.9955、0.9974／0.9560。第 2 組在 4 epochs 為 0.9878。 | [第 1 組](recording-holdout/fold1/metrics.json) · [第 2 組](recording-holdout/fold2/metrics.json) · [程式](recording-holdout/experiment.py) |
| Teacher 與 Student 共同錄製留出 | 歷史 Teacher `scr-fold-s0` 與由它蒸餾的 Student 均排除測試正常錄製。以 768 個正常窗口及 2,090 個攻擊窗口，測得 Teacher 0.8349、Student 4 epochs 0.9574、24 epochs 0.9358。4 epochs 的冷卻液注入／偽裝 AUROC 為 0.5837／0.5870。 | [切分及實驗設定](joint-holdout/manifest.json) · [指標](joint-holdout/test-metrics.json) · [程式](joint-holdout/experiment.py) |
| 同一批窗口的 Teacher 診斷 | 四個既有 Teacher 在共同留出實驗的 2,858 個窗口上分別得 0.8349（留出、9,831 窗、1.5 epochs）、0.8793（同窗口數、未整檔留出）、0.9203（28,909 窗、1.5 epochs）、0.9483（28,909 窗、3 epochs）。後三個 Teacher 曾使用所選正常錄製的其他時間區塊。 | [比較](teacher-diagnostic/comparison.json) · [程式](teacher-diagnostic/score.py) |

## 11/29 診斷複核

| 診斷 | 複核範圍與數字 |
|---|---|
| ID 字典 | 純 MSE 混合包有 505 種 ID，包內正常窗口有 106 種。ROAD v2 全部公開組、來自正常錄製且標籤為正常的 28,909 窗也有 106 種。混合包另外 399 種 ID 只出現在包中的攻擊窗口。 |
| 間隔特徵 | 1,248 個試跑窗口的首尾時間差中位數為 52.394 ms。以全部報文為分母，窗口內重算同 ID gap 的缺值率約 41.80%。在共同留出測試，冷卻液目標 ID 注入版平均每窗出現 1.488 次、偽裝版 1.023 次。在這些 ID 報文中，窗內重算缺值率為 67.19%／97.73%，取錄製中的 gap 時兩者都是 0%。修訂稿所列 0.52 次、100% 及整體 41.5% 的樣本範圍尚未對上，暫保留為待核對數字。 |
| Teacher 已見分數 | 最新 Teacher 的公開包已見正常／開發正常 Top-5 中位數為 3.4891／3.7631。把開發正常當正類，僅用該分數區分兩組的 AUROC 為 0.6160。公開／開發攻擊中位數為 6.7349／6.9169。這項比較也換了窗口來源，僅記錄觀察到的分布落差。 |
| Student 分數的線性解釋 | 使用共同留出測試的 4 epochs Student。Student 分數與二元標籤及 Teacher 分數的 Pearson 相關分別為 0.6759、0.4961。用同一批窗口做含截距的線性回歸，僅標籤的樣本內 R² 為 0.4569，加入 Teacher 分數後為 0.5034。這是描述性診斷，Teacher 的因果貢獻由正式消融量測。 |

## 重現與保存

- [來源索引](source-archive.json)記錄 11 份原始 JSON 及 Python 檔在主機二的絕對路徑與 SHA-256。Python 是當時實際執行的快照。
- 在主機二的 CAN-FL Linux 環境執行，從 repo 根目錄設定 `PYTHONPATH=src`，以原始的 ROAD v2 資料、Teacher checkpoint 和試跑資料路徑為輸入。歷史程式使用既有 `~/data/can-fl` 位置；重跑時指定新的輸出資料夾。
- `pilot/pilot.py` 接收一個輸出路徑。兩份 `experiment.py` 依序接收其程式列出的參數：錄製留出是輸出路徑、fold、試跑路徑；共同留出是 `manifest`、`score`、`fit` 各階段、輸出路徑、試跑路徑，`score` 另帶 shard 編號。Teacher 診斷 `score.py` 接收共同留出路徑和 Teacher run 名稱，最後用 `compare` 彙總。
- 原始 ROAD、權重、知識包、逐窗分數和對齊 NPZ 保留在主機二。試跑的程式 provenance 沿用歷史紀錄，正式階段另要求乾淨的 commit。
