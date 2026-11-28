# ROAD Teacher 階段交接

## 已有 checkpoint 與結果

Teacher 使用預訓練 ModernBERT，在 ROAD v2 的公開正常錄製窗口上做整條報文遮蓋填空。每窗 128 筆報文，分成 4 段各 32 筆處理，遮蓋率 15%。模型讀取 CAN ID、payload 與同 ID 時間間隔，取窗口內最高 5 筆報文 NLL 的平均作為窗口分數。

| 版本 | 種子 | 整體 AUROC | 五類偽裝等權 AUROC | 證據 |
|---|---|---:|---:|---|
| `scr-data-s0/1/2`，1.5 epochs | 0、1、2 | 0.9480 ± 0.0018 | 0.9064 | [三種子結果](../results/teacher-road-screen/seeds.md) |
| `scr-data-ep3-s0-20261127`，3 epochs | 0 | 0.9723 | 0.9457 | [同 seed 逐類對照](../results/teacher-road-screen/ep3-20261127.md) |

3 epochs 與 1.5 epochs 的 seed 0 使用同一批測試窗口。新版 seed 0 的相關訊號偽裝 AUROC 由 0.8091 提升至 0.9385，冷卻液偽裝由 0.7187 提升至 0.8030。冷卻液偽裝只有一段錄製、43 個攻擊窗口。3 epochs 的跨種子變異與 q99 下的偵測率、誤報率仍待確認。

## 重現入口

- 1.5 epochs 三種子設定與評估流程見 [篩選腳本](../scripts/teacher_road_screen.sh) 和 [實驗紀錄](steps/2.2-16-scr-data-seeds.md)。
- 3 epochs 的參數以[原始訓練設定](../results/teacher-road-screen/ep3-20261127/config.json)為準。設定裡記的是 `033a52b+dirty`。11/28 把主機二的 `src/` 逐檔跟 `main` 比對過，內容相同（`road.py` 只有換行符號不同），所以用 `main` 就能重跑。它是 11/27 四個候選裡在開發集上挑出來的，見[四個候選的比較](../results/teacher-road-screen/variants-20261127.md)。
- [ROAD v2 資料切分](steps/2.2-13-road-split-v2.md)記錄正常錄製按時間塊分組、攻擊錄製整檔分組的方式。
- [比較索引](../results/README.md)保留模型與欄位消融、錄製隔離、訓練量篩選，以及 Moriano、Koltai 和 Blevins 的文獻評估。已對齊 Moriano 規則的數值來自既有 Teacher，兩個 `scr-data` 設定仍需各自重算。

## 接入知識蒸餾

1. 確認用於輸出知識包的 checkpoint，記下 run 名稱、種子、訓練設定和 scoring 版本。3 epochs 目前是單種子候選，1.5 epochs 保留作三種子基準。
2. 用公開組原始窗口和對應的 Teacher 分數輸出版本化知識包。逐窗核對 CAN 報文與 `score_top5` 的配對，並驗證驗證組與測試組窗口沒有進入知識包。
3. 核對 Student 實際讀取的欄位。現有 `pack` 命令同時輸出 `score`（窗口平均）和 `score_top5`（最高五筆平均），單純使用 `score` 會換掉這次主比較的分數。現有匯出格式包含 `labels`，供監督式上限對照，蒸餾資料載入路徑應只讀報文與已選定的 Teacher 目標。相關程式見 [run.py](../src/canfl/teacher/run.py) 與[介面文件](interfaces.md)。

原始 ROAD 資料、逐窗／逐報文分數、權重與知識包存放於實驗主機。GitHub 更新以程式、重現設定、指標摘要和交接文件為主。
