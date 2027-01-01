# ROAD Student 階段交接（集中式）

> **2026-12-31 起主版本換成 `S1+dense`，這頁寫的 main-M 是 12/18 的定案，只當歷史看。** 新版只學老師模型的分數，每條訊息一個，不教特徵，598,304 個參數；知識包約 12.6 MB。換的理由和期末考結果在 [2.3-22](steps/2.3-22-exam-revision.md)，現況看 [專案進度](project-status.md)。融合（`q_align_max`）、校準的 A／B 半、大小 M、排程 T 都沒有變。

## 定案（2026-12-18）

**集中式的學生定案為主方法 main-M，不再改**；下一步是聯邦訓練（2.3-11 的 F 階段）。

| 項目 | 定案內容 | 出處 |
|---|---|---|
| 損失 | 本地填空（15% 報文）＋FM 分數蒸餾（老師最高 5 條平均，標準化後 MSE）＋FM 特徵蒸餾（每條報文 32 維，`Linear(128→32)`） | [2.3-11](steps/2.3-11-student-fm-guided-preregistration.md) |
| 知識包 | K/all：8,192 個公開窗，不看標籤抽（含 1,443 個攻擊窗），約 71 MB | [2.3-12](steps/2.3-12-student-fm-guided-centralized.md) |
| 排程 | T：填空＋特徵 10,557 步，再加分數 2,048 步（登記後變更 1） | 2.3-12 |
| 大小 | M：4 層、寬 128，602,432 參數（登記後變更 2） | 2.3-12 |
| 融合 | 填空分數和分數頭各用校準 A 半做不封頂分位數對齊 `(x − q50)/(q99 − q50)`，取最大（`q_align_max`，登記後變更 5） | [2.3-15](steps/2.3-15-student-fusion-qalign.md) |
| 門檻 | 融合分數在校準 B 半的 q99（校準集 8,334 窗，A／B 半用種子 2312 分） | 2.3-11 |
| checkpoint | 種子 0／1／2 各取開發集選出的那步：`step-12221`、`step-11965`、`step-11837` | 各自的 `metrics.json` |
| CPU 時間（主機一） | 2 執行緒：批次 32 每窗 **11.2 ms**，一次一窗 **14.6 ms**（一個窗約 53 ms 的流量）；1 執行緒 21.0／20.7 ms | [2.3-16](steps/2.3-16-student-host1-cpu-time.md) |

主要成績（3 種子平均；完整的表在 [Student 現況](student-status-20261218.md)「所有數據」一節）：

| 項目 | 數字 | 出處 |
|---|---|---|
| 開發集看過的攻擊（10 類 macro） | 0.99994，偵測率 99.8%，誤報 0.90%（新融合） | 2.3-15 |
| 開發集沒見過的攻擊（留一類 6 家族） | 0.9429，偵測率 65.3%（新融合） | 2.3-15 |
| 開發集 Moriano（4 段偽裝錄製） | 0.9999（新融合；舊融合 0.8216） | 2.3-15 |
| 測試集看過的攻擊（10 類 macro） | 0.999，偵測率 95.2%，誤報 0.9%（舊融合；老師 0.983、76.9%、2.5%） | [2.3-14](steps/2.3-14-student-fm-centralized-test.md) |
| 測試集沒見過的攻擊 | 0.935，偵測率 63.0%（舊融合，5 種子） | 2.3-14 |
| 新融合在測試集的成績 | 還不知道，Z 階段新舊兩種融合並列報告 | 2.3-11 變更 5 |

已知限制（說法見 [Student 現況](student-status-20261218.md)「缺點的處理方式與說法」）：

- 沒見過的 `correlated_signal`、`accelerator` 偵測率低（測試集 5.9%、10.3%）。
- 固定 q99 門檻下，攻擊錄製前段仍有誤報（開發集 `max_speedometer` 35～42 次），新錄製連續 3 窗每小時約 33 次。
- `max_engine_coolant_temp` 抓不到，老師在人工版本也抓不到（2.3-13）。
- 特徵蒸餾沒有統計上的額外貢獻，照登記保留。
- 選模和評估共用開發集；排程、大小、融合都是看過開發集後改的規則；融合是在看過 2.3-14 測試結果之後改的。

## 檔案位置

| 位置 | 內容 |
|---|---|
| 主機二 `~/data/can-fl/student-road/runs/student-fm-guided-20261129/` | 全部（6.3 GB）：所有組別、留一類、換錄製、知識包、測試分數 `T-test-20261218/` |
| 筆電 `C:\Users\asd45\data\can-fl\student-road\` | 備份約 300 MB、636 個檔：`C1b\`（核心組別）、`K\all\`、`exp3\shared\`、`calibration.npz`；sha256 清單 `SHA256SUMS-20261218.txt` 跟主機二一致 |
| 主機一 WSL `~/data/can-fl/student-road/` | 只有量 CPU 時間用的 main-M、S1-M 選定 checkpoint 和開發窗（20 個檔，sha256 跟主機二一致） |
| repo | 程式、事前登記、執行紀錄、結果 JSON（`results/student-fm-guided-20261129/`、`student-fm-test-20261218/`、`student-fusion-qalign-20261218/`） |

定案 checkpoint 和輸入的 sha256：

| 檔案（相對 `student-road/runs/`） | sha256 |
|---|---|
| `student-fm-guided-20261129/C1b/main-M-s0/step-12221.pt` | `ee76670e4fe8d0be4c5ecf6e6ab5b8611d9acfd931c574a31692b65ffb94335b` |
| `student-fm-guided-20261129/C1b/main-M-s1/step-11965.pt` | `73e0618fe1496c353bc1268e554a51a58a2d0beccf161f30da5a7ff9133bffe3` |
| `student-fm-guided-20261129/C1b/main-M-s2/step-11837.pt` | `6228c80fcac3e0567ef7f937571c7f2811c851a076be8a4cd397c0d64508410f` |
| `student-fm-guided-20261129/K/all/windows.npz` | `ca7712c2f974e790bc2bd8342e94f87ae92bc4b255d8b25453062548988e7b02` |
| `student-fm-guided-20261129/K/all/fm_scores.npz` | `a38a8c3e5055055ef18d69f8095fd6fc731d75044ab34a99ed70a7fc94edec2d` |
| `student-fm-guided-20261129/K/all/fm_feat_msg32.npz` | `0a5e58046efcd0b8a440435bb3a0763372b2bc02b16f82e9e417b156437a9765` |
| `road-student-followup-20261129/exp3/shared/manifest.json` | `6976529fed71a23f08253a1e54d18500d6503eab4752a62cfbe8195fd1d3ebc9` |
| `road-student-followup-20261129/exp3/shared/local.npz` | `b20b58289dcb14b0282b8f1226eb5032d5919b47395216c34c8c32c7efde1afe` |
| `road-student-followup-20261129/exp3/shared/dev.npz` | `5eb4b1f47b705cdc9fe3519c3f29db01e210cd085b3c1f9bf9a7a2ef1bda35e8` |
| `road-student-d25-20261129/shared/calibration.npz` | `cc6706cdb687b11204e2e8b6053ba24c1cb031882caab39fea8d3882d16a9d7d` |

## 重現入口

| 要做的事 | 指令或位置 | 注意 |
|---|---|---|
| 訓練（知識包、C1、C2） | [2.3-12 的重現段](steps/2.3-12-student-fm-guided-centralized.md)（`scripts/student_fm_pipeline.sh` 等） | 從 `210d4b4` 起 `fm_train` 用新融合選 checkpoint；要完全重現 2.3-12 的選擇，切回 `919b704` |
| 測試集評估（2.3-14） | `scripts/student_fm_test.py`，鎖檔在 `results/student-fm-test-20261218/lock.json` | 要重現舊融合的數字，切回 `919b704`；測試集已用 2 次，Z 是第 3 次 |
| 融合比較（2.3-15） | `scripts/student_fm_fusion_3a.py` | 只用開發集；12/18 已重跑驗證 |
| 事件層級告警 | `scripts/student_fm_events.py` | 指令在 2.3-15 第 5 節 |
| CPU 時間 | `scripts/student_cpu_time.py` | 2.3-16，主機一 |
| 交接用 notebook | `notebooks/03_student_training.ipynb`（由 `scripts/build_notebooks.py` 產生） | 已用新融合 |

## 接入聯邦（F 階段）

1. 先請使用者確認分車方案（5 台車、依錄製分），照 [2.3-11 的 F 階段](steps/2.3-11-student-fm-guided-preregistration.md)。
2. 每台車用自己的本地正常窗做填空，知識包 K/all 由雲端發給每台車，FedAvg 聚合；原始 CAN 資料不出車。程式在 `src/canfl/student/fm_fl.py`。
3. checkpoint 選擇和評估都用新融合 `q_align_max`（變更 5）；F 只用開發集。
4. Z 階段（F 之後、只做一次）：測試攻擊窗第 3 次使用，新舊兩種融合並列報告；新的正常窗清單和鎖定檔要先給使用者確認。
