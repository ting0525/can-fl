# 實驗結果檔

主機上的結果抓回筆電後放這裡（D21）。模型權重、每個窗口的分數（`scores.npz`）、整段打分的逐條分數不進 git，留在主機和筆電的 `~/data/can-fl/teacher-road/`。說明和表格在 `docs/steps/` 各步的紀錄。

- [專案進度與目前主結果](../docs/project-status.md)
- [文獻數據、比較條件和可下載 CSV](literature/README.md)
- [教師模型交接與重現入口](../docs/teacher-handoff.md)

| 資料夾 | 步驟 | 內容 |
|---|---|---|
| [platform-60-rounds-20270101/](platform-60-rounds-20270101/README.md) | 4.4-2 | 平台跑完 60 輪：每輪幾秒、每台車的 CPU、記憶體、流量，和伺服器、五台車的事件紀錄；跟 CPU 模擬的比對（60 輪逐位元一樣）、第 60 輪的打分（AUROC 跟顯示卡練的差 0.0138，那一條沒過）。[紀錄](../docs/steps/4.4-2-platform-60-rounds.md) |
| [platform-check-20270101/](platform-check-20270101/README.md) | 4.4-1 | 平台跟單機模擬用真資料比 4 輪，逐位元一樣。[紀錄](../docs/steps/4.4-1-platform-vs-simulation.md) |
| [student-score-parts-20270101/](student-score-parts-20270101/README.md) | 2.3-25 事後分析 | 學生模型的兩個分數拆開看：聯邦幫到的是填空，老師教的分數看不出差別；沒教過的攻擊要靠填空（集中練、藏起一類的證據）。沒有先登記。[紀錄](../docs/steps/2.3-25-student-federated.md) |
| [student-federated-20270101/](student-federated-20270101/README.md) | 2.3-25 | 五台車的聯邦模擬 15 次（只考模擬考）：知識包在聯邦下有用、一起練讓別台車路況的誤報變少、AUROC 比集中練差不超過事先定的 0.01。`curves.json` 是 `C`、`D` 的曲線（第 5～50 輪每 5 輪一點，51～60 輪六點）。[紀錄](../docs/steps/2.3-25-student-federated.md) |
| [student-followup-20270101/](student-followup-20270101/README.md) | 2.3-24 | 學生模型定案以後的補充（只考模擬考）：多練填空不能解釋進步、知識包更新有用、只在雲端練看不出差別；另有期末考的逐類對齊表（`tables/`）。[紀錄](../docs/steps/2.3-24-student-followup.md) |
| [student-supp-20261231/](student-supp-20261231/README.md) | 2.3-23 | 定案前補的數據（只考模擬考）：加權、知識包沒有攻擊、兩個分數各自的貢獻、每分鐘誤報幾次。[紀錄](../docs/steps/2.3-23-student-supplement.md) |
| [student-final-20261231/](student-final-20261231/README.md) | 2.3-22 | **期末考，只考一次。** `judge/`：新舊規則並列的判定；`teacher-compare/`：老師模型跟兩張表比；模型鎖定檔和權重的雜湊。[紀錄](../docs/steps/2.3-22-exam-revision.md) |
| [student-lead-20261231/](student-lead-20261231/README.md) | 2.3-21 | 主版本改成只教分數的四組補做（只考模擬考）：128 個答案有用、不學到「老師有沒有練過」、攻擊佔 5% 還行 1% 不行、填空要留。[紀錄](../docs/steps/2.3-21-student-score-only.md) |
| [student-why-20261230/](student-why-20261230/README.md) | 2.3-20 | 為什麼這樣教：五組解釋用的實驗（只考模擬考）。[紀錄](../docs/steps/2.3-20-student-why.md) |
| [student-dense-20261229/](student-dense-20261229/README.md) | 2.3-19 | 分數每窗一個還是每條訊息各一個：模擬考版的四關。照規則選 `main-dense`，後來主版本改成 `S1+dense`（2.3-22）。[紀錄](../docs/steps/2.3-19-student-score-per-message.md) |
| [teacher-road/](teacher-road/) | 2.2-9、2.2-10 | ROAD v1 的模型、遮蓋率、輸入欄位、分段、分數聚合及簡單基準對照。每次訓練保留 `config.json`、`train.json`、`metrics.json`。[結果摘要](teacher-road/summary.md) |
| [teacher-road-lit/](teacher-road-lit/) | 2.2-11 | v1 Teacher 依 Moriano、Koltai、Blevins 規則重算，含時間間隔消融。[評估紀錄](../docs/steps/2.2-11-literature-comparison.md) |
| [teacher-road-v2/](teacher-road-v2/) | 2.2-13 | v2 台架＋上路、僅台架、僅 highway_long、簡單基準、29 段錄製逐檔結果、切分統計與誤報稽核。[結果摘要](teacher-road-v2/summary.md) |
| [teacher-road-lit-v2/](teacher-road-lit-v2/) | 2.2-13 | 既有 v2 Teacher 依 Moriano、Koltai、Blevins 規則重算。 |
| [teacher-road-screen/](teacher-road-screen/) | 2.2-14、2.2-16 | [開發集篩選](teacher-road-screen/dev.md)、[錄製隔離](teacher-road-screen/fold-nll.md)、[凍結後測試](teacher-road-screen/final.md)、[門檻與混淆矩陣](teacher-road-screen/basic-metrics.md)、[三種子比較](teacher-road-screen/seeds.md)。 |
| [2026-11-27 的四個候選設定](teacher-road-screen/variants-20261127.md) | Teacher 收尾 | 3 epochs、遮蓋 10%、學習率 5e-5、每窗切 2 段，各跟 `scr-data-s0` 比開發集 AUROC；只有 3 epochs 接著打測試集 |
| [2026-11-27 的 3 epochs 對照](teacher-road-screen/ep3-20261127.md) | Teacher 收尾 | 同一個 ROAD v2 測試集的 1.5／3 epochs、seed 0 比較，含 12 類 AUROC 及主機匯出的設定、訓練紀錄和原始結果 |
| [2026-11-28 Student 試跑](student-road-pilot-20261128/README.md) | 2.3-0 | 純分數回歸、Student 正常錄製留出、兩模型共同留出及同窗口 Teacher 診斷，含結果 JSON、歷史腳本與來源雜湊。 |
| [ROAD Student D25](student-road-d25-20261129/README.md) | 2.3-0 至 2.3-4 | Teacher 確認、72 個 Student 訓練、六家族留出和一次正式保留測試。[正式結果與逐類比較](student-road-d25-20261129/stage4/README.md) |
| [ROAD Student 後續實驗](student-road-followup-20261129/README.md) | 2.3-5 至 2.3-10 | 誤報來源、早停與擴包、逐報文蒸餾、本地填空、留出錄製驗收。 |
| [student-fm-guided-20261129/](student-fm-guided-20261129/README.md) | 2.3-11、2.3-12 | FM 引導的 Student 集中式階段：C1a 特徵與排程、C1b 六組 × 兩種大小、C1c 不看標籤對 P0、C2 留一類與換錄製、大小檢查。最終選 M，主方法-M 開發集 0.9999、沒見過家族 0.943、換錄製誤報 3.22%。[執行紀錄](../docs/steps/2.3-12-student-fm-guided-centralized.md) |
| [teacher-rerun-final-20261219/](teacher-rerun-final-20261219/README.md) | 2.2-21 | 用定案老師的設定重做舊老師的對照實驗（30 個對照老師，3 個種子，同種子配對）：一次讀 128 條、BERT、只用台架、只用 `highway_long`、只用 9,831 窗、學習率減半、每窗切 2 段都是「定案較好」，遮 30%、遮 10% 看不出差別；舊老師的 8 條結論全部重現。監督式上限測試整體 0.9727 對定案 0.9721；只用 `highway_long` 的 Moriano 0.916～0.953 都高於 0.664。[紀錄](../docs/steps/2.2-21-teacher-rerun-final.md) |
| [student-rerun-20261219/](student-rerun-20261219/README.md) | 2.3-17 | 用定案學生重做學生實驗（測試攻擊窗第 3 次使用，321 個模型只評估一次）：沒見過的攻擊上，逐報文蒸餾比定案學生差（測試 0.900 對 0.951），只學老師分數、知識包上也填空、知識包 2,048／4,096／16,384 窗都看不出差別；新合併沒有翻轉 2.3-11、2.3-14 的判定，主方法 Moriano 0.765 → 0.855。含鎖定檔、逐模型結果、判定、誤報來源和早停。[紀錄](../docs/steps/2.3-17-student-rerun.md) |
| [student-cpu-time-20261218/](student-cpu-time-20261218/README.md) | 2.3-16 | 學生在主機一的 CPU 時間（2 執行緒、重複 30 次）：主方法 main-M 批次 32 每窗 11.2 ms、一次一窗 14.6 ms；只填空 S1-M 10.1、13.1 ms；1 執行緒約 21 ms |
| [student-fusion-qalign-20261218/](student-fusion-qalign-20261218/README.md) | 2.3-15 | 學生雙頭融合改用不封頂的線性分位數對齊 `q_align_max`（只用開發集、不重訓）：開發 Moriano 0.8216 → 0.9999，看過的 macro10 0.99994，留一類 0.9429；門檻下的事件誤報沒有減少。22 種規則的完整比較和事件分析 |
| [student-fm-test-20261218/](student-fm-test-20261218/README.md) | 2.3-14 | 集中式 FM 引導 Student 提前考測試集（使用者 12/18 要求，測試攻擊窗口第二次使用）：主方法 10 類 macro 0.999（老師 0.983）、偵測率 95.2%；偽裝 5 類 0.910（老師 0.946，冷卻液拉低）；沒看過的攻擊 0.935；Moriano 規則 0.765（只填空 0.957）。兩項判定通過。[紀錄](../docs/steps/2.3-14-student-fm-centralized-test.md) |
| [student-synthetic-coolant-20261218/](student-synthetic-coolant-20261218/summary.json) | 2.3-13 | 仿冷卻液人工攻擊（開發集）：只改一個位元組成 0xFF 時老師和學生都抓不到（AUROC 約 0.5）；多插一條時老師 0.625、學生 0.513。[紀錄](../docs/steps/2.3-13-student-synthetic-coolant.md) |
| [moriano-rerun/](moriano-rerun/) | 2.2-15 | [重現與規則對照](moriano-rerun/compare.md)，包括逐窗口稽核、highway_long Teacher 對照與 TTW。[數據](moriano-rerun/compare.json) |
| [teacher-rerun-20261203/](teacher-rerun-20261203/README.md) | 2.2-17 | 用現在的老師重做重要實驗：三種子穩定性、Moriano／Koltai／Blevins／CAN-ODTL 規則、逐檔、拿掉間隔、預訓練對照。[紀錄](../docs/steps/2.2-17-current-teacher-rerun.md) |
| [recording-holdout-20261204/](recording-holdout-20261204/) | 2.2-18 | 老師有沒有對訓練用的行程過擬合：攻擊前時段（A）、錄製整段輪流留出（B）、車上校準。[紀錄](../docs/steps/2.2-18-recording-holdout.md) |
| [teacher-supp-20261206/](teacher-supp-20261206/) | 2.2-19 | 老師的補充實驗：窗口分數算法、輸入欄位消融、窗口長度 64／256、LSTM 基線。[紀錄](../docs/steps/2.2-19-teacher-supplementary.md) |
| [teacher-field-20261206/](teacher-field-20261206/) | 2.2-20 | 分欄位打分（ID／間隔和位元組分開算），結論維持 F0、老師定案。[紀錄](../docs/steps/2.2-20-teacher-field-scoring.md) |

舊 POC 與 Car-Hacking 結果仍可從 [GitHub 封存結果](https://github.com/ting0525/can-fl/tree/7fc39ccd7a6a8127eb5383ecfe3c96c54e355c56/results)查閱，包含 S06–S12b、早期蒸餾和 Car-Hacking Teacher。標記資訊見 [分支與 tag](../docs/branches.md)。
