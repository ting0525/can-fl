# CAN-FL 專案進度

更新日期為 **2026-12-20**。預設分支 **`main`** 收錄現行 ROAD v2、ModernBERT Teacher 與邊端 Student 的實驗紀錄。這頁是新代理的第一站：先看「目前階段」和「下一步」，數字的出處都附連結。

## 目前階段

| 模組 | 狀態 | 成果或下一步 |
|---|---|---|
| ROAD v2 資料與評估 | 完成 | 正常錄製每 15 秒一塊照比例分組，攻擊錄製整檔分組（D42）。[切分紀錄](steps/2.2-13-road-split-v2.md) |
| ModernBERT Teacher | **定案（2026-12-06）** | `scr-data-ep3-s0-20261127`：預訓練 ModernBERT-base，公開組 28,909 個正常窗口，3 epochs，每窗 128 條分 4 段，窗口分數＝最高 5 條報文 NLL 的平均（F0）。權重、輸入、窗口、打分都不再改。[Teacher 交接](teacher-handoff.md) · [定案紀錄 2.2-20](steps/2.2-20-teacher-field-scoring.md) |
| Teacher 檢查實驗 2.2-17～2.2-20 | 完成（12/03–12/06） | 結論見下面「Teacher 的主要證據」。 |
| 知識蒸餾（D25） | 第 0–4 階段完成 | 72 個 Student 訓練與一次保留測試。混合包蒸餾 B 的偽裝五類 AUROC 0.9505 ± 0.0278，整體 0.9814 ± 0.0096，q99 誤報率 2.00%、偵測率 88.60%。[正式結果](../results/student-road-d25-20261129/stage4/README.md) |
| Student 後續實驗 1–5 | 完成（11/29 跑完，12/08 整理） | 誤報來源、早停與擴包、逐報文蒸餾、本地正常填空、留出錄製。例如留出錄製的 Teacher 全域 q99 誤報 12.14%，改用逐錄製 q99 降到 3.37%。[結果](../results/student-road-followup-20261129/README.md) · [事前登記](steps/2.3-5-student-road-followup-preregistration.md) |
| Student 集中式訓練（FM 引導） | 完成（開發集） | 主方法（填空＋FM 分數＋FM 特徵、不看標籤的知識包）選定 M 大小。開發集 AUROC 0.9999，比無 FM 的 S1 高 0.070；沒見過的攻擊家族 0.943（S1 0.911、真實標籤 C 0.913）；換錄製誤報 3.22%。[結果](../results/student-fm-guided-20261129/README.md) · [執行紀錄](steps/2.3-12-student-fm-guided-centralized.md)<br>**測試集（2.3-14，12/18 使用者要求提前跑一次）**：主方法 10 類 macro 0.999（老師 0.983）、偵測率 95.2%、誤報 0.9%；偽裝 5 類 0.910（老師 0.946，冷卻液拉低）；沒看過的攻擊 0.935；Moriano 規則 0.765（只填空 0.957、老師 0.970）。兩項判定通過。[紀錄](steps/2.3-14-student-fm-centralized-test.md) · [數據](../results/student-fm-test-20261218/README.md)<br>**優缺點與定案前的處理（12/18）**：[Student 現況](student-status-20261218.md)<br>**定案（12/18）**：main-M＋新融合，主機一 CPU 11.2 ms／窗。[Student 交接](student-handoff.md) |
| 定案模型重做舊實驗（2.2-21 老師、2.3-17 學生） | **完成（12/19–12/20）** | 老師：30 個對照老師，7 組「定案較好」、遮 30%／10% 看不出差別，舊老師 8 條結論全部重現。學生：沒見過的攻擊上只有逐報文蒸餾比定案差，其他 5 個變體看不出差別；新合併沒有翻轉任何登記過的判定。[老師結果](../results/teacher-rerun-final-20261219/README.md) · [學生結果](../results/student-rerun-20261219/README.md) · [老師紀錄](steps/2.2-21-teacher-rerun-final.md) · [學生紀錄](steps/2.3-17-student-rerun.md) |
| **Student 聯邦訓練（F 階段）** | **下一步，等使用者確認分車方案** | 照 [2.3-11 登記的 F 階段](steps/2.3-11-student-fm-guided-preregistration.md)：5 台車依錄製分配（`scripts/student_fm_cars.json`），FedAvg 50 輪，比較純 FedAvg、FM 只給初始模型、主方法（每輪用知識包）、C-FL。程式已寫好：`src/canfl/student/fm_fl.py`。**開始前要使用者確認分車方案**，原規劃時程 1/11–1/24。 |
| 最終確認（Z 階段） | F 之後 | 鎖定模型、設定和資料清單，正式測試只跑一次；新的正常窗口清單先給使用者確認。測試集攻擊窗口在 2.3-4、2.3-14、2.3-17 已用過三次，Z 是第四次，要註明。 |
| 補跑與整理 | 1/25–1/31 | 核對模型、設定、逐輪曲線與最終比較表。 |

## 下一步與等使用者決定的事

| 事項 | 狀態 |
|---|---|
| Student 集中式定案（12/18）：main-M＋新融合 `q_align_max`（[2.3-15](steps/2.3-15-student-fusion-qalign.md)）；主機一 CPU 每窗 11.2 ms、一次一窗 14.6 ms（[2.3-16](steps/2.3-16-student-host1-cpu-time.md)）；權重備份到筆電 | **完成**，見 [Student 交接](student-handoff.md) |
| Student 聯邦訓練的分車方案（5 台車、依錄製分） | 等使用者確認後才開始 F 階段 |
| ROAD 當唯一資料集、車上沒有攻擊標籤 | 要跟指導教授確認（D30、D43） |
| 論文寫作 | 還沒排；本文寫在 Overleaf |

代理不要自己開工：使用者交代哪一項才做哪一項（見 `AGENTS.md`）。

## Teacher 的主要證據

- **定案的成績**（2.2-20，F0，3 個種子平均）：測試整體 AUROC **0.9721 ± 0.0008**（0.9723／0.9728／0.9712），12 類 macro 0.952；校準集 q99 門檻（seed 0 是 5.773）下偵測率 **76.3%**、誤報率 **2.6%**。[2.2-20](steps/2.2-20-teacher-field-scoring.md)
- **成績穩定、比文獻好**（2.2-17）：三個種子都高於 0.95；照 Moriano 規則，偽裝五類 0.968 ± 0.025（論文 0.664）。預訓練在開發集有幫助，測試集的配對差有一個種子的區間跨 0，所以「預訓練有幫助」不成立。[2.2-17](steps/2.2-17-current-teacher-rerun.md) · [數據](../results/teacher-rerun-20261203/README.md)
- **換到沒看過的行程，誤報會升高**（2.2-18）：同類型新行程誤報 +5.54 個百分點（95% 區間 +1.99～+11.28）、AUROC −0.032；車上用當地正常資料重新定門檻後，誤報回到 0.5～2.7%。論文寫成「老師對訓練用的行程有過擬合，由學生在車上校準處理」。[2.2-18](steps/2.2-18-recording-holdout.md) · [數據](../results/recording-holdout-20261204/)
- **設計選擇都有對照**（2.2-19）：窗口分數維持最高 5 條平均；位元組（+0.059）和間隔（+0.006）都有用；128 條窗口合理；ModernBERT 比同樣目標的 LSTM 高 0.063。[2.2-19](steps/2.2-19-teacher-supplementary.md) · [數據](../results/teacher-supp-20261206/)
- **已知限制：冷卻液溫度**。只有 1 個檔、43 個攻擊窗口，AUROC 0.78（注入）／0.81（偽裝）。原因是單條報文的時間異常被同條的位元組詞元平均掉；分欄位打分能改善，但這是在測試集上看到的，照規則不換，寫成限制和未來方向。[2.2-20](steps/2.2-20-teacher-field-scoring.md) · [數據](../results/teacher-field-20261206/)
- **學生也抓不到單一位元組變 0xFF**（2.3-13，開發集人工攻擊）：在開發正常窗把 0x4E7 的第 6 個位元組改成 0xFF，老師 0.490、學生主方法 0.479（AUROC，3 種子）；多插一條同樣內容的報文時老師 0.625、學生 0.513。學生的分數頭對這類攻擊沒有反應，開發集 0.9999 不能推到沒看過、只改一個位元組的攻擊。[紀錄](steps/2.3-13-student-synthetic-coolant.md) · [數據](../results/student-synthetic-coolant-20261218/summary.json)
- **用定案設定重做舊的對照實驗**（2.2-21，3 個種子同種子配對）：一次讀 128 條（開發 −0.118）、只用 `highway_long`（−0.112）、切 2 段（−0.038）、只用 9,831 窗（−0.027）、只用台架（−0.025）、學習率減半（−0.013）、BERT（−0.012）都比定案差，區間都不跨 0；遮 30%、遮 10% 看不出差別。監督式上限（用攻擊標籤）測試整體 0.9727，跟定案 0.9721 差 −0.0006（區間跨 0）。只用 `highway_long` 的 Moriano 偽裝 5 類 0.916～0.953，資料量對齊後仍高於文獻 0.664。[2.2-21](steps/2.2-21-teacher-rerun-final.md) · [數據](../results/teacher-rerun-final-20261219/README.md)
- 舊版本（1.5 epochs 三種子 0.9480 ± 0.0018）留作歷史對照：[逐種子數據](../results/teacher-road-screen/seeds.md)。

## 資料入口

- [實驗結果索引](../results/README.md)｜設定、訓練紀錄、評估指標與歷次重算。
- [實驗步驟](steps/)｜每一步的事前登記、執行紀錄與結論。
- [說法與證據](claims/README.md)｜論文論點、依據與限制。
- [文獻：用 ROAD 的論文（11/30）](lit-survey-20261130-road-papers.md)｜最新的文獻整理。
- [實作規劃](implementation-plan.md)｜模組規劃與介面設計。已完成的實驗以此進度頁與結果檔為準。
- HTML 報告（給人看的整理版）在筆電的 `C:\Users\asd45\Desktop\thesis\論文文件\10-HTML報告\`，先開 `00 報告導覽.html`；見 `AGENTS.md`「報告與論文文件」。
