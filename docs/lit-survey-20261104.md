# 文獻調查：老師的訓練方法和資料集（2026-11-04）

> **2026-11-06 更新（D32）**：這份的**老師、學生、輸入**部分（MOMENT、訊號值、LSTM 學排序）已被 D32 取代：老師改成 ModernBERT 在正常報文上做遮蓋填空，輸入改成報文序列，學生改成小 Transformer。**資料集角色、車端沒有攻擊標籤、一定要跟簡單基準比**的根據照舊有效。D32 的根據在 `docs/decisions.md` D32 和 `docs/implementation-plan.md` 的「依據」。

> **2026-11-07 更新**：Marfo 2025 和 PIRD 讀過全文後要加註（見 `docs/lit-survey-20261107-road.md`）：Marfo 的 AUC 0.99 是監督式、窗口網格裡挑出的最佳點；PIRD 沒有偽裝攻擊、實際誤報率 2–5%。兩篇都不能當「只用正常流量的方法」的標準。

為了決定老師怎麼訓練、資料集怎麼選，Claude 派了四個代理查文獻：論文庫裡的老師／蒸餾論文、資料集論文、聯邦入侵偵測論文的訓練設定，以及網路上 2024–2026 年的新論文。結論寫成 D30（暫定）。

- 論文庫的論文：代理讀了全文的方法和實驗段落，附 PDF 頁碼。標［學校授權］的只摘要。
- 網路找到的論文：代理看過摘要或內文，**正式引用前要再下載核對**（見最後一節）。有些是 2026 年的 arXiv 預印本。

## 每項建議的出處

| 建議（D30） | 根據 | 類型 |
|---|---|---|
| ROAD 當 RQ2 主力 | Verma 2024（作者說頻率型方法對偽裝攻擊幾乎一定失敗，p.22）；Lazeski 2026（Car-Hacking 有捷徑，決策樹一個節點就分得開，p.139–140）；Guerra 2024（Car-Hacking 上近滿分的模型換到 ROAD 就崩，LSTM 平均 F1 0.596）；Koltai 2026（7 個資料集沒有方法通吃） | 論文 |
| 至少兩個車種的資料集 | Shahsavari 2026 SoK 的最低評估要求（p.8） | 論文 |
| 車端沒有攻擊標籤 | FSL-IDS 2025（客戶端完全沒有標籤，p.6）、RDFL-IDS 2026、DCANFL 2026（只用正常流量） | 論文 |
| 老師看訊息內容（訊號值），不只看訊息數 | KDBC 2025、LSF-IDM 2023（ID＋payload）、MKF-ADS 2025（訊號值，偽裝攻擊 F1 93.3%，p.11）；CAN 蒸餾論文沒有一篇只看訊息數 | 論文 |
| 老師要拿 CAN 資料訓練，不能只凍結 | KDBC（全參數微調）、LSF-IDM（微調）、Fed-CALiBER（正常 CAN 遮罩預訓練）、MKF-ADS（自監督）；Park & Yoon 2026（LoRA 補上零樣本的差距）；MOMENT 原論文建議高風險用途先微調（p.11） | 論文 |
| 老師用正常資料做自監督 | MKF-ADS（預測下一步）、Fed-CALiBER（遮罩預訓練）；RDFL-IDS、DCANFL 只用正常流量 | 論文 |
| 學生學老師異常分數的排序 | AnoMix 2026（NeurIPS 2026；把凍結老師的異常分數排序蒸餾給不到 8 萬參數的學生）。**領域是一般時間序列，不是 CAN** | 論文（領域不同） |
| 一定要放強的簡單基準 | Zhu 等 ICLR 2026（MOMENT、Chronos 等跟滑動視窗變異數沒有顯著差異）、TSB-AD 2024、PIRD 2026（ROAD 上召回率 ≥ 0.99）、Marfo 2025 TIFS（ROAD 偽裝攻擊 AUC 0.97–0.99） | 論文 |
| 絕對值要另外補給老師 | MOMENT 原論文 §4.2（每個窗口正規化，分不出整條平移，p.7）；POC S7（DoS、Fuzzy 分不開） | 論文＋POC |
| ROAD 每個偽裝檔分開測 | Moriano 2026 JISA（p.9）。它把訊號內插到 100 Hz（p.7）；我們改成保持上一個值，車上線上才做得到（D31） | 論文 |
| Non-IID 依時間切正常流量（D31，原本 D30 的 Dirichlet 拿掉） | DCANFL（依時間切 10 段）、RDFL-IDS（每節點拿時間上連續的片段） | 論文 |
| ROAD 依駕駛情境分給各車 | SoK 建議「依車或地區切，不要隨機」；套到 ROAD 的 12 段正常資料是 Claude 的推論 | 推論 |
| 學生改成串流 LSTM 拉長窗口 | 偽裝攻擊的文獻用 3–8 秒窗口（Marfo 2025）；串流的做法是 Claude 的推論 | 推論 |
| 學生同時學「預測自己的正常流量」和「老師的分數」 | 兩部分各有根據（RDFL-IDS 只用正常流量；AnoMix 學分數），**組合起來是我們的設計** | 推論 |
| 聯邦設定起點：本地 1–5 epoch、30–50 輪、Adam 1e-3–1e-4、批次 64–256 | FSL-IDS、RDFL-IDS、DCANFL、Jiang 2026 的範圍（本地 1–20 epoch、15–80 輪） | 論文 |

## 反證和風險

1. **整套組合沒有前例**：「時間序列基礎模型在 CAN 訊號值上當異常分數老師，再蒸餾給聯邦裡的小學生」沒有人做過。是空白，也是風險。
2. **基礎模型做異常偵測常常贏不了簡單方法**：Zhu 等 ICLR 2026、TSB-AD 2024、Shyalika 2024、Wen & Chen 2026（MOMENT AUROC 0.731，TCN 自編碼器 0.957；推論慢約 45 倍、記憶體 691 MB）。
3. **POC 的反證**：S7b 的 T5 在 Car-Hacking 正常窗口上做自監督 LoRA 適應，下游幾乎沒變。不過那時只看訊息數、資料集太容易。
4. **蒸餾的進步普遍不大**：CAN 文獻裡只有 0.1–5 個百分點，而且有的比較不公平（KDBC 的不蒸餾對照比學生大）。
5. 平台優先（D01）：RQ2 是負面結果也照實寫。

## 論文庫：老師和蒸餾

| 論文 | 老師 | 老師的輸入 | 怎麼訓練 | 傳給學生 | 學生 | 資料集 | 蒸餾進步 |
|---|---|---|---|---|---|---|---|
| Jiao 2025 IoT-J | RoBERTa（公開權重） | 表格特徵轉文字 | 不訓練，prompt 零樣本 | 軟標籤（CGAN 擴增資料上）＋自蒸餾 | 2 層 LSTM＋注意力 | 無人機，不是 CAN | 準確率 +0.3–0.6 |
| KDBC 2025 TIFS | BERT 1 億參數 | 單一封包的欄位 | MLM 預訓練＋全參數微調 | logits＋溫度，KL | CNN-BiLSTM 26.5 萬參數，實車閘道器 | TOW-IDS、can-train-and-test | F1 +3–5；實車 0.950 → 0.984 |
| LSF-IDM 2023 | bert-base | 單則訊息 ID、DLC、payload | 全參數微調 | softmax 分布 | BiLSTM | Car-Hacking | F1 +0.1–3；Fuzzy 召回率 −8 |
| MKF-ADS 2025 TVT | PatchTST（小），從頭訓練 | 訊號值，窗口 16 | 自監督預測 | 中間特徵交叉蒸餾 | 1,952 參數，Jetson 實車 2.28 ms | Car-Hacking 自行模擬（含偽裝） | 只報預測誤差 |
| Fed-CALiBER 2025 | 沒有老師；小 BERT | 單則訊息文字化 | 正常 CAN MLM 預訓練＋監督微調 | — | 同一模型上樹莓派 5 | Car-Hacking 等 | — |
| Lunderbye 2026 | MOMENT-small | IoT 路由統計 | 凍結＋線性頭 | 不蒸餾 | — | IoT 模擬 | — |

## 論文庫：資料集

| | Car-Hacking | ROAD | CrySyS | can-train-and-test |
|---|---|---|---|---|
| 車 | 1 台 | 1 台（動力計） | 1 台 | 4 台、2 家廠牌 |
| 偽裝攻擊 | 無 | 有（13 個，刪掉合法訊框） | 有（直接改內容） | 無 |
| 解碼好的訊號 | 無 | 有（13 個偽裝＋4 個 Accelerator；注入版要用 DBC 自己解） | 沒有 CSV，論文給位元位置 | 無 |
| 正常資料 | 約 500 秒 | 12 段約 3 小時（10 段動力計、2 段道路） | 26 段約 2.5 小時 | 9,183 萬則 |
| 授權 | 限學術使用 | CC BY 4.0、557 MB | 未標 | 未查 |

ROAD 要注意：偽裝攻擊 13 個檔加起來只有約 311 秒，不夠做監督式訓練；同一段錄製的注入版和偽裝版要放同一邊；攻擊只鎖定 3 個 ID；標籤是攻擊區間，不是逐則；挑訊號只能根據正常資料。

## 論文庫：聯邦入侵偵測的訓練設定

| 論文 | 資料集 | 本地模型 | 客戶端／Non-IID | 聯邦設定 | 本地標籤 |
|---|---|---|---|---|---|
| FSL-IDS 2025 | Car-Hacking、CTAT（payload 排成圖） | 卷積自編碼器 | 20 台，Dirichlet α=0.1 | 15 輪，本地 20 epoch，Adam 1e-3 | 沒有 |
| RDFL-IDS 2026 | Car-Hacking、CTAT | LSTM 自編碼器 4.75 萬參數，樹莓派 4B 4.6 ms | 30 節點，Dirichlet β=0.5 | 80 輪，本地 20 epoch，Adam 1e-4 | 只用正常流量 |
| DCANFL 2026 | SynCAN、X-CANIDS（訊號值） | CANet 自編碼器 | 10 台，依時間切 | 15–20 輪，本地 3 epoch | 無監督 |
| Bhavsar 2024 | NSL-KDD、Car-Hacking | 邏輯迴歸、小 CNN | 2–4 台樹莓派 | Flower FedAvg | 有 |
| Jiang 2026 | N-BaIoT（不是 CAN） | 8 層 CNN | 3 台，極端類別偏斜 | 聯邦蒸餾，本地 5 epoch | 有 |

SoK 2026 的最低評估要求：至少兩個不同車種的資料集；依車或地區切，不要隨機；至少 10% 惡意參與者；報推論延遲；公開程式和切分。

## 網路找到、要核對的論文

| 論文 | 出處 | 重點 |
|---|---|---|
| Zhu、Carpentier、Verbeke，When FMs are One-Liners | ICLR 2026 | 基礎模型做異常偵測跟一行就寫得完的方法沒有顯著差異 |
| Liu、Paparrizos，TSB-AD | NeurIPS 2024 D&B | 40 種方法比較，統計方法常常比較好 |
| Park、Yoon，TSFM Adaptation Study | arXiv 2601.00446 | 零樣本輸給傳統方法；LoRA、全微調補得上 |
| Cho 等，AnoMix | NeurIPS 2026（arXiv 2610.29063） | 異常分數排序蒸餾給小學生 |
| Marfo、Moriano 等，Masquerade Detection with Graph ML | IEEE TIFS 2025 | ROAD 偽裝攻擊 AUC 0.97–0.99，窗口 3–8 秒 |
| Hegde 等，PIRD | arXiv 2608.05548 | 每個 ID 的統計殘差，ROAD 召回率 ≥ 0.99 |
| Koltai、Acs、Gazdag，CAN We Trust Your Results? | ACSW 2026（arXiv 2606.30430） | 7 個資料集跨資料集評估 |
| Guerra 等，AI-Driven IDS on ROAD | arXiv 2408.17235 | Car-Hacking 上近滿分的模型在 ROAD 上崩掉 |
| Wen、Chen，TSFMs for Industrial Monitoring | arXiv 2608.22968 | MOMENT 比 TCN 自編碼器差，推論慢約 45 倍 |
| Esashi 等，Foundation CAN LM | IEEE IV 2026 | 唯一在 CAN 訊號值上預訓練的基礎模型，沒做入侵偵測 |
