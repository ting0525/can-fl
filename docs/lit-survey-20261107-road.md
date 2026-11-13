# 文獻查核：ROAD 上的成績、CAN 的預訓練模型（2026-11-07）

老師在 ROAD 訓練完後，使用者問三件事：Car-Hacking 還要不要用、其他用 ROAD 的論文成績如何、有沒有人把基礎模型用在 ROAD。Claude 派兩個代理分頭讀全文，彼此交叉核對（Guerra 2024 的 0.5963 兩邊都核到）。

- 「全文」＝讀了全文、附頁碼或表號；「摘要」＝只看摘要。正式引用前仍要自己再核對一次。
- 檔名有［學校授權］的論文只摘短事實，不散布。
- 代理下載的全文在 Claude 的暫存資料夾，不進 repo。

## 結論

1. **ROAD 上的高分論文，設定都比較寬鬆**：監督式、逐筆隨機切分、在測試資料上挑門檻或窗口、或事先只看被攻擊的訊號。**設定跟我們最接近的**（只用正常流量訓練、門檻不看測試標籤、有測偽裝攻擊），數字都低很多：Moriano JISA 2026 最好的方法各類平均 AUC 0.35–0.66；Koltai 2026 重做的 CANShield AUC 75.3%、CANet 67.3%。
2. **我們的老師（ROAD 整體 AUC 0.905、偽裝攻擊 0.861）在同類設定裡不差**，但沒有一篇的設定跟我們完全一樣（54 ms 窗口、60 秒塊配對切、驗證組第 99 百分位門檻），只能比量級。
3. **修正 11/04 文獻調查**：Marfo 2025 的 AUC 0.99 是監督式、在窗口網格裡挑出的最佳點，用重疊窗口做分層交叉驗證，可能洩漏；PIRD 的召回率 ≥ 0.99 沒有偽裝攻擊，實際誤報率 2–5%（目標 1%），而且每段錄製用自己注入前的正常段校準。這兩篇不能當「專門方法遠勝我們」的證據。
4. **偽裝攻擊可能有時序痕跡**：ROAD 的偽裝版是事後把注入報文前面那條合法報文刪掉做出來的（Verma 2024 p.21–22）。CAN-ODTL 只看 ID 也抓得到偽裝攻擊，作者自己歸因於時間不同步（p.7）。我們的輸入有同 ID 間隔，可能也吃到這個痕跡 → **要補「拿掉間隔欄位」的對照**（另一個代理也從 Fed-CALiBER、CANBERT 把時間戳放進輸入的角度提出同一點）。
5. **預訓練模型用在 ROAD 的只有 CANMentor 一篇**（2026/11/5 預印本），監督式。用預訓練或語言模型做 CAN 入侵偵測的 9 篇裡，7 篇只用 HCRL 系列（Car-Hacking 等），幾乎都滿分。
6. **沒人比較過「文字預訓練權重」和「同架構從零訓練」**；只用正常流量做遮蓋填空的 CAN 模型都只看 ID。這兩點是本研究可以主張的空白。

## ROAD 上的成績（偽裝攻擊在前）

| 論文 | 方法 | 輸入 | 標籤 | 攻擊 | 評估單位 | 數字 | 出處 |
|---|---|---|---|---|---|---|---|
| Moriano 等，JISA 98:104392（2026） | 4 種線上非深度學習方法 | 解碼訊號，內插 100 Hz | 只用正常（1 段約 1 小時） | 13 個偽裝檔 | 窗口 0.5–4 秒；每個攻擊檔內算 AUC 再平均 | 最好的方法網格平均 μ／網格最佳：相關訊號 0.35/0.60、冷卻液 0.66/1.00、車速 0.49/0.62、倒車燈滅 0.61/0.75、倒車燈亮 0.59/0.69 | 全文，Table 2 p.15（本機 arXiv v3） |
| Marfo、Moriano 等，IEEE TIFS 20（2025） | node2vec 圖＋訊號統計，隨機森林 | ID 轉移圖＋解碼訊號 | 監督式＋SMOTE | 5 類偽裝 | 窗口 2–15 秒；分層 5-fold | 最佳點 AUC 0.99（3–8 秒）；網格平均 0.94–0.96 | 全文，arXiv v2 Table III、VIII |
| STATGRAPH，Wang 等，arXiv 2311.07056v2 | GCN | 原始 ID＋位元組 | 監督式 | 5 類偽裝 | 逐訊息；沒按錄製分 | 各類 F1 0.933–0.996；表名是「Best Test Results」 | 全文，Table V p.10 |
| CANShield，Shahriar 等，IEEE IoT-J（2023） | 多視角 CNN 自編碼器 | 只挑 7 個被攻擊的訊號＋相關訊號 | 只用正常 | 5 類偽裝 | 50 步 | AUROC ≈ 1.00（只有圖） | 全文，p.8–9、p.12 |
| Koltai、Ács、Gazdag，ACSW'26，arXiv 2606.30430 | 重做 CANShield、CANet | 解碼訊號 | 只用正常 | 訊息竄改類 | 1 秒窗口；門檻取測試集最佳 F1 | CANShield AUC 75.3%、F1 65.69；CANet AUC 67.3%、F1 15.57 | 全文，Table III、V、VI |
| CAN-ODTL，Rajapaksha 等，VehicleSec 2023 | GRU＋注意力預測 ID | 只用 ID 序列 | 只用正常；門檻用另一份正常資料 | 4 類注入＋3 類偽裝 | 100 ms 窗口 | macro-F1 99.8–100%，誤報 0–0.1% | 全文，Table II p.7 |
| Moriano 等，AutoSec 2022 | 訊號分群相似度 | 解碼訊號 | 只用正常 | 13 個偽裝檔 | 整個檔判一次 | F1 89.9–93.6%，FPR 13.64% | 全文，Table III p.6 |
| Guerra 等，CSCS'24，arXiv 2408.17235 | RF／LightGBM／LCCDE／LSTM 多分類 | 原始 ID＋位元組 | 監督式＋SMOTE | 注入＋偽裝＋fuzzing | 逐訊框；80/20（很可能隨機） | LSTM 平均 F1 **0.5963**（兩個代理都核到）；LCCDE 0.3212；偽裝各類 F1 0–0.86 | 全文，Table 6、7 |
| PIRD，Hegde 等，arXiv 2608.05548v2 | 每個 ID 的殘差＋Isolation Forest | 14 個統計量 | 只用正常 | 16 個注入檔，**沒有偽裝** | 單一 ID 30 條；每個檔自己校準 | 召回率 0.997–1.000，但 FPR 0.020–0.053；F1 0.27–0.90 | 全文，Table VI |
| Koltai 2026（注入部分） | MBA-OCSVM 等 | ID、頻率、位元組 | 只用正常 | 注入類 | 同上 | MBA-OCSVM F1 96.32；AssocRules 68.12 | 全文，Table III |
| Blevins 等，AutoSec 2021 | 4 種時間型 | 同 ID 間隔 | 只用正常 | 16 個注入檔 | 逐訊息；門檻取測試集最佳 | Binning F1 0.990；AUC-PR 82.2–87.6% | 全文，Table II p.5 |
| Verma 等，PLOS ONE 2024（ROAD 原始論文） | — | — | — | — | — | 沒有基準測試（p.25：不在本文範圍） | 全文 |

- Accelerator 攻擊沒有任何論文報成績（沒有公開標籤）。
- MKF-ADS 2025［學校授權］在 ROAD 只有預測曲線圖，沒有數字。
- 沒核對、不要引用：Sharmin 等 ICSCA 2023、DESC-IDS（FGCS 2023，摘要說 ORNL 準確率 98.80%）。

**我們的偽裝攻擊（分段老師，前 5 條平均）對照 Moriano JISA 的 μ**：相關訊號 0.858（0.35）、冷卻液 0.589（0.66）、車速 0.990（0.49）、倒車燈滅 0.881（0.61）、倒車燈亮 0.987（0.59）。設定不同（他們在攻擊檔內算 AUC、用解碼訊號、窗口長 10–75 倍），只當量級參考。冷卻液是唯一他們比較好的一類。

## 預訓練／語言模型用在 CAN

| 論文 | 模型 | 起點 | 輸入 | 標籤 | 資料集 | 數字 | 出處 |
|---|---|---|---|---|---|---|---|
| **CANMentor**，Liu 等，arXiv 2611.07853（2026/11/5，預印本） | Qwen2.5-1.5B/7B、OPT-2.7B＋LoRA，蒸餾給車上 BiLSTM | 預訓練權重 | 64 條窗口，數值編碼器直接進嵌入層 | 監督式 | **ROAD**＋Car-Hacking，5 台車非 IID | 車 V4 Macro F1 0.778 → 0.969–0.972；偽裝攻擊有沒有分開評估看不出來 | 全文（Claude 另核對了 arXiv 摘要頁） |
| CAN-BERT，Alkhatib 等，AICCSA 2022 | 4 層小 BERT | 從零 | **只有 ID** | 只用正常（遮蓋填空） | HCRL 系列 | F1 0.81–0.99 | 全文 |
| CANBERT，Nwafor 等，ICMLA 2022 | RoBERTa 架構 | 從零 | 欄位串成文字（含時間戳） | 預訓練用正常，之後監督 | Car-Hacking | 全部 1.00，SVM 也 1.00 | 全文，Table II p.5 |
| LSF-IDM，arXiv 2308.01237 | bert-base，蒸餾給 BiLSTM | 文字預訓練 | 單一訊框 | 監督式 | Car-Hacking | 老師 F1 約 100 | 全文，Table 5 p.14 |
| Li & Fu，arXiv 2311.12074 | BERT、SecureBERT、LLaMA-2＋LoRA | 文字預訓練 | 原始 log 文字 | 監督式 | Car-Hacking，隨機 70/30 | 0.999993 | 全文，Table III p.12 |
| PA-JJAMA，IEEE MASS 2025 | SecureBERT、LLaMA-2/3 | 文字預訓練 | 問答文字 | 監督式 | Car-Hacking | 幾乎全是 1.000000 | 全文，Table IV |
| Fed-CALiBER，IEEE Access 2025 | 4 層小 BERT，聯邦 | 從零 | 含時間戳的文字 | 預訓練用正常，之後監督 | HCRL 系列 | F1 0.995–0.9999 | 全文，p.10 |
| KDBC，IEEE TIFS 2025［學校授權］ | BERT 蒸餾給 CNN-BiLSTM | 預訓練（沒寫哪個） | 42 個特徵轉文字 | 監督式 | 車用乙太網路＋can-train-and-test | F1 0.997 | 全文 |
| CAN-QA，arXiv 2604.24935 | 7 個 7–9B LLM，不微調 | 預訓練 | 文字化窗口問答 | 零樣本 | Car-Hacking | 是非題 47–59% | 全文 |
| Foundation CAN LM，Esashi 等，IEEE IV 2026 | 50M | 只在 CAN 上預訓練 | 解碼訊號 1 Hz | — | 專有資料；做碰撞偵測，不是入侵偵測 | F1 76.1%，輸給 GLM 81.1% | 全文，Table I |

只看摘要或二手：Nam 2021（雙向 GPT 讀 ID 序列，只用正常流量）、CAN-Former（IECON 2023）、IoV-BERT-IDS（TVT 2025）、Jo & Kim 2024、CAN-BiGRUBERT 2026、Salah 2025、CANalyze-AI 2025。能辨識資料集的都是 HCRL 系列。

## Car-Hacking 太簡單的證據

- Verma 2024：p.1「too easily detectable」；p.16 攻擊檔後面有 22 秒到約 3000 秒的空白；p.17 攻擊時車沒在開，「does not seem like a good choice, even for testing a simple detector」。
- Lazeski 2026：p.138 DoS 都是 ID 0x000、全零；p.139–140 決策樹直接用絕對時間戳切；p.141「the bottleneck is dataset realism, not model choice」。只針對逐訊框監督式。
- Shahsavari SoK（arXiv 2607.10914）：p.7「F1-scores above 99% are routine」，Table V 標成「Trivial attacks」。它說正常資料是停車時錄的，跟 Verma、CAN-MIRGU 相反，引用要小心。
- PIRD §V-B：只看「有沒有新 ID 或固定位元組」的規則在每種攻擊都超過 F1 0.99。
- 還在用的理由：可比性、確認重做的方法對（Guerra、Koltai），以及當對照組顯示跟 ROAD 的落差（STATGRAPH、PIRD；Koltai 的 AssocRules 在 Car-Hacking F1 98.81、ROAD 68.12）。

## 對本研究的影響

| 項目 | 影響 |
|---|---|
| Car-Hacking | 維持 D30：考平台（RQ1）和文獻對照，不拿來證明老師強 |
| 跟文獻比較的寫法 | 照設定分組比，不跟監督式或測試集挑門檻的數字直接比 |
| 間隔欄位 | 要補拿掉間隔的對照，排除偽裝攻擊的時序痕跡（待使用者決定） |
| 預訓練對照從零 | 文獻空白，維持當主要對照 |
| CANMentor | 最接近的相關研究，論文要寫清楚差別：我們車上沒有攻擊標籤 |

## 可以直接對照的論文和程式（11/07 傍晚，第三個代理）

「直接對照」有兩種：把他們的方法放到我們的切分上跑；或用他們的評估方式算我們的分數。【碼】＝看過 repo 的檔案，【全】＝讀過全文。

| 候選 | 程式 | 輸入 | 只用正常資料 | 評估方式 | 放到我們切分上跑 | 用他們的方式評我們 |
|---|---|---|---|---|---|---|
| Koltai 2026 | CrySyS/Cross-Dataset-Study-of-Automotive-IDS-Evaluation，GPL-3.0，有 ROAD 讀檔、重做 MBA-OCSVM、AssocRules、FlowNGram、CANShield、CANet【碼】 | MBA 等讀原始報文；CANShield、CANet 讀訊號 CSV | 是 | 1 秒窗口、有一條攻擊報文就算攻擊、所有檔合起來算、門檻取測試集最佳 F1 | MBA-OCSVM：只用 CPU，約 0.5–1 天；CANShield 要下載訊號 CSV（338 MB）、GPU，約 2–4 天 | 可行 |
| Moriano JISA 2026 | pmoriano/benchmarking-unsupervised-online-IDS-masquerade-attacks，MIT；缺解碼和 100 Hz 內插那段，路徑寫死【碼】 | 解碼訊號 | 是 | 13 個偽裝檔；窗口 0.5–4 秒網格；每個檔內算 AUC、同類平均，報網格平均和最佳【全 p.9–11】 | 補解碼 1–2 天 | **可行，最值得做** |
| Blevins AutoSec 2021 | pmoriano/can-time-based-ids-benchmark，GPL-3.0【碼】 | 只用 ID 和時間 | 是 | 10 個測功機正常檔訓練；16 個注入檔合起來、逐條標籤；AUC-PR＋最佳 F1【全 §II】 | 幾小時，CPU | 可行（老師有逐條分數） |
| CAN-ODTL 2023 | 沒有公開；前身 CAN-CID 的程式不完整【碼】 | 只用 ID | 是 | 100 ms 窗口、7 個檔 | 重寫 1–2 天，有風險 | 勉強 |
| CANShield 原作者 | 不支援 ROAD、沒有授權條款【碼】 | — | — | — | 用 Koltai 的版本 | 不可行 |
| PIRD | 沒有程式【全】 | — | — | 沒有偽裝攻擊 | 不建議 | 不建議 |

監督式的（只當上限參考）：Guerra（lorenzo9uerra/CAN-IDSs-on-the-ROAD，MIT）、Marfo（billmj/GraphML-CONTROLLER-AREA-NETWORK-Attack-Detection，MIT）、STATGRAPH（沒有授權條款）。

**要注意**

- 這些論文都拿**整段攻擊錄製**當測試。我們的訓練組含攻擊錄製裡沒有注入的塊（D37），要用他們的方式評我們，得先重練一個**只用正常錄製（ambient）訓練**的老師，不然會洩漏。
- Koltai 的 ROAD 讀檔照 readme 讀 `injected_aid`、`injection_data`，跟實際欄位 `injection_id`、`injection_data_str` 不同（代理的推論，沒拿 JSON 驗證）；跑他們的程式時用我們自己的逐條標籤。
- Koltai 的門檻取在測試集，報的時候要註明；我們另外並列「驗證組第 99 百分位」的結果。
- GPL-3.0 的程式不複製進本 repo，放在 repo 外當外部工具跑，或自己重寫。
- 沒核對：有人稽核 ROAD 的時間戳，說相鄰報文間隔的中位數剛好是 1 或 2 µs（dql529/ids-benchmark-validity-audit，只看 README）。跟間隔欄位消融有關，之後要查。
