# C05 其他論文的基礎模型都是監督式嗎

- 問題：使用者 11/16「所以其他論文的 foundation model 都是採用監督式訓練做訓練的嗎」
- 結論：**大多數是**：31 篇裡 19 篇用了攻擊標籤；只用正常資料的 8 篇。**CAN 上只用正常資料的都是從零訓練的小模型；用公開預訓練權重、只用正常 CAN 適應，沒有前例。**狀態 ✅

## 證據（`docs/lit-survey-20261116-fm-road.md` 附錄 A，代理讀全文的 31 篇）

| 訓練方式 | 篇數 | 例子 |
|---|---|---|
| 監督式微調 | 15 | LSF-IDM、Li & Fu（SecureBERT／LLaMA-2）、PA-JJAMA、CANMentor、KDBC、MOMENT 接線性分類頭等 |
| 先用正常（未標註）資料預訓練，再用標籤微調 | 4 | CANBERT、Fed-CALiBER、CC-IDPS、CANBERT+（全是 CAN） |
| **只用正常資料** | **8** | Bi-GPT、CAN-BERT（CAN，從零）；LogBERT、LAnoBERT（日誌，從零）；PLM-NIDS；**FL-TFlow**（公開小模型＋LoRA、只用正常流量、聯邦）；TimesFM、MOMENT（零樣本） |
| 只下提示 | 2 | CAN-QA、From Flows to Words |
| 其他 | 2 | Good Enough to Learn（弱標籤）、Tri-LLM |

核對：🟡 代理原文。Claude 抽查 LAnoBERT（✅ 原文 p.11：「The best F1 score threshold cannot be determined in advance」）。

另外：蒸餾的論文（LSF-IDM、KDBC、CANMentor）老師都是監督式；**沒有人把只用正常資料的老師的異常分數蒸餾給學生**。

## 建議寫法

> 現有以基礎模型進行 CAN 入侵偵測的研究多依賴攻擊標籤進行微調；僅使用正常流量者皆為從零訓練之小型模型（如 CAN-BERT、Bi-GPT）。本研究以公開預訓練權重為起點，僅以正常 CAN 流量適應，並將其異常分數蒸餾至車端模型，符合車上缺乏攻擊標籤的實際情況。

## 還沒解決的

- FL-TFlow 的出處和細節 Claude 還沒親自核對；它是最接近的參考，引用前要讀。

## 相關

C04、C10、`docs/lit-survey-20261116-fm-road.md`。
