# 學生模型期末考（2.3-22，2026-12-31，只考一次）

規則、名單、程式都在考以前提交（`d5da84a`）。紀錄和怎麼讀在 [2.3-22](../../docs/steps/2.3-22-exam-revision.md)。這裡只有成績和鎖定檔；每一窗的分數和權重在主機二 `~/data/can-fl/student-road/runs/student-final-20261231/`。**不能重考。**

| 檔 | 內容 | sha256 開頭 |
|---|---|---|
| [`judge/README.md`](judge/README.md)、`judge/result.json` | 四關和修訂後四項並列的判定、逐次的數字 | `afd180b163bc`、`817fcfbbd87c` |
| [`teacher-compare/README.md`](teacher-compare/README.md)、`teacher-compare/result.json` | 需不需要老師模型：老師模型教、兩張表教、只練填空（全部類型和藏起一類） | `f277c7d18328`、`7c5beb21b87f` |
| `model-lock.json` | 考試以前鎖定的模型名單、步數、雜湊 | `69602564aa86` |
| `weights.json` | 228 份權重的核對 | `d9a13e15b4a9` |

主要結果（`S1+dense`，5 個種子，10 類攻擊，誤報固定約 1%）：

| | 偵測率 | AUROC |
|---|---:|---:|
| 沒有知識包（`S1`） | 43.8% | 0.934 |
| **有知識包（`S1+dense`），開發集挑存檔** | **95.2%** | **0.993** |
| 有知識包，直接用最後一步 | 90.9% | 0.989 |
| 用真實標籤教（`C`） | 98.0% | 0.997 |

- 照修訂後的規則：四項全過。照原本的登記：**沒有全過**，攻擊開始前的誤報五次共 169 窗（2.56%），上限 165 窗。兩個都要寫。
- 知識包沒有的那一類：老師模型教 55.4%、兩張表教 66.2%、只練填空 45.0%。
- 逐類的對齊表在 [`student-followup-20270101/tables`](../student-followup-20270101/tables/README.md)。
