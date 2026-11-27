# C07 門檻用正常資料的分位數

- 問題：審查和調查時反覆出現：門檻怎麼定才站得住、窗口誤報率代表什麼。
- 結論：**用正常驗證資料的分位數定門檻有依據**（INDRA、CANet、CAN-ODTL），而且比多數論文嚴謹：多數論文不交代，或在測試集上挑。但**窗口誤報率不能當部署規格**：一個窗口只有 56 ms，1% 等於每小時約 639 個超門檻窗口。狀態 ✅

## 證據

| 來源 | 門檻做法 | 核對 | 日期 |
|---|---|---|---|
| CANet，Hanselmann 等，IEEE Access 2020 | 每個訊號：驗證集誤差的 99.99% 分位（§3.2） | ✅ Claude 原文 | 11/16 |
| CAN-ODTL，VehicleSec 2023 | 「all thresholds must be chosen based on the benign datasets. Therefore, a separate benign dataset is used」（§IV-C） | ✅ Claude 原文 | 11/16 |
| INDRA，Kukkala 等 2020 | 正常驗證集的 99.9 百分位 | 🟡 Codex 原文 | 11/16 |
| PLM-NIDS（arXiv 2606.00155） | 正常驗證分數的第 95 百分位；基礎模型論文裡唯一這樣做的 | 🟡 代理原文 | 11/16 |
| LAnoBERT 2023 | 最佳 F1 的門檻用測試集挑：「The best F1 score threshold cannot be determined in advance」；另報不受門檻影響的 AUROC | ✅ Claude 原文 p.11 | 11/16 |
| Blevins 2021、Koltai 2026 | 門檻取測試集上最佳 F1 | ✅ 先前讀過（2.2-11） | 11/08 |
| 基礎模型入侵偵測 31 篇 | 13 篇沒交代（隱含 0.5）；4 篇在測試集挑；CAN 論文沒有一篇用正常分數的分位數 | 🟡 代理原文 | 11/16 |
| Cho & Shin 2016（CIDS）、Sagong 2019、Xiang 2026 | 用 CUSUM 或事件合併做告警；Xiang 報每小時誤報事件（11.1 次／小時） | ✅ Sagong 原文；📄 Cho、Xiang 摘要 | 11/16 |

## 我們的數據

- ROAD 正常流量平均 2,272 條／秒（12 個正常錄製共 24,149,519 條、2.95 小時），128 條窗口 56.3 ms，一小時約 63,900 個窗口（Claude 11/16 用 frames 快取算的，也記在 `docs/advisor-review-2026-11-16.md`）。
- 窗口誤報率 1%＝每小時約 639 個超門檻窗口；1.33% 約 850 個；0.1% 約 64 個。
- 門檻只用 1,000 個窗口估時，3 個種子的門檻只差 0.17，偵測率就從 22% 跳到 44%；改用 8,334 個校準窗口後較穩（2.2-14）。

## 建議寫法

> 門檻僅以正常驗證資料的第 99 百分位決定，不使用任何測試標籤（同 CANet、CAN-ODTL 的做法）。由於窗口長度僅 56 ms，窗口層級的誤報率不等同於部署時的告警頻率；告警事件率將於車端模型階段以順序累積（CUSUM）評估。

## 還沒解決的

- 告警層（CUSUM）延後到學生模型（`docs/advisor-review-2026-11-16.md`）。

## 相關

C06、D30、D36、`docs/steps/2.2-14-screening.md`。
