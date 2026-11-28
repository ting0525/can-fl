# C01 用計時分支補注入攻擊（冷卻液）

- 問題：使用者 11/16「計時分支補這個做法有論文使用或是佐證說明嗎」
- 結論：**概念有依據，組合沒有前例。**「注入靠時間、偽裝靠內容」「計時方法適合慢的 ID」「依 ID 特性分給不同偵測器」都有論文；但「語言模型老師＋計時方法」沒找到先例，而且直接取最大會拖累偽裝攻擊。狀態 ⚠️

## 證據

| 來源 | 內容 | 核對 | 日期 |
|---|---|---|---|
| Verma 等，PLOS ONE 19(1):e0296879，2024（ROAD） | 偽裝版是「removing the legitimate target ID frames preceding each injected frame」做出來的，時間特性跟注入版不同 | ✅ Claude 原文 §4.1.2 | 11/16 |
| Blevins 等，AutoSec 2021，arXiv 2101.05781 | 偽裝攻擊、Accelerator 不改時間特性，不在計時方法的範圍 | 📄 摘要（2.2-12 紀錄） | 11/13 |
| **Pollicino、Stabili、Marchetti 2023**，arXiv 2307.04561，DOI 10.1145/3604913 | §6.1.1：Otsuka14、Song16／Gmiden16、Moore17、Olufowobi20「the overall detection performance … increases by simulating the attack on messages with higher cycle times」；注入量少（≤ 10 條／秒）時「Otsuka14 achieves higher detection performance」。例外：Cho16 相反；Olufowobi20 對週期最長的報文偵測率是 0 | ✅ Claude 原文（arXiv HTML） | 11/16 |
| **CANova**，Nichelini、Pozzoli、Longari、Carminati、Zanero，Computers & Security 128:103166，2023 | 依 CAN ID 的特性分類，再把報文交給計時（flow）或內容（payload）偵測器；內容偵測器負責「不改報文流、只改內容」的攻擊 | 📄 摘要／DBLP（全文 PDF 403） | 11/16 |
| 同上 | 週期 ID 注入時計時模組 F1 0.9985、TPR 1、FPR 0.00004；用解碼訊號，沒有用 ROAD | 🟡 Codex 原文（Tables 7、10） | 11/16 |
| Kriegel 等，SDM 2011；Zimek、Campello、Sander，SIGKDD Explorations 2013 | 無監督偵測器的分數先正規化再做 ensemble | 📄 摘要 | 11/13 |
| Koltai 等 2026，arXiv 2606.30430 | 注入、偽裝用不同方法（MBA-OCSVM、CANShield）分開評 | ✅ 先前讀過（2.2-11） | 11/08 |

## 我們的數據（2.2-12，v1 切分）

| 做法 | 冷卻液注入 | 偽裝攻擊（整段錄製，Moriano 規則） | 判讀 |
|---|---|---|---|
| 老師單獨 | 0.581 | 0.894 | — |
| 老師和間隔 z 分數直接取最大 | 改善 | **0.803** | ❌ 拖累偽裝 |
| ③ 準時的 ID 看「早到」（CANova 式，CV ≤ 0.05、n ≥ 100，排除 0xFFF） | AUC **0.992** | 不影響 | ✅ 方向對 |
| 同上，在 1% 誤報的門檻 | 偵測率 **0** | — | 分數上限 10：正常約 1.3% 已頂到 10，q99＝10，攻擊也＝10，嚴格大於比不過 |
| 同上，拿掉上限（事後分析） | 全抓到 | 其他攻擊偵測率 0.245 → 0.14–0.20 | 有取捨 |

## 建議寫法

> 注入攻擊與偽裝攻擊的本質不同：前者改變報文的時間特性，後者只改內容（Verma 2024；Blevins 2021）。計時型偵測器在週期較長的 ID 上表現較好（Pollicino 2023），CANova（Nichelini 2023）依 ID 特性將報文分派給計時或內容偵測器。本研究借用此分工概念，僅對高度週期性的 ID 使用單條報文的早到分數，並以正常資料共同校準兩個分支的總誤報率；直接取兩者最大值會降低偽裝攻擊的偵測（0.894 → 0.803）。

## 還沒解決的

- 拿掉分數上限，並在正常資料上設定兩個分支合起來的總誤報率（Codex 建議：老師 0.9%、計時 0.1%）。
- CANova 的全文數字 Claude 沒親自核對。
- 時間不夠時，這條寫成未來工作即可。

## 相關

`docs/steps/2.2-12-injection-fusion.md`（另一個工作階段沒做完的紀錄，沒進 git；11/29 搬到筆電的 `C:\Users\asd45\data\can-fl\archive\2.2-12-wip-20261129\`，路徑照舊）、`docs/advisor-review-2026-11-16.md`、C02。
