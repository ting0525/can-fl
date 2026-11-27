# C06 要報哪些指標（Jiao 只報四個合理嗎）

- 問題：使用者 11/16「他只有測量 Accuracy、Recall、Precision、F1，這樣合理嗎？」「我的測量項目到底要有哪些」
- 結論：**Jiao 在它的設定（監督式、補平衡）下合理；你的設定（只用正常資料、攻擊佔比會變）只報這四個不夠。**對齊 Jiao 報這四個加混淆矩陣，另加誤報率、AUROC、門檻規則、測試集攻擊佔比。狀態 ✅

## 證據

| 來源 | 內容 | 核對 | 日期 |
|---|---|---|---|
| Jiao 等，IEEE IoT-J 2025 | 二元分類；SMOTE-Tomek＋CGAN 補平衡；指標式 (13)–(16)：Accuracy、Recall、Precision、F1，另有混淆矩陣（Table II） | ✅ Claude 原文（本機，學校授權，只摘事實） | 11/16 |
| 同上 §V-A | 照段落順序：先補資料再切 60/20/20，測試集可能含合成樣本 | ✅ Claude 原文（是從段落順序讀出來的，引用前再確認） | 11/16 |
| 基礎模型入侵偵測的 31 篇 | F1 24 篇、Recall 21、Precision 20、Accuracy 18、模型大小 14、推論時間 11、誤報率 7、AUROC 6、AUPRC 1、MCC 0；**只用正常資料訓練的 8 篇沒有一篇報 Accuracy** | 🟡 代理原文 | 11/16 |
| ROAD 論文 | 只用正常資料的多報 AUROC（Moriano 2026、Xiang 2026）、誤報率（Moriano 2022、CAN-ODTL） | ✅／🟡（`lit-survey-20261107-road.md`） | 11/07、11/16 |

## 我們的數據：同一個模型，只換攻擊佔比

新模型（全部公開資料，種子 0），偵測率 0.635、誤報率 2.0% 不變（`results/teacher-road-screen/basic-metrics.md`）：

| 攻擊佔比 | Accuracy | Precision | F1 |
|---|---|---|---|
| 67.6%（我們的測試集） | 0.747 | 0.985 | 0.773 |
| 50%（像 Jiao 補平衡） | 0.808 | 0.969 | 0.768 |
| 14.4%（v2 測試組實際） | 0.930 | 0.842 | 0.724 |
| 1%（接近上路） | **0.977** | **0.243** | 0.351 |

攻擊越少 Accuracy 越高，但 Precision 掉到 0.243：Accuracy 最好看的時候最難用。

## 建議寫法：最終的測量項目

| # | 項目 | 為了對照誰 |
|---|---|---|
| 1 | AUROC：整體、不含 Accelerator、每種攻擊 | Moriano 2026 |
| 2 | Accuracy、Precision、Recall、F1＋混淆矩陣，寫明攻擊佔比和門檻怎麼定 | Jiao 2025 |
| 3 | 誤報率（整體、每段正常錄音） | 入侵偵測必備；Moriano 2022 |
| 4 | bACC、MCC | Koltai 2026 |
| 5 | 用論文規則重算（Moriano、Koltai） | 同考卷比 |
| 6 | 3 個種子的平均 ± 標準差 | 穩定性 |
| 補充 | 誤報 1%、0.1% 時偵測率（診斷點）；攻擊佔 50%、1% 時換算的 Accuracy／Precision／F1 | 說明數字會隨考卷變 |
| 學生另加 | 模型大小、推論時間（樹莓派）、聯邦通訊量 | 文獻很少做；RQ3 |

## 還沒解決的

- 這張測量清單要跟教授確認。

## 相關

C07、C08、`scripts/teacher_road_basic_metrics.py`、`docs/lit-survey-20261116-fm-road.md`。
