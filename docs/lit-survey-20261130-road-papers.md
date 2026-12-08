# 用 ROAD 做實驗的論文：做了什麼、成效如何（2026-11-30）

使用者（11/30）：老師想看用 ROAD 訓練的論文和它們的成效，要整理有哪些論文用這個資料集、做了什麼。

這份延續 `lit-survey-20261107-road.md`（11/07）和 `lit-survey-20261116-fm-road.md` 附錄 B（11/16），補上 11/16 之後新找到的論文，並把原本只看過摘要的盡量換成全文。

## 怎麼找的

- **引用紀錄**：Semantic Scholar 上引用 ROAD 論文的有 110 筆（11/16 是 102 筆），OpenAlex 有 174 筆（它把 PLOS ONE、arXiv、Zenodo 三個版本合成一筆）。逐筆看引用句或摘要，分出「自己拿 ROAD 做實驗」和「只在相關研究提到」。
- **沒引用 PLOS ONE 版的**：另外用網路搜尋、arXiv、OpenAlex 全文搜尋、GitHub 找。例如 MIDS 只引用 2021 年的 NDSS 海報。
- **讀全文**：5 個代理分頭讀全文，逐篇筆記在附錄 [`lit-survey-20261130-road-papers-appendix.md`](lit-survey-20261130-road-papers-appendix.md)（英文）。主對話今天回到原文核對了 15 篇的關鍵數字。
- **讀不到的**：IEEE Xplore、ScienceDirect、ACM、Springer 擋了程式抓取。這些論文沒有開放版本時只看摘要，沒有用任何繞過付費牆的方法。

**核對程度**

| 標記 | 意思 |
|---|---|
| ✅ | 主對話開了原文，看到那張表或那段（今天，或 `reports/teacher-results-presentation/refs.md`、`claims/C08` 記錄過的） |
| 🟡 | 代理讀了全文（今天或 11/07、11/16），主對話沒有親自核對 |
| 📄 | 只看了摘要或引用句 |
| 💻 | 只看了公開程式 |
| 🔁 | 別篇論文轉述的數字 |

**名詞**

- 注入版：在真報文後面多送假報文（ROAD 稱 fabrication 或 targeted ID）。偽裝版：把真報文刪掉，再送假的（masquerade）。
- 按錄製切：訓練和測試用不同的錄製檔。同一段錄製內切：同一個檔的報文或窗口，隨機或照時間前後分到訓練和測試。
- 門檻取測試集最佳：看了測試標籤才決定門檻，數字偏樂觀。

## 結論

找到 53 篇自己拿 ROAD 做入侵偵測實驗的論文（另 1 篇很可能有）。其中 41 篇有 ROAD 的成效數字，35 篇的數字來自全文。

1. **數字高低主要看實驗設定。**
   - 用攻擊標籤訓練的，常見 F1 0.96–1.00：MOO-IDS 0.96–0.97、CANLP 0.997、MIDS 0.992、MR-TCN 0.997、ACHILLES 0.998、CANBERT+ 多數檔 0.99。這些高分多半來自訓練和測試用同一批錄製（隨機切、前後切，或沒寫怎麼切）。例外是 ARGUS（摘要說切分時群組不重疊，沒說按什麼分組，AUROC 0.9998）和 Diez（按錄製切，但門檻用攻擊標籤擬合），細節都不清楚。
   - 監督式也有低的：CANDOR 0.66、LiPar 0.83、FluxGraph 0.49–0.65、Guerra 的多分類 0.60。
   - 同一篇換設定就差很多。Guerra 的 LSTM 每種攻擊各訓練一個二元模型時 F1 都是 1.00，全部攻擊合成一個多分類時平均只剩 0.60。MOO-IDS 拿掉「100 ms 內同 ID 的次數」等特徵後，F1 從 0.96 掉到 0.34–0.36。
   - 別人重做常常掉很多。CANShield 自報 AUROC 約 1.00，Koltai 重做是 F1 0.66（AUC 0.75），MIDS 重練的簡化版 F1 0.53。StatGraph 自報各類 F1 0.93–1.00，FluxGraph 表裡的 StatGraph 只有 0.11–0.62（FluxGraph 沒說是不是自己重跑）。
2. **只用正常資料訓練的，注入抓得到，偽裝難。**
   - 注入會改變報文頻率，所以看時間或頻率的方法就很高：Blevins 的 Binning F1 0.99、Koltai 的 MBA-OCSVM 0.96。兩者的門檻都取測試集最佳。
   - 偽裝低很多：Moriano 2026 的 AUC 0.59–0.71，Koltai 重做的 CANShield F1 0.66。
   - 門檻用另外的正常資料定、按檔案切的 Xiang 2026，召回率只有 0.12（AUROC 0.79）。
   - 例外是只看 ID 的 CAN-CID、CAN-ODTL，偽裝也接近 100%。它們用 100 ms 窗口，只測 3–4 個目標，沒測水溫。CAN-ODTL 作者自己說，偽裝抓得到是因為時間不同步，也就是 ROAD 做偽裝版時刪掉真報文留下的痕跡。
3. **偽裝比注入難，水溫最難。** ATHENA 注入 F1 0.97–0.99，偽裝 0.71–0.92。水溫：CANBERT+ 注入 0.62、偽裝 0.18；PhantoMasq AUC 0.83（AUC-PR 0.22）；Moriano 2026 為 0.66；CAN-CID、CAN-ODTL 沒測。水溫只有 1 段錄製、43 條注入報文。
4. **換一台車測，幾乎都接近亂猜。** Car-Hacking 訓練、ROAD 測試：Obafemi F1 0.14，Khreasat 的時速表 AUC 0.43。ACHILLES 在 SAD 訓練、ROAD 測試，準確率 0.52–0.75。TEV-IDS 要用少量有標籤的 ROAD 資料校準，macro-AUC 才超過 0.92。
5. **Accelerator 沒有人報偵測成效**，因為它沒有逐條標籤。Xiang 2026 只畫了分數分布，其他論文都排除。
6. **用 ROAD 做聯邦學習或多車的很少。**
   - Marfo 4 篇研究聯邦學習要選哪些客戶端，只用相關訊號的偽裝版，模型是一般的 MLP，準確率 90–91%。
   - CANMentor 有 5 台 Non-IID 的車和雲端 LLM 老師，但是監督式，沒有聯邦聚合。
   - 另一篇 2026 年的聯邦論文（Multimedia Tools and Applications）讀不到內容。
   - 找到的論文裡，沒有「車上只有正常流量」的聯邦學習。
7. **很多論文報逐條報文的準確率，被大量正常報文撐高。** CA-QIRL 準確率 0.978，F1 只有 0.17。FluxGraph 準確率 0.98，F1 0.49–0.65。Agbo（SaT-CPS）準確率 97.85%，MCC 0.70。
8. **C09 的空白還在。**
   - 新找到最接近我們設定的是 Xiang 2026：只用正常資料、門檻用另外的正常資料、讀內容和時間、按檔案切。但它只報攻擊家族層級，召回率 0.12。
   - Chevalier 2021 把 5 個目標的注入版、偽裝版逐檔分開報，但方法是檢查各欄位可接受的值，規則從哪些錄製學、訓練和測試有沒有分開都沒寫清楚。
9. **報告時建議照設定分組講**，不要把監督式、同一批錄製切出來的 0.99，跟只用正常資料的數字放在同一欄比（同 11/07 的建議）。

## 跟我們的結果對照

規則不同的不能直接比，「規則」欄註明哪些是照對方規則重算的。

| 比什麼 | 對方 | 我們 | 規則 | 出處 |
|---|---|---|---|---|
| 偽裝五類平均 AUC | Moriano 2026，每類取 4 方法最好的：0.656 | 較早的老師 0.881 ± 0.022；只用 highway_long 訓練 0.914 ± 0.015 | 照 Moriano 規則重算（同 13 檔、180 組窗口） | `claims/C08`、`steps/2.2-15` |
| 偽裝五類平均 AUC | PhantoMasq（監督式），36 組設定平均 0.924 | 老師 1.5 epochs 3 種子 0.906；3 epochs seed 0 0.946；學生（蒸餾 B）0.951 ± 0.028 | 我們的 ROAD v2 測試集，規則不同 | `results/literature/README.md`、`project-status.md` |
| 注入 | Koltai：MBA-OCSVM F1 96.32% | v1 老師 F1 88.3% | 照 Koltai 規則（1 秒窗口、門檻取測試集最佳） | `results/literature/README.md` |
| 注入 | Blevins：Binning AUC-PR 0.876 | v1 老師 0.230 ± 0.011 | 照 Blevins 的逐條標籤（攻擊時段內被攻擊 ID 的正常報文也算正例） | 同上 |
| 操作點 | — | 老師 q99 門檻：偵測率 60.4%、誤報 2.10%；學生：偵測率 88.6%、誤報 2.00% | 我們的 ROAD v2 測試集 | `project-status.md` |

- 照 Moriano 規則重算的是較早的老師；最新的老師還沒照這個規則重算（`project-status.md`）。

## 論文清單

### 一、只用正常資料訓練（跟我們同類）

| 論文 | 做了什麼 | 用了 ROAD 哪些 | 訓練、切分、門檻 | ROAD 成效 | 核對 |
|---|---|---|---|---|---|
| Blevins 等，AutoSec 2021（[arXiv 2101.05781](https://arxiv.org/abs/2101.05781)） | 比較 4 種只看報文時間的方法 | 10 段台架正常錄製訓練；16 個注入檔測試（3 個 Fuzzing、13 個注入） | 按錄製切；逐條報文；門檻取測試集最佳 F1 | 最好的 Binning：F1 0.990、AUC-PR 0.876；Mean：AUC-PR 0.689 | ✅ |
| Chevalier 等，Informatics and Automation 2021（[DOI](https://doi.org/10.15622/ia.20.4.4)） | 從正常報文學每個欄位可接受的值（characteristic functions），跟小型神經網路比 | 全部注入檔、偽裝檔逐檔報；不含 Accelerator | 規則從正常報文學，沒寫用哪些錄製；神經網路是監督式；訓練和測試沒分清楚 | 規則法：多數檔 F1 1.0；倒車燈關偽裝 #3 為 0，倒車燈開偽裝 #1–3 為 0.001、0.340、0.578。神經網路：水溫注入、偽裝都是 0 | ✅ 表 2 |
| CAN-CID，Rajapaksha 等，CyCon 2022（[論文集 p.309](https://ccdcoe.org/uploads/2022/06/CyCon_2022_book.pdf)） | GRU 用前後各 10 個 ID 預測中間的 ID，加上同 ID 間隔的上下限；不看內容 | 10 段正常訓練、2 段定門檻；Fuzzing，加 4 個目標（相關訊號、時速表、倒車燈開、倒車燈關）的注入版和偽裝版；沒有水溫 | 按錄製切；100 ms 窗口；窗口門檻 0.01 用格子搜尋挑，沒寫用哪份資料 | F1 注入：Fuzzing 100%、相關訊號 91%、其他 100%。偽裝：相關訊號 89%、倒車燈開 99%、其他 100% | ✅ 表 II、III |
| Moriano 等，AutoSec 2022（[arXiv 2201.02665](https://arxiv.org/abs/2201.02665)） | 解碼訊號做階層分群，比較有沒有攻擊的錄製的分群相似度 | 13 個偽裝檔 | 整個檔判一次 | F1 89.9–93.6%，誤報率 13.64% | 🟡 |
| CANShield，Shahriar 等，IEEE IoT-J 2023（[arXiv 2205.01306](https://arxiv.org/abs/2205.01306)） | 多個時間尺度的 CNN 自編碼器，讀解碼訊號 | 5 類偽裝；只挑被攻擊的訊號和相關訊號 | 約 3 小時訓練、30 分鐘測試；門檻用正常訓練損失的分位數 | AUROC 約 1.00（只有圖） | ✅ |
| CAN-ODTL，Rajapaksha 等，VehicleSec 2023（[PDF](https://www.ndss-symposium.org/wp-content/uploads/2023/02/vehiclesec2023-23088-paper.pdf)） | GRU 加注意力預測 ID 序列，車上可用新的正常資料繼續訓練；只看 ID | Fuzzing；時速表、倒車燈開、倒車燈關的注入版和偽裝版（共 7 檔） | 按錄製切；兩個門檻都用另一份正常資料定；100 ms 窗口 | F1 99.8–100%，誤報 0–0.1%（注入、偽裝都是） | 🟡 |
| Koltai 等，ACSW'26（[arXiv 2606.30430](https://arxiv.org/abs/2606.30430)） | 在 7 個資料集重做 5 種方法，檢查評估方式的影響 | 注入檔給讀原始報文的 3 個方法；偽裝檔給讀訊號的 2 個方法 | 1 秒窗口；門檻取測試集最佳 F1 | 注入：MBA-OCSVM F1 96.32%（bACC 96.49%、MCC 93.28%）、AssocRules 68.12%、FlowNGram 63.30%。偽裝：重做的 CANShield F1 65.69%（AUC 75.3%）、CANet 15.57%（AUC 67.3%） | ✅ |
| Moriano 等，JISA 2026（[arXiv 2406.13778](https://arxiv.org/abs/2406.13778)） | 比較 4 種不用深度學習的線上方法，並量每個窗口的偵測時間 | 1 段約 1 小時的正常錄製訓練；13 個偽裝檔 | 每段攻擊錄製內算 AUC、同類平均；掃 180 組窗口 | 每類取 4 方法最好的平均 AUC：相關訊號 0.71、水溫 0.66、時速表 0.64、倒車燈關 0.68、倒車燈開 0.59（五類 0.656）；單一設定最高 0.69–1.00 | ✅ |
| PIRD，Hegde 等（[arXiv 2608.05548](https://arxiv.org/abs/2608.05548)） | 每個 ID 算 14 個統計量，扣掉正常行為後用 Isolation Forest | 16 個注入檔（含 Fuzzing）；沒有偽裝 | 每段錄製用自己注入前的正常段校準 | 召回率 0.997–1.000，但誤報率 0.020–0.053；F1 0.27–0.90（Fuzzing 0.27） | 🟡 |
| XIPHOS，Jiang 等，IEEE TIFS 2025（[DOI](https://doi.org/10.1109/TIFS.2025.3616624)、[程式](https://github.com/wangkai-tech23/XIPHOS)） | 400 條報文建成 ID 轉移圖，用圖對比學習取特徵，再用 KitNET 自編碼器打分 | 程式只用 13 個偽裝檔（錄製 1、2 訓練，3 測試） | 偵測器只用正常窗口訓練 | PhantoMasq 轉述 AUC 75%；論文讀不到 | 💻 🔁 |
| Xiang 等，Electronics 2026（[DOI](https://doi.org/10.3390/electronics15204865)） | 每 0.05 秒窗口算 12 維殘差（ID、位元組、間隔、轉移的偏離），用 Isolation Forest 打分 | 10 段台架正常錄製分成適應、校準、測試（5 種切法）；Fuzzing、注入、偽裝只報家族層級；Accelerator 只畫分數 | 按檔案切；門檻用另外的正常校準檔（α = 0.05）；2.4 秒區塊 | AUROC 0.793、AUPRC 0.503（攻擊區塊佔 0.29–0.48）、召回率 0.117、誤報率 0.052；5 種切法有 3 種完全沒報警 | ✅ 摘要、🟡 表 3 |
| EDESC-IDS，Tan 等，CMC 2026（[DOI](https://doi.org/10.32604/cmc.2026.075959)） | 卷積自編碼器加深度子空間分群 | 只有 3 項：倒車燈開注入、倒車燈開偽裝、倒車燈關注入 | 不用標籤，但分群階段用了含攻擊的錄製；ROAD 的切分沒寫 | F1 96.02%、98.70%、98.10% | ✅ 表 6 |

### 二、用攻擊標籤訓練（監督式）

| 論文 | 做了什麼 | 用了 ROAD 哪些 | 訓練、切分、門檻 | ROAD 成效 | 核對 |
|---|---|---|---|---|---|
| StatGraph，Wang 等（[arXiv 2311.07056](https://arxiv.org/abs/2311.07056)；IEEE TMC 2025） | 多視角統計圖加 GCN，讀 ID 和位元組 | 5 類偽裝 | 逐訊息，沒按錄製切；表名是「最佳測試結果」 | 各類 F1 0.933–0.996 | 🟡 |
| Baldini，Information 2023（[DOI](https://doi.org/10.3390/info14110605)） | 1、2、3 個 ID 的序列直方圖餵 1D CNN；不看內容 | Fuzzing 和 5 個注入目標；沒有偽裝 | 窗口隨機 3/4 訓練、1/4 測試，重複 40 次；超參數用同一批結果挑 | 錯誤率 0.0022、漏報率 0.0164 | ✅ 表 7 |
| Guerra 等，CSCS'24（[arXiv 2408.17235](https://arxiv.org/abs/2408.17235)） | 比較 RF、LightGBM、LCCDE、LSTM 等 | Fuzzing、5 個注入、5 個偽裝；Accelerator 排除 | SMOTE；80/20（沒寫是否隨機）；逐條報文 | 全部合成一個多分類：LSTM 平均 F1 0.596、LCCDE 0.321（偽裝各類 0–0.86）。每種攻擊一個二元模型：LSTM 全部 1.00 | 🟡 |
| Marfo 等，IEEE TIFS 2025（[arXiv 2408.05427](https://arxiv.org/abs/2408.05427)） | ID 轉移圖（node2vec）加訊號統計，用隨機森林等分類 | 5 類偽裝 | SMOTE；重疊窗口做分層 5-fold | 最佳點 AUC 0.99（3–8 秒窗口）；網格平均 0.94–0.96 | 🟡 |
| CANLP，Balasubramanian 等，IEEE TDSC 2025 | ID 和內容的字元 n-gram TF-IDF，再用 DNN、SVM、RF | 只用偽裝 | 去重複、欠採樣、隨機 80/20 | DNN F1 0.997（RF 0.995、SVM 0.982） | 🟡 學校授權 |
| LiPar，Zhang 等，IEEE T-ITS 2025（[arXiv 2311.08000](https://arxiv.org/abs/2311.08000)） | 輕量平行學習模型 | 沒寫用哪些檔 | 沒寫 | F1 82.82%、準確率 83.99%、AUC 91.29% | 🟡 學校授權 |
| Aljabri 等，IEEE T-ITS 2025 | 輕量、可調整的資料驅動 IDS | 相關訊號、時速表、水溫、倒車燈（沒分注入、偽裝）；排除 Fuzzing | 過採樣或 SMOTE；70/15/15 | 誤報率 0.0003；其他只在混淆矩陣圖 | 🟡 學校授權 |
| MR-TCN，Hellemans 等，IEEE T-ITS 2025（[DOI](https://doi.org/10.1109/TITS.2025.3590301)） | 多解析度 TCN 讀原始位元組（64 條 × 12 位元組），做成 FPGA 加速器 | Fuzzing、注入、偽裝；Accelerator 排除 | 各錄製切窗後按類別合併，再 60/20/20 | F1 99.75%（沒分攻擊） | ✅ |
| Hybrid-CNN，Agbo 等，IEEE IoT-J 2025（[DOI](https://doi.org/10.1109/JIOT.2025.3582118)） | 1D-CNN 加 BiLSTM | Fuzzing、注入 | 沒看到 | 準確率 99.73%、MCC 0.940、誤報率 ≤ 0.00045；每條 0.535 ms | 📄 |
| Agbo 等，SaT-CPS 2025（[DOI](https://doi.org/10.1145/3716816.3727970)） | 深度學習 IDS，類別加權、隨機搜尋調參 | 沒寫 | 沒看到 | 準確率 97.85%、MCC 0.697、誤報率 0.0036 | 📄 |
| ATHENA，Wang 等（[arXiv 2503.17067](https://arxiv.org/abs/2503.17067)） | 雲端用分群和物理知識挖出內容規則，車上用 LSTM 產生時間規則，車端比對規則 | 相關訊號、水溫、時速表、倒車燈的注入版和偽裝版（倒車燈開、關合成一列） | 切分和標籤用法都沒寫清楚 | F1 注入 0.971–0.989。偽裝：相關訊號 0.917、時速表 0.866、水溫 0.714、倒車燈 0.712 | ✅ 表 II |
| MOO-IDS，Hao 等，Sci. Rep. 2026（[DOI](https://doi.org/10.1038/s41598-026-68795-x)） | 多目標最佳化的輕量 IDS；特徵含 100 ms 內同 ID 次數、位元組偏離 | Fuzzing、5 個注入、5 個偽裝 | RBM 資料擴增；分層隨機 80/20；逐條報文 | 注入 F1 0.968、偽裝 0.963；拿掉頻率等特徵後 0.363、0.338 | 🟡 |
| Hossain & Moriano，IEEE CSR 2026（[arXiv 2602.02781](https://arxiv.org/abs/2602.02781)） | 測淺層模型和 DNN 受對抗擾動（FGSM、BIM、PGD）的影響 | Fuzzing 和 5 個注入；沒有偽裝 | 逐條隨機 70/30 | 沒擾動時 MCC 約 0.908（DT、RF、XGB）、DNN 0.845；PGD ε=5 時時速表攻擊有 19–53% 變成漏報 | 🟡 |
| CANDOR，Pasandi 等，JACN 2026（[PDF](https://www.jacn.net/vol14/JACN-V14N2-300.pdf)） | ID 和時間、內容分兩支的輕量模型，測內容被擾動時的穩健性 | 抽 25,000 條正常、4,000 條攻擊 | 切分沒寫 | F1 0.657；PGD 擾動後保留 96.4%；偽裝類 F1 0.281 | 🟡 |
| Diez 等（[arXiv 2609.15772](https://arxiv.org/abs/2609.15772)） | 把報文編碼成脈衝序列 | 28 段錄製、攻擊佔 3.06%；沒寫哪些檔 | 錄製層級 60/10/30；門檻用訓練組的攻擊標籤擬合 | J_hybrid 0.985、攻擊偵測率 1.000、事件誤報率 0.015 | 🟡 |
| CANBERT+，Won 等，USENIX VehicleSec 2026（[PDF](https://www.usenix.org/system/files/vehiclesec26-won.pdf)） | 一條報文一個詞元的 BERT（6 層），先在正常報文做遮蓋填空，再對每個檔監督式微調；不用時間 | 29 個檔（Fuzzing、注入、偽裝） | 每個檔前 80% 訓練、後 20% 測試 | F1：相關訊號 0.99–1.00、時速表 #3 0.99、倒車燈關 #1–2 0.99（注入、偽裝都是）；水溫注入 0.62、偽裝 0.18（RF 都是 1.00）。13 個檔的測試段沒有攻擊，所以倒車燈開、Fuzzing 沒有 F1 | ✅ 表 5 |
| MIDS，Liu 等（[arXiv 2606.18599](https://arxiv.org/abs/2606.18599)） | Bi-Mamba 讀 ID、1D-CNN 讀內容，兩支融合；100 條窗口 | 沒寫用了哪些檔 | 5 個連續時間區塊做 5-fold，中間隔 100 條 | F1 99.21%、誤報率 0.17%；他們重練的 CANShield（簡化版）F1 53.10% | ✅ 表 V |
| ACHILLES，Mowla 等，IEEE T-ITS 2026（[開放版本](https://miun.diva-portal.org/smash/get/diva2:2073473/FULLTEXT02.pdf)） | 10 條窗口的特徵（含原始時間戳），用演化式搜尋挑 DNN、RF | 沒寫用了哪些攻擊 | 20% 訓練、80% 測試（沒寫是否隨機）；窗口步長 1 | ROAD 內：RF F1 0.998，加他們的特徵 0.9998。換車（ROAD 和 SAD 互測）：準確率 0.50–0.80 | ✅ 表 IV |
| CA-QIRL，Anwer 等（[arXiv 2606.07804](https://arxiv.org/abs/2606.07804)） | 量子啟發的強化學習分類器 | 解碼訊號；從所有錄製隨機抽 15 萬列（攻擊佔 0.2%） | 逐列隨機分層切；SMOTE 只用在訓練 | 準確率 0.978、召回 0.985、AUC 0.996，但 F1 只有 0.166 | ✅ 表 3 |
| PhantoMasq，Ameen 等（[arXiv 2611.26094](https://arxiv.org/abs/2611.26094)） | ID 轉移圖加解碼訊號統計，2 層 GCN | 13 個偽裝檔，加 1 段正常錄製 | 每段錄製前 70% 訓練、後 30% 測試，再切窗口；每段錄製一個模型 | 36 組窗口設定平均 AUC：相關訊號 0.999、時速表 0.988、倒車燈關 0.913、倒車燈開 0.888、水溫 0.831（AUC-PR 0.218，隨機約 0.054）；每窗口 4.7 ms（Apple M4 CPU） | ✅ |
| FluxGraph，Xiong 等，Research Square 2026 預印本（[DOI](https://doi.org/10.21203/rs.3.rs-9967125/v1)） | 動態圖注意力加記憶模組 | 時速表、倒車燈關、倒車燈開的偽裝版 | 沿用 StatGraph 的協定 | F1 0.653、0.575、0.494；同一張表的 StatGraph 只有 0.621、0.106、0.210；準確率都約 0.98 | ✅ 表 5 |
| Singh 等，IEEE Access 2026（[DOI](https://doi.org/10.1109/ACCESS.2026.3675250)） | CNN-LSTM，把 payload 拆開處理 | 偽裝、注入、混合情境 | 沒看到 | F1 偽裝 0.9976、注入 0.9578 | 📄 |
| ARGUS，Khan 等，IEEE IoT-J 2026（[DOI](https://doi.org/10.1109/JIOT.2026.3732757)） | 窗口序列 Transformer 打分，用 conformal 方法控制誤報、決定回應等級 | 沒寫 | 摘要說群組不重疊；標籤用法沒寫 | AUROC 0.9998；每窗口 0.80 ms | 📄 |

### 三、換車測試（在別的資料集訓練，ROAD 當測試）

| 論文 | 做了什麼 | 用了 ROAD 哪些 | 訓練、切分、門檻 | ROAD 成效 | 核對 |
|---|---|---|---|---|---|
| Obafemi，WJARR 2026，「Do CAN Intrusion Detectors Travel?」（[PDF](https://wjarr.com/sites/default/files/fulltext_pdf/WJARR-2026-2509.pdf)） | 樹模型逐條報文偵測；提出不靠 ID 的特徵，用目標車的正常資料校準 | Fuzzing、注入；沒有偽裝；部分標籤靠啟發式規則 | 同資料集：按時間 60/40。換資料集：一個訓練、另一個測試 | ROAD 內 F1 0.88。ROAD→OTIDS 0.98、ROAD→Car-Hacking 0.70；OTIDS→ROAD 0.02、Car-Hacking→ROAD 0.14、SynCAN→ROAD 0.48 | ✅ 表 2、🟡 圖 2 |
| Khreasat 等，Sensors 2026（[DOI](https://doi.org/10.3390/s26102964)） | 200 條窗口的統計、ID 轉移、圖結構特徵；換資料集時用 Mahalanobis 異常分數 | Fuzzing、相關訊號、時速表（沒寫是注入版還是偽裝版） | Car-Hacking 的正常資料訓練，用 ROAD 正常資料校準，在 ROAD 測試 | ROC-AUC：相關訊號 0.81–0.83、Fuzzing 0.62–0.63、時速表 0.41–0.43 | ✅ |
| TEV-IDS，Peng 等，VTC2026-Spring（[DOI](https://doi.org/10.1109/VTC2026-Spring68026.2026.11757317)） | 不看 ID 的意義，用間隔、內容熵、位元變化做特徵圖，接輕量分類器 | 沒寫 | CAN-MIRGU 訓練（按檔案切），ROAD 用少量有標籤資料校準 | macro-AUC 超過 0.924 | 📄 |

### 四、聯邦學習或多車

| 論文 | 做了什麼 | 用了 ROAD 哪些 | 訓練、切分 | ROAD 成效 | 核對 |
|---|---|---|---|---|---|
| Marfo 等 4 篇：ICNC 2025（[arXiv 2501.15038](https://arxiv.org/abs/2501.15038)）、CCGridW 2025（[arXiv 2503.15448](https://arxiv.org/abs/2503.15448)）、CCNC 2025 兩篇（arXiv 2502.00036、2503.05700） | 聯邦學習裡選哪些客戶端參與，以減少通訊；偵測模型是一般的 MLP | 只用相關訊號的偽裝版；另一個資料集是 UNSW-NB15 | 「3 小時訓練、30 分鐘測試」 | ICNC：準確率 90.3%、AUC 0.88；CCGridW：準確率 91.4% | 🟡 兩篇、📄 兩篇 |
| CANMentor，Liu 等（[arXiv 2611.07853](https://arxiv.org/abs/2611.07853)） | 雲端 LLM 老師（Qwen2.5-1.5B/7B、OPT-2.7B 加 LoRA）定期蒸餾給車上 1 MB 以下的 BiLSTM；沒有聯邦聚合 | Fuzzing 和 5 類偽裝 | 監督式；時間區塊約 1/3 訓練、1/3 測試、1/3 線上；5 台車 Dirichlet α=0.5 Non-IID | 車 V4 macro-F1 0.778 → 0.969–0.972；車 V3 水溫 F1 0.012 → 0.837–0.933 | 🟡 |
| Alqahtani & Kumar，Multimedia Tools and Applications 2026（[DOI](https://doi.org/10.1007/s11042-026-21937-9)） | 時間感知的輕量 IDS，加聯邦學習和隱私保護（只從標題知道） | 跟 Car Hacking、CAN-MIRGU 一起當三個測試資料集 | 讀不到 | 讀不到 | 📄 引用句 |

### 五、確認用了 ROAD，但拿不到 ROAD 的成效

| 論文 | 做了什麼 | 為什麼沒數字 | 核對 |
|---|---|---|---|
| Al-Jarrah 等，ICICS 2023（[DOI](https://doi.org/10.1109/ICICS60529.2023.10330534)） | 比較 GaussianNB、KNN、DT、RF、LSTM、CNN | 摘要只寫「高準確率」，全文付費 | 📄 |
| Sharmin 等，ICSCA 2023（[DOI](https://doi.org/10.1145/3587828.3587861)） | 重做 4 種統計型、2 種機器學習型 IDS，測注入和偽裝 | 摘要沒數字；結論是熵和頻率法較好，其他方法 MCC 低 | 📄 |
| Le 等，Knowledge-Based Systems 2024（[DOI](https://doi.org/10.1016/j.knosys.2024.112091)、[程式](https://github.com/d41sys/CAN-AE-Transformer-IDS)） | 時間嵌入 Transformer 加自編碼器做多分類 | 全文付費。程式裡注入、偽裝是兩條流程，窗口在同一段錄製內隨機切 | 💻 |
| MKF-ADS，Cheng 等，IEEE TVT 2025 | 多知識融合的異常偵測 | ROAD 只有預測曲線圖 | 🟡 學校授權 |
| KG-ID，Sun 等，IEEE T-ITS 2025（[DOI](https://doi.org/10.1109/TITS.2025.3530155)、[程式](https://github.com/jingzhuwang/KG-ID)） | 用正常錄製建知識圖譜（DLC、固定位元、訊號範圍和變化率、週期），逐條檢查 | 全文付費；摘要只說實車偵測每條 0.031 ms | 💻 📄 |
| Guang 等，IEEE IoT-J 2026（[DOI](https://doi.org/10.1109/JIOT.2026.3717431)） | Transformer 預測報文，重建誤差轉成各 ID 加權的熵；只用正常資料 | 摘要的數字是幾個資料集合在一起算的 | 📄 |
| PMC-SPOR，Shao 等，IEEE SMC 2026（[DOI](https://doi.org/10.1109/SMC63593.2026.11789135)） | 開放集辨識：分類已知攻擊，拒絕沒看過的攻擊 | 摘要沒數字 | 📄 |
| TCT-IDS，Gong 等，ICCET 2026（[DOI](https://doi.org/10.1109/ICCET70051.2026.11659001)） | TCN 加 Transformer | 摘要只有 Car-Hacking 的數字 | 📄 |
| CAN-GraphiT，Hasan 等，IEEE Access 2025（[DOI](https://doi.org/10.1109/ACCESS.2025.3590241)） | 圖特徵和時間特徵進 Transformer | 準確率 98.45% 沒說是哪個資料集；PhantoMasq 轉述它偽裝攻擊準確率最高 98.66%，也沒說資料集 | 📄 🔁 |
| Jin 等，Information Sciences 2021（很可能有用，[DOI](https://doi.org/10.1016/j.ins.2021.08.010)） | 對數比例過採樣、去離群值、度量學習 | 只有 Baldini 表 7 轉述的 ROAD 錯誤率 0.001；Baldini 說它大幅改動了原始資料 | 🔁 |

### 六、用 ROAD 做別的事（不是訓練偵測模型）

| 論文 | 用 ROAD 做什麼 | 核對 |
|---|---|---|
| XiveNet，Lambert 等，ISPDC 2024（[DOI](https://doi.org/10.1109/ISPDC62236.2024.10705390)） | 混合式 CAN 測試台，重播 ROAD 流量，並在上面跑 ORNL 的時間型偵測 | 📄 |
| PrefixCAN-Signal，ITSC 2025（[DOI](https://doi.org/10.1109/ITSC60802.2025.11423236)） | 自動從 ROAD 報文抽出訊號欄位 | 📄 引用句 |
| CANsec over CAN XL 的後量子金鑰協商（2026） | 用 ROAD 的一段正常錄製（drive basic short）當背景流量 | 📄 引用句 |
| READ-Bench（[arXiv 2609.32123](https://arxiv.org/abs/2609.32123)） | 時間序列的歷史案例檢索，ROAD 是 12 個資料集之一 | 🟡 |

### 七、只有程式、沒找到論文

| 程式 | 內容（照 README，沒有跑過） |
|---|---|
| BusRecall（Zenodo 10.5281/zenodo.21889098） | 跨車的持續學習，比較 can-train-and-test 和 ROAD |
| dql529/ids-benchmark-validity-audit | ROAD 時間戳稽核，見下一節 |
| Mohamedsaied8/Paper_FTC2026 | 比較 Transformer 編碼器、解碼器在 ROAD 上的表現；隨機分層切窗口 |
| Etrlnx/pjt_1（Vaahan） | 圖 Transformer 自編碼器；按錄製輪替 6-fold，ROC-AUC 0.967 ± 0.005、F1 72.9% ± 14.8% |
| keeratpreet/canival-can-ids | 重做 CANival 並加上 ROAD；只對被攻擊的 ID 打分時，注入 F1 從 0.165 升到 0.926（測試時用了攻擊中繼資料） |
| shahriar0651/CANTropy | CANtropy 的程式能讀 ROAD，但論文只報 SynCAN |

### 八、查過，沒有拿 ROAD 做實驗

CANtropy（VehicleSec 2023，只報 SynCAN）、Islam 等的圖型 IDS（T-ITS）、GGNB、Refat 2021、NovelADS、CANova、Pollicino 等（ACM TCPS）、CANdito、X-CANIDS（說 ROAD 是測功機錄的，所以沒用）、PE-Detector、CAN-Former（IECON 2023）、Self-Attention Bottleneck（IECON 2024）、Lin 等（Electronics 2022）、Gül & Ertam（IAREJ 2025）、Sreelekshmi & Aji（IJSRNSC 2025，綜述）、Pasalkar（IJAM 2025）、Shortcut learning（Array 2026）、CAN-SAFE、EV 動力系統規格型 IDS（Electronics 2026）、CAN-BiGRUBERT、XAI-HybriNet Revisited、AI 代理記憶投毒（Information 2026）、PLOS ONE 2026 的 1D CNN-BiLSTM 加 focal loss（只用 Car-Hacking 2020）、CAN-QA、FedLiTeCAN、Deep Defence on Wheels、FSL-IDS、MSC-IDS、Hespeler（arXiv 2506.12183）、can-sleuth、TAN。

### 九、引用了 ROAD，但讀不到內容，無法判斷

DESC-IDS（FGCS 2023；舊筆記記「ORNL 準確率 98.80%」，這次沒核對到）、Alqahtani & Kumar 的 IDS-IVN（Computers & Electrical Engineering 2022）、Swessi & Idoudi（AINA 2022）、DriveGuardAI（IEEE Access 2026；三種切法的 macro-F1 0.58–0.73，但摘要沒說資料集）、TTIDS（IEEE Access 2022）、MSTE-CAN（Computers & Security 2026）、擴散模型異常偵測（JSA 2026）、HMLF-ADS（IoT-J 2026）、核電廠 CAN 異常偵測（NET 2026）、ETRHM（Ad Hoc Networks 2026）、生成式 AI IDS（Ad Hoc Networks 2026，可能是綜述）、Schmitz 等的油門踏板感測器（SENSORS 2024）、STC-GraphFormer（Vehicular Communications 2024）、King 等（IEEE BigData 2024）、Huraysi 等（High-Confidence Computing 2025）、POADEL-ID（IEEE Access 2024；把一個 2 萬筆、4 類的「CAN-BUS 資料集」引成 ROAD，但 ROAD 不是這種格式）、CANini（IEEE Access 2025，可能沒用）、6 篇 Springer 論文集章節。

## 要注意的

- **11/16 紀錄的更正與補充**
  - Koltai 的出處：arXiv 寫 ACSW'26 Workshop on Automotive Cyber Security；Semantic Scholar 給的 DOI（10.1109/EuroSPW72509.2026.00048）屬於 IEEE EuroS&P 2026 Workshops 論文集。兩者應該是同一場：ACSW 跟 EuroS&P 一起辦（推論，沒查大會網頁）。
  - CAN-CID 原本只有 CAN-ODTL 表 II 轉載的二手數字，這次讀了原文（CyCon 2022 論文集 p.309–330）。
  - Xiang 2026 原本只看摘要，這次讀了全文。
  - 11/16「沒確認」清單裡的 Guang 等（IoT-J 2026），就是第五類那篇用熵偵測的論文。
  - XIPHOS、KG-ID 原本列「查不到用什麼資料集」，這次從引用句和公開程式確認用了 ROAD。
- **ROAD 的時間戳**：有人在 GitHub 公開稽核結果（dql529/ids-benchmark-validity-audit，未經同儕審查）。它說 ROAD 相鄰報文間隔的中位數是 1 或 2 µs，64.1% 的間隔比 CAN 線上傳一條報文的最短時間還短。如果屬實，次毫秒級的時間特徵不可靠；同一 ID 的間隔（約 10 ms）影響較小。這裡只看了 README（💻）。
- **很多數字是挑最好的設定**：StatGraph 的表名是「最佳測試結果」；Marfo 報最佳點 0.99，而 PhantoMasq 列出 Marfo 公開結果裡各窗口設定的範圍是 0.24–0.97；PhantoMasq 表 III 是事後挑的最佳設定（正文用 36 組平均）。

## 來源與工作檔

- 代理逐篇筆記（英文，含頁碼、表號、網址）：[`lit-survey-20261130-road-papers-appendix.md`](lit-survey-20261130-road-papers-appendix.md)
- 代理下載的全文和引用紀錄放在主機一 `C:\Users\tim\.kiro\sessions\road-cites\`，不進 repo。
- 先前的調查：`lit-survey-20261107-road.md`、`lit-survey-20261116-fm-road.md`；文獻數據：`results/literature/`。
