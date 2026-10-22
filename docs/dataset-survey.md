# CAN 入侵偵測資料集調查（2026-10-22）

## 為什麼要調查

S7b 的 T3 發現：只用訊息數、只看正常資料的簡單高斯模型，就抓到 Car-Hacking 的四種攻擊（94–99%，誤報率 0.36%），不需要攻擊標籤，也不需要 MOMENT。如果論文只用 Car-Hacking，很難說明基礎模型有什麼用。

外部文獻也這樣說：

- ROAD 的論文（Verma 等人，PLoS ONE 2024）整理了公開的 CAN 資料集。它認為多數資料集的攻擊「太容易偵測，測不出方法的真正能力」。對 Car-Hacking 另外指出三點：每段攻擊結束後有很長的空白（DoS 約 22 秒，其他約 3000 秒）；攻擊時車子大概沒有在開；正常檔和攻擊檔的格式不同。
- 2026 年的跨資料集研究（arXiv 2606.30430）比較了 7 個資料集。Car-Hacking 接近飽和（最好的方法 balanced accuracy 98.8%）；ROAD 和 CrySyS 比較難，作者把這兩個列為比較值得用的新資料集。

## 關鍵概念：攻擊看不看得出時間上的變化

ROAD 的論文把攻擊分成兩類：

- **Timing transparent**：會改變訊息的頻率或 ID 分布，例如注入（fabrication）會多出訊息，暫停（suspension）會少掉訊息。只看頻率的偵測器抓得到。
- **Timing opaque**：頻率和 ID 分布都不變，例如**偽裝（masquerade）攻擊**：用假訊息取代原本的訊息，數量不變、只改內容。只看頻率的偵測器幾乎一定抓不到，要看內容（payload、訊號值）。

**我們目前的輸入只有「每 10 ms 每個 ID 的訊息數」（D06），所以只看得到 timing transparent 的攻擊。** 要測偽裝攻擊，輸入一定要加上內容（payload 或訊號值）。

## 資料集比較

| 資料集 | 車 | 攻擊 | 有偽裝攻擊（訊息數不變）？ | 格式 | 規模 | 授權 |
|---|---|---|---|---|---|---|
| **HCRL Car-Hacking**（現在用的） | 1 台（Hyundai YF Sonata） | DoS、Fuzzy、gear、RPM，都是注入 | 沒有 | CSV（時間、ID、內容） | 4 個攻擊檔各 40 分鐘以上，正常約 500 秒 | 學術使用 |
| **ROAD**（ORNL，2024） | 1 台（2010 年代中期，車型匿名） | Fuzzing；鎖定 ID 的注入（輪速相關訊號、時速表最大、水溫最大、倒車燈兩種）；油門攻擊（沒有注入訊息）；鎖定 ID 注入的偽裝版本 | **有**：每注入一則就刪掉前一則合法訊息，時間上看不出變化（模擬產生） | candump 原始紀錄（1 µs 時間戳）；17 個攻擊檔和所有正常檔另有**解碼成訊號的 CSV** | 正常約 3 小時、攻擊約 30 分鐘，壓縮檔 557 MB | CC BY 4.0（Zenodo） |
| **CrySyS**（2023） | 1 台（車型未公開） | 車速、引擎轉速兩個訊號；注入和偽裝兩種，各有固定值、重播、偏移、遞增、遞減 | **有**：只改內容，原本的訊息時間不變 | SocketCAN 紀錄 | 正常 26 段約 2.5 小時，攻擊 1,248 段 | 論文 CC BY 4.0，資料檔待確認（figshare） |
| **can-train-and-test**（2023） | **4 台、2 家廠牌**（2017 Subaru Forester、2016 Chevrolet Silverado、2011 Chevrolet Traverse、2011 Chevrolet Impala） | 9 種：DoS、雙重／三重偽造、fuzzing、gear、interval、RPM、車速、standstill、systematic；有行駛和不發動兩種模式 | 待確認（看起來多半是注入） | CSV、可重播的 .log | 待確認 | 待確認（DTU 資料庫） |
| **HCRL CHD 2020** | 1 台（Hyundai Avante CN7） | 預賽：flooding、spoofing、replay、fuzzing；決賽：4 種 spoofing、1 種 fuzzing，都是注入 | 沒有 | CSV（時間、ID、DLC、內容、標籤） | 預賽約 370 萬列 | IEEE DataPort 開放取用（要登入），未寫授權 |
| **SynCAN**（ETAS） | 合成資料 | plateau、continuous、playback、suppress、flooding | 有（plateau、continuous、playback 不改頻率） | 只有訊號值，沒有原始內容 | 10 個 ID、20 個訊號，訓練 16.5 小時 | 待確認；GitHub 已封存（2023） |

另有 CAN-MIRGU（2024，實際行駛中的自駕車，含模擬的偽裝和暫停攻擊），細節待查。

## 對論文的意義

| 選項 | 做法 | 好處 | 問題 |
|---|---|---|---|
| 一、只用 Car-Hacking | 不變，在論文裡寫成限制 | 不影響時程 | 「基礎模型能抓沒看過的攻擊」很難成立：簡單統計就做得到 |
| 二、加 can-train-and-test | 4 台不同車，正好是 FL 的 4 個客戶端 | 車種不同是**真正的 Non-IID**，FL 的故事更完整 | 攻擊多半還是注入，只看訊息數可能一樣很容易 |
| 三、加 ROAD（或 CrySyS） | 輸入加上訊號值（ROAD 已經解碼好），測偽裝攻擊 | 只看頻率的方法**已知會失敗**；訊號值就是時間序列，是 MOMENT 最擅長的；授權清楚（CC BY 4.0）、檔案小 | 要新做前處理和切分（輸入改成訊號），D06 要重新決定；大約多 1–2 週 |

**建議：選項三，用 ROAD 當第二個資料集。** 理由：

1. 這是「只看頻率會失敗、要看內容」的情境，最能測出基礎模型的表示有沒有用，也就是論文想證明的事。
2. ROAD 已經把 17 個攻擊檔和所有正常檔解碼成訊號的時間序列，前處理可以少做很多。
3. CC BY 4.0，可以合法使用和引用；557 MB，下載不麻煩。
4. 2026 年的跨資料集研究也把 ROAD 列為建議使用的資料集。

can-train-and-test 適合之後用來做「多車種的 FL」，可以等平台階段再評估。

這是範圍變更，會影響 S11–S14 的時程，要跟使用者（和指導教授）討論後再決定。

## 來源

- Verma 等人，*A comprehensive guide to CAN IDS data and introduction of the ROAD dataset*，PLoS ONE 2024：https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0296879 ；資料：https://zenodo.org/records/10462796
- *CAN We Trust Your Results? A Cross-Dataset Study of Automotive IDS Evaluation*，arXiv 2606.30430：https://arxiv.org/abs/2606.30430
- Gazdag、Ferenc、Buttyán，*CrySyS dataset of CAN traffic logs containing fabrication and masquerade attacks*，Scientific Data 2023：https://pmc.ncbi.nlm.nih.gov/articles/PMC10724224/
- Lampe、Meng，*can-train-and-test: A Curated CAN Dataset for Automotive Intrusion Detection*，arXiv 2308.04972：https://arxiv.org/abs/2308.04972
- HCRL Car Hacking: Attack & Defense Challenge 2020：https://ieee-dataport.org/open-access/car-hacking-attack-defense-challenge-2020-dataset
- SynCAN 的攻擊說明引自 CANShield（arXiv 2205.01306）和 INDRA（arXiv 2007.08795）
