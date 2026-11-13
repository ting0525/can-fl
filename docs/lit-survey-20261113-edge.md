# 邊緣裝置上的 CAN 入侵偵測：前人量了什麼（2026-11-13）

RQ3（車上判斷夠不夠快）要量哪些項目的依據。使用者 11/13 問「其他論文接上樹莓派之後在測量什麼」。

**做法**：本機論文庫（`論文文件\08-參考文獻\論文庫\`）挑 14 篇講邊緣裝置或輕量化的論文，用 PyMuPDF 抽全文，讀**實驗設定和量測的段落、表格**（不是逐字讀全文）。其中 11 篇真的把 IDS 放上樹莓派、Jetson、微控制器或車用閘道器量過；另外 3 篇沒有（Aljabri 2025 T-ITS 沒在裝置上量；Park 2026 預印本是 IoT 不是 CAN；LSF-IDM 2023 只在伺服器 GPU 上跑）。抽出來的文字放在 Claude 的暫存資料夾，沒進 repo（含［學校授權］論文）。

## 每篇量了什麼

| 論文 | 論文庫分類 | 裝置 | 量了什麼 | 代表數字 | 出處 |
|---|---|---|---|---|---|
| MTH-IDS，Yang 等，IEEE IoT-J 2022 | 03 | 樹莓派 3（1 GB） | 每筆報文的處理時間、模型大小 | Car-Hacking 0.574 ms／筆、2.61 MB | Table XI p.14；III-D 節 p.5 |
| FSL-IDS，Huang 等，IEEE IoT-J 2025 | 06 | 樹莓派 4（8 GB）、Jetson Nano（2 GB） | 每個樣本的推論時間（5 次平均）、記憶體、前處理時間、聯邦通訊量；另在實車（2016 Silverado）重播攻擊，但偵測在筆電上跑 | 3.8 ms／6.3 ms、15.28 MB；1,000 條報文轉圖 12 ms；通訊量 116.27 MB（集中式 775.13 MB） | Table IX p.13；p.7；p.12 |
| RDFL-IDS，Huang 等，IEEE IoT-J 2026 | 06 | 樹莓派 4B（只做推論，訓練在工作站） | 參數量、檔案大小、平均和第 95 百分位延遲、吞吐量、CPU 使用率、記憶體峰值；聯邦通訊量 | 4.7 萬參數、0.21 MB；4.60／7.40 ms；217 窗口／秒；CPU 23.6%；86.4 MB | Table XIV p.15；p.8 |
| Fed-CALiBER，Bimmo 等，IEEE Access 2025 | 06 | 樹莓派 5（**在板上訓練**） | 模型大小、推論時間、訓練時的 CPU 和記憶體、跑完 10 輪的時間 | 13 MB；3–4 ms／樣本（批次 16）；訓練時 CPU 60–70%、0.6 GB；10 輪約 7.5 分鐘 | 「Resource usage and efficiency」一節 |
| FL-IDS，Bhavsar 等，IEEE Access 2024 | 06 | 樹莓派 4 × 2 或 4＋Jetson Xavier 當伺服器 | 訓練時間、處理時間、準確率 | — | 第 IV、V 節 |
| WCNC 2026（Lightweight NN Distillation for Real-Time CAN Bus IDS） | 07 | 樹莓派當 ECU，接上真的 CAN 匯流排（其他 ECU 用 Arduino） | CPU、記憶體、溫度、準確率；C++＋SocketCAN，每 10 條判斷一次 | CPU ≤ 0.5%、最高 47.6°C | 第 VI 節 p.4 |
| LiPar，Zhang 等，IEEE T-ITS 2025 | 05 | Jetson Orin Nano 車規 ECU（TW-T206） | 重播 Car-Hacking、ROAD 的攻擊；推論延遲；CPU 和記憶體閒置率 | 推論 20–50 ms（平均約 32 ms）；資源調度每 100 ms 多 5–8 ms | Table VIII |
| MKF-ADS，Cheng 等，IEEE TVT 2025 | 07 | Jetson AGX Xavier，裝在實車 | 參數量、FLOPs、MACs、記憶體；**收集資料的時間和偵測時間分開報** | 1,952 參數；偵測 2.28 ms | Table IV、V |
| KDBC，Li 等，IEEE TIFS 2025 | 07 | 車用安全閘道器 InchTek A1000Plus＋實車（東風猛士 817） | 注入攻擊後的偵測效果 | 沒找到延遲數字 | p.13 |
| LC-IDS，Im 等，IEEE ESL 2025 | 05 | nRF52840 微控制器（Cortex-M4 64 MHz） | RAM、快閃記憶體、延遲、每次推論的耗能；指出總延遲＝收集＋前處理＋推論＋找出攻擊時間點 | RAM 26.44 kB、快閃 20.44 kB、11.08 ms、0.037 mJ | Table IV p.3 |
| FlEdge-CAN，ICCIT 2025 | 06 | ESP32-S3 微控制器（TinyML，int8 量化） | 快閃記憶體、CPU、FLOPs、每次推論的耗能、推論時間；聯邦學習是模擬的 | 1.65 MB、32 ms | Table IV |

## 大家最常量的項目（11 篇）

| 類別 | 篇數 | 哪幾篇 |
|---|---|---|
| 推論時間 | 8 | MTH、FSL、RDFL、Fed-CALiBER、LiPar、MKF、Im、FlEdge |
| 記憶體 | 6 | FSL、RDFL、Fed-CALiBER、MKF、WCNC、Im |
| 模型大小或參數量 | 6 | MTH、RDFL、Fed-CALiBER、MKF、Im、FlEdge |
| CPU 使用率 | 5 | RDFL、Fed-CALiBER、FlEdge、WCNC、LiPar |
| 在裝置上偵測攻擊（重播或實車） | 5 | RDFL、WCNC、LiPar、MKF、KDBC |
| 耗能或溫度 | 3 | Im、FlEdge、WCNC |
| 裝置上的訓練成本 | 2 | Fed-CALiBER、FL-IDS |
| 延遲百分位數、吞吐量 | 1 | RDFL |
| 背景訓練時偵測會不會變慢、換模型會不會漏看 | 0 | — |

**11 篇全部用實體板子**，沒有一篇用「限制 CPU」模擬。

## 讀完的三點

1. **「低於 10 ms」的單位各篇不同**。這個標準出自 MTH-IDS III-D 節：美國交通部的安全服務延遲 10–100 ms、V2X 10–20 ms，所以「每筆報文」要在 10 ms 內。但 FSL-IDS 算「每個樣本」，RDFL-IDS 算「每個 40 條的窗口」。我們的單位是 128 條的窗口，要講清楚，不能直接拿數字比。
2. **要算進湊滿窗口的時間**。Im 2025 和 MKF-ADS 都把收集資料的時間另外算。我們的 128 條在 ROAD 約 54 ms 到齊、Car-Hacking 約 85 ms（每 10 ms 約 15 條），比推論本身還長，「攻擊到第一次警報」要包含這段。
3. **要看跟不跟得上流量**（Claude 自己的計算，論文沒有討論）：RDFL-IDS 的實車流量約 995 條／秒、窗口步長 1，等於每秒要判斷約 995 個窗口，但它報的吞吐量是 217 窗口／秒。

## 給 RQ3 的建議（還沒定，D41）

| 項目 | 參考 |
|---|---|
| 每窗口判斷時間：平均＋第 95 或 99 百分位 | RDFL |
| 吞吐量對上進來的流量 | RDFL 的數字；比較方式是 Claude 加的 |
| 攻擊到第一次警報（含湊滿窗口的時間） | Im、MKF |
| 記憶體峰值、模型檔大小、參數量 | RDFL、FSL、MTH |
| CPU 使用率 | RDFL、Fed-CALiBER |
| 背景訓練時以上各項的變化 | Fed-CALiBER 只量了訓練本身的成本，沒量對偵測的影響 |
| 換模型時漏掉的窗口 | 沒人量 |
| 溫度（選做）；耗能要另接電表 | WCNC；Im、FlEdge |
