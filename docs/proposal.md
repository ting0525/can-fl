# 車用 CAN 入侵偵測的聯邦學習平台：提案

- 版本：2026-11-04 新規劃（Claude 整理，給使用者和接手的 Codex）
- 狀態：**指導教授還沒確認**。研究問題沿用 10/27 修訂版提案；執行規劃是 11/04 跟使用者重新定的：7 大項、23 個小項（IoTtalk 的 3 項後來合成 1 張）、模組化、盡量同時進行，**先不排時程、先不規劃論文寫作**。
- 正本：repo `docs/proposal.md`。論文文件裡的是副本；桌面 `CAN-FL 碩論\1 規劃` 放的是指向正本的捷徑。
- 取代了：之前的 12 區塊（`docs/blocks.md`）、7 個里程碑（`docs/milestones.md`）、實驗矩陣（`docs/experiments.md`）。那些檔案留作歷史，跟這份衝突時以這份為準。

## 目錄

0. 給 Codex：先看這裡
1. 我在做什麼（簡單版）
2. 背景與定位
3. 研究問題
4. 系統設計
5. 規劃：7 大項和小項
6. 模組和介面
7. 資料與驗證方式
8. 不做的事
9. POC 留下什麼
10. 環境、工具和規則
11. 待決事項
12. 要讀的論文
13. 文件位置

---

## 0. 給 Codex：先看這裡

1. **進度和任務看 Markplane**：`& "$env:LOCALAPPDATA\markplane\markplane.exe" ls`（筆電）。Epic＝7 大項，任務＝小項，標題開頭是編號（例：`1.3 介面規格`）。網頁：`markplane serve --open`，port 4200。
2. **規劃已合回 main**（2026-11-04，使用者決定）：`.markplane/`、本提案、`docs/handover.md` 等都在 main。只有使用者明確要求才提交或推送。
3. **一步一步做**：開工前用表格列步驟給使用者確認；做完一步回報，確認後才做下一步。用繁體中文、表格、具體數字。
4. **下一步是 1.3 介面規格**：它是唯一要先完成的小項，定好之後 2、3、4 的小項都能同時做。1.1、1.2 也可以先做。
5. **不能做的事**：密碼和 token 不寫進任何檔案；主機一重開機前先問；原始資料集不進 git、不外傳；不覆蓋主機一的 `outputs/`、`knowledge/`、`features/`、`checkpoints/`；主機二別人的東西不動，也不能用 docker 群組繞過 sudo；標［學校授權］的論文不外傳、不進 git。
6. `AGENTS.md` 的規則仍有效，但「先讀這些」「現況」兩節是 10/24 的，跟這份衝突時以這份為準。

## 1. 我在做什麼（簡單版）

**一句話**：做一個聯邦學習平台，讓雲端的大模型（老師）把「偵測車內網路攻擊」的知識教給每台車上的小模型（學生）；車子的資料不用上傳，車子斷線或晚到，平台也照樣運作。

| 角色 | 比喻 | 實際上 |
|---|---|---|
| 老師 | 很厲害但體型很大的專家，住不進車裡 | 雲端的時間序列基礎模型 MOMENT（3.4 億參數、1.36 GB） |
| 學生 | 每台車上的小助理 | 車上閘道器的 LSTM（24,450 參數），每 10 ms 看一次 CAN 流量，判斷有沒有攻擊 |
| 平台 | 學校加郵局 | 發教材（知識包）、收作業（各車的模型權重）、合成新版本（FedAvg），還要處理請假（斷線）和遲交（晚到） |

主線是**平台優先**（D01）：論文要證明平台能把雲端基礎模型的知識穩定送到車端，蒸餾只是平台上的工作負載。所以偵測效果不必追求最好，找到「相對好、夠用」的方法就行；就算老師的價值最後沒被證明，RQ1 和 RQ3 仍然成立。

## 2. 背景與定位

### 2.1 為什麼要做

1. **車用網路不安全**：CAN 沒有認證、沒有加密，從 OBD-II 接上就能送任何 ID 的假訊息。2015 年 Jeep 被遠端控制，召回約 140 萬輛；UN R155 要求車廠偵測網路攻擊，2024 年 7 月起歐盟和英國所有新車都要符合。
2. **CAN 資料涉及隱私**：會透露駕駛習慣、路線和作息，所以用聯邦學習：各車本地訓練，只上傳模型參數。
3. **新攻擊一直出現**：每台車遇過的攻擊不同、標籤也少。只靠本地資料的小模型只認得看過的攻擊（POC 的學生對沒看過的 gear 攻擊只抓到 2.8%），所以想借用預訓練基礎模型的推廣能力。
4. **基礎模型放不進車上**：微控制器型 ECU 的 RAM 只有 2–7 MB；NXP S32G 這類處理器型閘道器放得下但算不動（一個窗口約 1.2 兆次浮點運算，4 顆 1 GHz A53 也要 30 秒以上）。所以老師留在雲端，用知識蒸餾教車上的小模型。
5. **真實車隊會斷線**：會晚到、新車中途加入、算力不一。多數聯邦學習入侵偵測研究沒有處理晚到和過時的更新；少數處理斷線的（RDFL-IDS、DCANFL）是去中心化做法，協作訓練在工作站上模擬。這是論文核心（RQ1）。

### 2.2 缺口與定位

| 缺口 | 現況 | 對應 |
|---|---|---|
| 動態車隊的處理還不完整 | RDFL-IDS（2026）評估了 V2V 間歇斷線，DCANFL（2026）考慮每輪部分車參與，但兩篇都是去中心化，協作訓練都在工作站上模擬（RDFL-IDS 的樹莓派 4B 只做重播推論，4.60 ms）；RDFL-IDS 明寫晚到和過時更新（staleness）沒有處理、列為未來工作。**不能寫成「前人都假設全員參與」**（2026-11-04 Codex 讀原文後指出、Claude 核對過） | RQ1 |
| 基礎模型用在車用入侵偵測還是未來方向 | CAN 的知識蒸餾研究，老師是 BERT 或圖神經網路，沒有時間序列基礎模型 | RQ2 |
| 評估多半是離線比準確率 | 上裝置的研究多半只量推論延遲；背景訓練和換模型時偵測受不受影響，在 CAN 入侵偵測上沒看到有人量 | RQ3 |

**最接近的研究**：

| 研究 | 做了什麼 | 跟我們的差別 |
|---|---|---|
| Jiao 2025（IEEE IoT-J） | 雲端 RoBERTa 打軟標籤、聯邦學習、蒸餾到無人機 IIoT | 架構最像，但不是 CAN、沒上裝置 |
| KDBC 2025（IEEE TIFS） | BERT 老師蒸餾給 CNN-BiLSTM，放到實車閘道器測 | 硬體驗證比我們強；但伺服器訓練一次就部署，沒有聯邦學習，老師是語言模型，沒報閘道器延遲 |
| FSL-IDS 2025、FL-IDS 2024、Fed-CALiBER 2025、RDFL-IDS 2026 | 聯邦學習＋公開資料集＋樹莓派 | 沒有雲端基礎模型老師；讀全文沒看到處理晚到和過時的更新。「多台樹莓派跑聯邦學習」前人做過，不能當特色 |
| MTH-IDS 2022（IEEE IoT-J） | Car-Hacking＋樹莓派 3，每筆 0.574 ms | RQ3 的對照依據 |

文獻查核的結論：「時間序列基礎模型老師＋蒸餾＋聯邦學習＋CAN＋邊緣裝置」這個完整組合沒找到，只能寫「據我們所知」。「多數只離線比準確率」有綜述原句可引（Ghadi & Mohd 2026、Lampe & Meng 2023）；「很少在裝置上評估」站不住，不要這樣寫。

## 3. 研究問題

| | 問題 | 對照組 | 判斷標準 |
|---|---|---|---|
| **RQ1**（核心） | 車輛隨機斷線、連續斷線、更新晚到、中途加入，而且算力不一時，平台能不能讓聯邦訓練持續收斂，並讓每台車盡快用上最新的模型？ | 等全部到齊（參考）、**FedAvg＋截止時間（主要對照）**、平台（截止時間＋部分聚合＋版本檢查＋弱設備能做多少做多少）；消融：不查版本 | 同樣的斷線順序下比：達到目標 F1 的時間、斷線的車回來後追上最新模型的時間、車隊每台車在用模型的平均 F1 |
| **RQ2** | 本地資料少、Non-IID、或某台車沒遇過某種攻擊時，雲端老師的知識透過平台送到車端，能不能比不蒸餾的聯邦學習更好？ | 只用本地、FedAvg、FedAvg＋蒸餾、簡單基線（只用訊息數的高斯） | 要贏過 FedAvg 和簡單基線；負面結果照實寫 |
| **RQ3** | 學生在閘道器等級的裝置上能不能每 10 ms 判斷一次？背景訓練、換模型時偵測會不會變慢或中斷？ | — | p99 ≤ 10 ms；換模型時漏掉 0 個窗口；另量攻擊開始到第一次警報的時間 |

每個設定至少 3 個種子。平台的各個機制各自有前例，貢獻在於在車隊斷線情境下把它們整合起來並評估。非同步聯邦學習列為未來工作。

## 4. 系統設計

| 位置 | 元件 | 說明 |
|---|---|---|
| 雲端（主機一） | 老師 | MOMENT 本體不動＋每個通道共用分類頭（T2，D23），對公開資料打分數 |
| | 知識包 | 軟標籤＋窗口，約 0.66 MB，帶版本號 |
| | 協調器（論文核心） | 輪次、截止時間、心跳、上下線判斷、版本檢查、部分聚合 |
| | 聚合 | FedAvg |
| | 模型倉庫 | 知識包、全域模型、各車更新，都帶版本號 |
| 車端（每台車同一份程式） | 車端代理 | 心跳、讀輪次、下載、本地訓練、上傳 |
| | 偵測與換模型 | 重播 CAN、邊收邊判斷、背景載入新模型後一次切換 |
| 連線 | 傳輸層 | 控制訊息（輪次狀態、心跳、警報）統一走這一層：**先做 HTTP 版，IoTtalk 版最後才做**；大檔案走 HTTP |

**設計原則**：指令是「狀態」不是「事件」，斷線回來的車讀最新狀態就能跟上；大檔案不走 IoTtalk；原始 CAN 資料不離開車。

**輸入與模型**（沿用 POC）：每 10 ms 一格，每個 CAN ID 一個通道記訊息數（27 個 ID＋未知 ID＋總訊息數，共 29 通道，D06、D16）。老師窗口 512 格、學生 64 格，標註只看最後 64 格（D17）。ROAD 另加訊號值輸入（要改 D06）。蒸餾：本地窗口用交叉熵，公開窗口用 λ·T²·KL。**老師固定 T2、學生固定 LSTM**，不做架構比較。

## 5. 規劃：7 大項和小項

```
1 研究設計（1.3 介面規格先定）
 ├─ 2 平台：2.1–2.6 都能同時做
 ├─ 3 偵測模型：3.1–3.4 都能同時做
 └─ 4 車隊環境：4.1、4.4 現在就能做，4.2、4.3 接在 4.1 後面
        ↓ 2、3、4 都能用之後
     5 實驗：5.1 串接 → 5.2、5.3、5.4 同時做
 6 IoTtalk：擱置，最後只換 2.6 的傳輸層
 7 論文：先不展開
```

**Markplane 怎麼記（2026-11-04 使用者要求：圖不要太複雜）**：

- **依賴只畫同一個大項裡的先後**，共 7 條：1.2←1.1、4.1←4.0、4.2←4.1、4.3←4.2、5.2／5.3／5.4←5.1。下面表格的「要先有」是實際的先後關係，但跨大項的不畫成線。
- **跨大項用批次管理**：只有現在這一批是「planned」（看板上看得到），其他是「backlog」。每個 Epic 寫了「要先完成」哪個大項。

| 批次 | 小項 | 什麼時候移到 planned |
|---|---|---|
| 第一批（現在） | 1.0、1.1、1.2、1.3、4.0、4.1 | — |
| 第二批 | 2.1–2.6、3.1–3.4、4.2–4.4 | 1.3 介面規格完成、使用者確認後 |
| 第三批 | 5.1–5.4 | 2、3、4 的小項都完成後 |
| 擱置 | 4.5、6.1 | 使用者說要做時 |

- 標籤只用三種：`user`（使用者要處理的）、`parked`（擱置）、`gpu`（會用主機一 GPU，避免兩個代理搶）。

### 1 研究設計

| 小項 | 做什麼 | 交出什麼 | 要先有 |
|---|---|---|---|
| 1.0 使用者決定（已完成） | 提交規劃：合回 main；Obsidian：移除 | 使用者的決定 | — |
| 1.1 研究問題與對照組 | 第 3 節的內容寫定 | 一頁研究設計 | — |
| 1.2 指標與實驗情境 | 指標定義；斷線率 0–50%、離線 1–5 輪、晚到、中途加入、限 CPU；3 個種子 | 一頁 | 1.1 |
| **1.3 介面規格** | 第 6 節的 7 個介面，每個附最小範例和「假的對方」 | `docs/interfaces.md` | — |

### 2 平台（RQ1 核心）

| 小項 | 做什麼 | 交出什麼 | 要先有 |
|---|---|---|---|
| 2.1 聚合函式 | FedAvg，依樣本數加權 | 用假權重驗算通過 | 1.3 |
| 2.2 模型倉庫 | 存模型、知識包、更新，帶版本號 | 能上傳、下載、查版本 | 1.3 |
| 2.3 協調器 | 輪次、截止時間、心跳、版本檢查、部分聚合；舊版本的更新丟棄 | 用假車跑完一輪 | 1.3 |
| 2.4 車端代理 | 心跳、讀輪次、下載、呼叫 `train_local`、上傳 | 用假伺服器跑完一輪 | 1.3 |
| 2.5 偵測與換模型 | 重播 CAN、邊收邊判斷、背景載入後一次切換 | 換模型時不漏窗口 | 1.3 |
| 2.6 傳輸層（HTTP 版） | 控制訊息的統一介面＋HTTP 實作＋記憶體版假傳輸 | 協調器和代理都透過它溝通 | 1.3 |

### 3 偵測模型（RQ2）

| 小項 | 做什麼 | 交出什麼 | 要先有 |
|---|---|---|---|
| 3.1 Car-Hacking 資料 | 沿用 `canfl.data`；切 5 台和 10 台車（IID、Non-IID、本地 100%、10%、1%）；3 個種子 | 介面格式的窗口檔、切分檔 | 1.3 |
| 3.2 ROAD 資料 | 下載到主機一 `~/data/can-fl/raw/road/`（約 557 MB）；訊息數、訊號值兩種輸入；切分同 3.1 | 同上 | 1.3 |
| 3.3 老師知識包 | T2 老師；**先拿出驗證組再做交叉擬合**（避開 POC 的洩漏，見第 9 節）；Car-Hacking 版先做，ROAD 版等 3.2 | 帶版本和來源的知識包 | 1.3 |
| 3.4 學生 | LSTM 的 `train_local`、`detect` 照介面包好，含軟標籤蒸餾 | 兩個函式，Car-Hacking 100% 資料重現 F1 約 0.998 | 1.3 |

### 4 車隊與故障環境（RQ1、RQ3）

| 小項 | 做什麼 | 交出什麼 | 要先有 |
|---|---|---|---|
| 4.0 使用者提供主機二 sudo 密碼 | 上次給的驗證失敗 | — | — |
| 4.1 主機二 K8s | 備份、移除 K3s、`kubeadm reset`（退出同學叢集）、`kubeadm init`、CNI、測試 Pod、能拉 `localhost:5000` 映像、寫手冊 | 節點 Ready | 4.0 |
| 4.2 車隊部署 | 依部署設定開 N 台車，每台資料和設定分開 | 用空容器開 10 台 | 1.3、4.1 |
| 4.3 故障注入 | 斷線、晚到、中途加入、限 CPU、限速（tc），用設定檔描述 | 同一種子可重現 | 4.2 |
| 4.4 量測與結果表 | 讀紀錄檔、算 1.2 的指標、產生結果表 | 用假紀錄就能產生表 | 1.3 |
| 4.5 樹莓派（擱置） | 硬體到了再加入；鎖 1.0 GHz、單核、512 MB | — | — |

### 5 實驗

| 小項 | 做什麼 | 交出什麼 | 要先有 |
|---|---|---|---|
| 5.1 串接 | 2.1–2.6、3.1、3.4、4.2、4.4 接起來，10 台模擬車跑完多輪；聯邦和集中式 F1 差 ≤ 2 個百分點 | 能跑的整套系統 | 2.3、2.4、3.4、4.2 |
| 5.2 RQ1 平台 | 四種斷線＋算力不一；三種對照＋消融；3 個種子 | RQ1 結果表 | 5.1、4.3 |
| 5.3 RQ2 老師的知識 | Car-Hacking、ROAD；資料少、Non-IID、沒看過的攻擊；四種對照；篩選只看驗證集，測試集最後才用 | RQ2 結果表 | 5.1、3.2、3.3 |
| 5.4 RQ3 車端 | p50／p99、記憶體、背景訓練的影響、換模型漏掉的窗口、攻擊到警報的時間；有樹莓派就用，沒有就限制 CPU 模擬 | RQ3 結果表 | 5.1 |

### 6 IoTtalk（擱置，最後接）

| 小項 | 做什麼 | 要先有 |
|---|---|---|
| 6.1 IoTtalk（一張卡，原本的 6.1–6.3 合併） | 向管理者要權限、註冊 device model（實驗室共用 IoTtalk，140.114.77.93:9999）；10 台假車同時送心跳，看會不會互相蓋掉（IoTtalk 每個功能只留最新一筆）；照 2.6 的介面多做一個 IoTtalk 版傳輸層，其他模組不用改 | 2.6 |

### 7 論文

先不展開。

## 6. 模組和介面

使用者的原則：**每一步拆開做，之後用最小幅度修改串起來**。模組之間只靠介面溝通；介面定好，每個模組都能用「假的對方」各自開發。

| 模組 | 在哪個小項 | 輸入 → 輸出 | 開發時用什麼代替別人 | 現有程式 |
|---|---|---|---|---|
| 資料 | 3.1、3.2 | 原始資料 → 窗口檔、切分檔 | 不需要 | `canfl.data` |
| 老師 | 3.3 | 窗口檔 → 知識包 | 現有 Car-Hacking 窗口檔 | `canfl.teacher`、`canfl.distill.pack` |
| 學生 | 3.4 | 模型＋本地資料＋知識包 → 新權重＋指標；窗口 → 攻擊分數 | 現有資料，可以不用知識包 | `canfl.student`、`canfl.distill.train` |
| 聚合 | 2.1 | 多份權重＋樣本數 → 全域模型 | 隨機權重 | 新做 |
| 協調器＋模型倉庫 | 2.2、2.3 | 各車更新 → 新版本 | 假車程式 | 新做 |
| 車端代理＋偵測 | 2.4、2.5 | 伺服器狀態和模型 → 上傳的權重、警報 | 假伺服器 | 新做 |
| 傳輸層 | 2.6、6.3 | 統一收發介面 → HTTP 版、IoTtalk 版 | 記憶體版假傳輸 | 新做 |
| 車隊環境 | 4.1、4.2 | 部署設定 → N 台車 | 空容器 | 主機二待清理 |
| 實驗工具 | 4.3、4.4 | 情境設定＋紀錄 → 結果表 | 假紀錄 | 部分（`canfl.results`） |

**1.3 要定的 7 個介面**：

| 介面 | 誰給誰 | 內容 |
|---|---|---|
| 1 資料檔格式 | 資料 → 老師、學生、車端 | 窗口、標籤、每台車分到哪些資料 |
| 2 知識包格式 | 老師 → 學生、協調器 | 軟標籤＋窗口＋版本、資料集、老師、種子、檢查碼 |
| 3 訓練和偵測函式 | 學生 → 車端代理 | `train_local(...)`、`detect(...)` 的參數和回傳值 |
| 4 聚合函式 | 聚合 → 協調器 | `aggregate(...)` 的參數和回傳值 |
| 5 平台 API | 協調器 ↔ 車端代理 | 讀輪次狀態、心跳、下載模型和知識包、上傳更新 |
| 6 部署設定 | 車隊環境 → 車端代理 | 車輛編號、資料位置、伺服器位址、CPU 限制 |
| 7 紀錄格式 | 協調器、車端代理 → 實驗工具 | 每筆事件：時間、車、輪次、版本、指標 |

## 7. 資料與驗證方式

### 7.1 資料集

| 資料集 | 用途 | 特點 |
|---|---|---|
| **Car-Hacking**（HCRL，Hyundai 實車） | 基準 | 四種攻擊（DoS、Fuzzy、gear、RPM）都是注入；簡單高斯就抓到 94–99%，太容易 |
| **ROAD**（ORNL，PLOS ONE 2024） | 主力 | 有偽裝攻擊（訊息數不變、只改內容），只看頻率的方法會失敗；有解碼好的訊號 CSV；CC BY 4.0、557 MB；不等教授決定，直接做 |

切分（D18）：每個片段切成 60 秒一塊，按塊分成公開 20%、本地 60%、測試 20%，不隨機抽窗口。本地資料分給車：IID、Non-IID（每台車看到的攻擊不同），再分 100%、10%、1%。假設本地資料有標籤，列為限制。原始資料集只限學術使用。

### 7.2 驗證階梯

| 層級 | 做法 | 我們 |
|---|---|---|
| L0 | 公開資料集離線評估 | 做 |
| L1 | 軟體重播（虛擬 CAN） | 做（2.5） |
| L2 | 樹莓派上跑學生 | 做，硬體擱置期間先限制 CPU 模擬 |
| L2＋ | 多台樹莓派跑聯邦學習 | 做（前人做過，不當特色） |
| L3 | 車用微控制器或 ECU 台架 | 不做，未來工作 |
| L4 | 實車 | 不做，列為限制 |

研究的是訊息流量，不是電氣特性，所以公開的實車紀錄就夠。樹莓派 3B+ 和 NXP S32G 閘道器都是 Cortex-A53（時脈 1.4 對 1 GHz，樹莓派量到的延遲偏樂觀）；論文寫「邊緣裝置驗證」，不寫「車載驗證」。

### 7.3 回應教授的兩個顧慮

| 顧慮 | 回應 |
|---|---|
| 入侵偵測要裝在車上 | 車上 IDS 是車廠放進閘道器的元件；我們的車端程式就是那個元件，只聽不送，原始資料不出車 |
| 拿不到實車資料 | 公開資料集就是實車錄的，同類 IEEE 期刊研究多半只用公開資料集；真正的問題是 Car-Hacking 太容易，所以加 ROAD |

## 8. 不做的事

| 項目 | 理由 |
|---|---|
| CARLA 自建資料 | 三個研究問題都用不到，列為未來工作 |
| 學生架構比較、特徵蒸餾、窗口長度比較、多個老師比較 | 平台型論文效果不必最好；老師固定 T2、學生固定 LSTM |
| can-train-and-test、Jetson | 同上 |
| Flower | 直接用自己的平台跑聯邦學習 |
| 監控儀表板 | 用紀錄檔和結果表代替 |
| LoRA、全參數微調老師 | POC 顯示誤報率較高（10.7%、3.8%） |

## 9. POC 留下什麼

使用者說：目前的進度只是 POC，規劃時不用管。但下面這些可以沿用或要記得：

| 項目 | 內容 |
|---|---|
| 程式 | 前處理（`canfl.data`）、老師（`canfl.teacher`）、學生（`canfl.student`）、蒸餾（`canfl.distill`）、結果檔（`canfl.results`）、展示（`canfl.show`、`canfl.demo`） |
| 資料 | 主機一 `~/data/can-fl/`：Car-Hacking 前處理、切分、MOMENT 特徵、知識包、結果；筆電有副本 |
| 結果（Car-Hacking、種子 0、單次） | 老師 T2 二分類 F1 0.993，沒看過的 gear 99.0%、RPM 96.7%；學生 100% 資料 F1 0.998、1% 時 0.84–0.90；簡單高斯也抓到 94–99%；蒸餾的進步來自公開資料，軟標籤跟真實標籤效果一樣；零日攻擊傳不到學生 |
| 教訓 | Car-Hacking 太容易，要加 ROAD；老師抓沒看過的攻擊主要靠匯流排整體被擠亂，偽裝攻擊沒有這種副作用 |
| **已知錯誤** | S12 的驗證集（`teacher/adapt.py` 的 `val_split`）就是 S11 交叉擬合（`distill/pack.py` 的 `oof_logits`）的第 1 組，替其他窗口打分的老師看過驗證標籤。POC 數字不另外修，新程式（3.3、3.4）要避開 |

各步紀錄在 `docs/steps/`，決策 D00–D24 在 `docs/decisions.md`。

## 10. 環境、工具和規則

### 主機

| 主機 | 用途 | 注意 |
|---|---|---|
| 筆電（Windows） | 寫程式、Markplane、提交推送 | 不能 `uv sync`；lint 用 `uvx ruff@0.14 check .`、`uvx ruff@0.14 format --check .`；測試到主機一跑 |
| 主機一 `fl-cloud`（WSL Ubuntu 24.04，RTX 5060 Ti 16 GB） | 實驗、雲端服務 | 使用者的日常桌機，重開機前先問；顯存峰值 ≤ 約 10 GB（D19）；長工作用 `scripts/host1_job.sh start <名稱> '<指令>'`（WSL 在 SSH 登出後會關）；連線方式見 `docs/hosts.md` |
| 主機二 `fl-fleet`（Ubuntu 22.04） | 模擬車隊（K8s，Pod 只用 CPU） | **共用機器**：wmnet、leeho 都有程序；`opsim` 容器、`/home/wmnet`、`/home/leeho`、joy211／joychang 的映像不能動；`registry` 容器（port 5000）保留；`kubelet` 是 140.114.77.72 叢集的工作節點，使用者已同意退出；sudo 密碼向使用者索取 |
| 主機三 `fl-carla` | 目前不用 | — |

### 工具

- **Markplane**：筆電 `%LOCALAPPDATA%\markplane\markplane.exe`（v0.1.8）。`ls`、`show <ID>`、`start <ID>`、`done <ID>`、`check`、`serve --open`。大量改檔前先停掉 `serve`，否則 Windows 會偶發 `os error 5`。舊規劃的卡都在 Archive（`markplane ls --archived`）。
- **規劃儀表板**：`python scripts/plan_dashboard.py --open`。
- **讀 PDF**：筆電有 PyMuPDF（`python -c "import fitz; print(''.join(p.get_text() for p in fitz.open(r'<路徑>')))"`）和 pdftotext（Git Bash 的 `/mingw64/bin/pdftotext`）。
- **論文文件**：`C:\Users\asd45\thesis\論文文件\`，`bash 更新.sh` 會把 repo 文件複製進去。

### 使用者的偏好和決定

- 不等教授：能做的先做完，再整理選項給教授選。
- 硬體（樹莓派、Jetson）和 IoTtalk 先擱置。
- 規劃要簡單：新增小項前先想能不能併進現有的；不要拆太細。
- 模組化、盡量同時進行；先定介面。
- 一步一步做，先列步驟、做完回報、確認後才做下一步。

## 11. 待決事項

| 事項 | 誰 |
|---|---|
| ~~提交 `plan-tools` 並合回 main；Obsidian 去留（Markplane 1.0）~~：11/04 決定合回 main、移除 Obsidian | 已完成 |
| 主機二 sudo 密碼（4.0）；4.1 做完後請同學刪除節點 `wmnet-rtx-4060ti` | 使用者 |
| IoTtalk 最後才接，接不完要寫成限制或未來工作，使用者要能接受 | 使用者 |
| 買不買樹莓派、接不接受不接實車、要不要加 ROAD、論文主張怎麼寫 | 教授（之後一併讓他選） |

ROAD 是「先做」的執行決定，不代表教授已同意；整份提案都還沒經教授確認。

### 1.1–1.3 要釐清的問題（2026-11-04 Codex 讀完提案和論文後指出）

| 問題 | 在哪個小項處理 |
|---|---|
| RQ1 的目標 F1 數值、沒達標怎麼算、「追上最新模型」的定義、車隊平均 F1 按時間還是按車加權 | 1.2 |
| 協調器的邊界情況：截止時一筆更新都沒有、重複上傳、截止瞬間才到、訓練中途斷線或換輪、怎麼判定「舊版本」 | 1.3（平台 API） |
| 弱設備只做部分工作時，聚合用的樣本數怎麼算（持有量或實際看過的樣本），以及如何避免快的設備長期主導 | 1.1、1.3 |
| RQ2 要分開「公開資料的幫助」和「老師的幫助」：POC 已發現軟標籤和真實標籤效果差不多，建議加「同一批公開資料＋真實標籤」的對照組 | 1.1 |
| ROAD 的切分：訊號版只涵蓋部分攻擊；注入版和偽裝版共用同一段底層紀錄，要成組切分；訊號缺值、通道、正規化怎麼處理 | 3.2 |
| RQ3 的 p99 包不包含前處理、排隊和換模型；在 x86 上限制 CPU 不等於 Cortex-A53 實測，沒有樹莓派時要標明是模擬 | 1.2、5.4 |
| 隱私主張要收斂：原始資料不出車能減少直接暴露，但權重仍可能洩漏資訊，目前沒有差分隱私或安全聚合 | 1.1、論文 |

## 12. 要讀的論文

論文都在 `C:\Users\asd45\thesis\論文文件\08-參考文獻\`（以下簡稱「參考文獻」）。總目錄：`論文庫\論文總目錄.md`；相關性排序（A–E 級）：`論文相關性排序（2026-10-28）.md`；proposal 的文獻查核：`2026-10-25 proposal 文獻查核\`。標［學校授權］的只能自己讀，不外傳、不進 git。

### 必讀（15 篇）

| # | 論文 | 為什麼要讀 | 檔案（參考文獻\論文庫\ 底下，實驗室的除外） |
|---|---|---|---|
| 1 | Jiao 等，IEEE IoT-J 2025，Foundation-Model-Based FL for IDS in Drone-Aided IIoT | 架構最像：雲端基礎模型老師＋聯邦學習＋蒸餾 | `07 知識蒸餾與大模型\2025 IEEE IoT-J - Foundation-Model-Based Federated Learning for Intrusion Detection in［學校授權］.pdf` |
| 2 | Li、Cao 等，IEEE TIFS 2025，KDBC | 最接近的 CAN 研究，要正面比較 | `07 知識蒸餾與大模型\2025 IEEE TIFS Li - Efficient Intrusion Detection for In-Vehicle Networks Using Knowledge［學校授權］.pdf` |
| 3 | FSL-IDS，IEEE IoT-J 2025 | 聯邦學習＋CAN＋樹莓派 | `06 聯邦學習 IDS\2025 IEEE IoT-J - FSL-IDS： Federated Semi-Supervised Learning IDS for In-Vehicle［學校授權］.pdf` |
| 4 | Yang 等，IEEE IoT-J 2022，MTH-IDS | RQ3 對照：Car-Hacking＋樹莓派 3 | `03 機器學習型 CAN IDS\2022 IEEE IoT-J Yang - MTH-IDS： A Multitiered Hybrid Intrusion Detection System for Internet.pdf` |
| 5 | Huang 等，IEEE IoT-J 2026，RDFL-IDS | RQ1 缺口：動態車隊的聯邦學習 | `06 聯邦學習 IDS\2026 IEEE IoT-J Huang - RDFL-IDS［學校授權］.pdf` |
| 6 | Jia 等，IEEE TVT 2026，DCANFL | RQ1 缺口：去中心化聯邦學習 | `06 聯邦學習 IDS\2026 IEEE TVT Jia - DCANFL： Decentralized Federated Learning for In-Vehicle CAN Intrusion［學校授權］.pdf` |
| 7 | McMahan 等，AISTATS 2017，FedAvg | 聚合演算法的原始論文 | `09 驗證方法與測試平台\2017 AISTATS McMahan - Communication-Efficient Learning of Deep Networks from Decentralized Data（FedAvg）.pdf` |
| 8 | Bonawitz 等，MLSys 2019，Towards FL at Scale: System Design | 平台設計：輪次、截止時間、掉線處理 | `09 驗證方法與測試平台\2019 MLSys Bonawitz - Towards Federated Learning at Scale： System Design.pdf` |
| 9 | Li 等，MLSys 2020，FedProx | 異質設備、部分工作量 | `09 驗證方法與測試平台\2020 MLSys Li - Federated Optimization in Heterogeneous Networks（FedProx）.pdf` |
| 10 | Hinton 等，2015，Distilling the Knowledge in a Neural Network | 軟標籤蒸餾的原始論文 | `07 知識蒸餾與大模型\2015 arXiv Hinton - Distilling the Knowledge in a Neural Network.pdf` |
| 11 | Goswami 等，ICML 2024，MOMENT | 老師模型的原始論文 | `08 時間序列基礎模型\2024 ICML Goswami - MOMENT： A Family of Open Time-series Foundation Models.pdf` |
| 12 | Verma 等，PLOS ONE 2024，ROAD | 主力資料集 | `02 CAN 資料集\2024 PLOS ONE Verma - A Comprehensive Guide to CAN IDS Data and Introduction of the ROAD.pdf` |
| 13 | Shahsavari 等，2026 預印本，SoK: FL for IDS in Vehicular Networks | 車用聯邦學習入侵偵測的全貌 | `01 綜述與評估方法\2026 預印本 Shahsavari - SoK： Federated Learning for Intrusion Detection in Vehicular Networks.pdf` |
| 14 | 實驗室 2026 碩論，K8s-Powered Personalized Online FL Platform for AIoTtalk | 實驗室的聯邦學習平台，同樣用 K8s | `參考文獻\實驗室論文與交接\2026MS_A_Kubernetes_Powered_Personalized_Online_Federated_Learning_Platform_for_AIoTtalk.pdf` |
| 15 | 實驗室 2024 碩論，FMLtalk | 實驗室的車聯網平台，把自駕車當客戶端 | `參考文獻\實驗室論文與交接\2024MS_FMLtalk__An_Internet_of_Vehicles_Platform_Accelerating_Anomaly_Detection_Modeling_and_Deployment_for_Autonomous_Vehicles_Complete.pdf` |

### 選讀

| 論文 | 為什麼 | 檔案（參考文獻\論文庫\ 底下） |
|---|---|---|
| Lampe & Meng，IEEE COMST 2023 | 車用入侵偵測綜述 | `01 綜述與評估方法\2023 IEEE COMST Lampe - Intrusion Detection in the Automotive Domain.pdf` |
| Ghadi & Mohd，JBCS 2026 | 部署與即時性的綜述，有「多數只離線評估」的原句 | `01 綜述與評估方法\2026 JBCS Ghadi - Learning-Based IDS for In-Vehicle CAN Networks.pdf` |
| Lazeski 等，USENIX VehicleSec 2026（WIP） | 批評常用資料集太簡單 | `01 綜述與評估方法\2026 USENIX VehicleSec（WIP） Lazeski - On the Real-World Applicability of Automotive CAN Intrusion Detection.pdf` |
| Moriano 等，JISA 2026 | 偽裝攻擊的輕量線上偵測 | `01 綜述與評估方法\2026 JISA Moriano - Evaluating Lightweight Unsupervised Online IDS for Masquerade Attacks.pdf` |
| FL-IDS，IEEE Access 2024 | 聯邦學習＋邊緣裝置 | `06 聯邦學習 IDS\2024 IEEE Access Bhavsar - FL-IDS： Federated Learning-Based IDS Using Edge Devices for.pdf` |
| Fed-CALiBER，IEEE Access 2025 | 聯邦學習＋輕量 BERT | `06 聯邦學習 IDS\2025 IEEE Access Bimmo - Fed-CALiBER.pdf` |
| Jiang 等，IEEE T-ITS 2026 | Non-IID 聯邦蒸餾 | `06 聯邦學習 IDS\2026 IEEE T-ITS Jiang - An IDS for IoV Based on Non-IID Federated Distillation and DQN-PBFT［學校授權］.pdf` |
| LSF-IDM，2023 預印本 | BERT → BiLSTM、Car-Hacking | `07 知識蒸餾與大模型\2023 預印本 Cheng - LSF-IDM： Automotive Intrusion Detection Model with Lightweight.pdf` |
| MKF-ADS，IEEE TVT 2025 | 時間序列 Transformer 老師蒸餾 | `07 知識蒸餾與大模型\2025 IEEE TVT Cheng - MKF-ADS： Multi-Knowledge Fusion Based Anomaly Detection System in［學校授權］.pdf` |
| GIDS，PST 2018 | Car-Hacking 資料集的出處 | `02 CAN 資料集\2018 PST Seo - GIDS： GAN Based Intrusion Detection System for In-Vehicle Network.pdf` |
| Ren 等，IEEE COMST 2025 | 聯邦基礎模型綜述 | `07 知識蒸餾與大模型\2025 IEEE COMST Ren - Advances and Open Challenges in Federated Foundation Models（arXiv v4）.pdf` |
| 實驗室交接文件 | AIoTtalk+ 和 K8s 的交接 | `參考文獻\實驗室論文與交接\260408交接_AIoTtalkplus_K8s.pdf` |

## 13. 文件位置

| 內容 | 位置 |
|---|---|
| 這份提案 | repo `docs/proposal.md` |
| 交接摘要和 Codex 工作階段 | `docs/handover.md` |
| 任務 | Markplane（`.markplane/`） |
| 規劃儀表板 | `python scripts/plan_dashboard.py --open` |
| 決策 D00–D24 | `docs/decisions.md`（11/02–04 的新決定還沒寫進去） |
| POC 每一步的紀錄 | `docs/steps/` |
| 主機 | `docs/hosts.md` |
| 資料集 | `docs/data.md`、`docs/dataset-survey.md` |
| 舊規劃（歷史） | `docs/poc-plan.md`、`docs/blocks.md`、`docs/milestones.md`、`docs/experiments.md` |
| 論文和報告 | `C:\Users\asd45\thesis\論文文件\`（目錄在 `README.md`） |
| 使用者的整理資料夾 | `C:\Users\asd45\Desktop\CAN-FL 碩論\`：規劃的捷徑、要讀的論文、工具（打開 Codex、Markplane、儀表板）、POC 封存 |
