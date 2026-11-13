# 給 AI 代理的交接說明

這份給接手這個 repo 的代理（Codex、Claude 等）看。詳細內容都在 `docs/`，這裡只放規則、現況和該去哪裡找。2026-10-24 由 Claude 寫，2026-11-04 更新成 6 個 Part 的新規劃，2026-11-06 更新到 D32（老師改 BERT 系列、輸入改報文序列、學生改小 Transformer），**2026-11-07 更新到 D33**（模組化：各模組用假的對方各自開發，最後組合）。哪些模組可以開工、每個模組的狀態和步驟、待討論，都看 `docs/implementation-plan.md`（使用者看板的文字版）；Markplane 11/07 起停用。

## 專案一句話

碩士論文：車用 CAN 入侵偵測的聯邦學習平台。雲端預訓練的語言模型 ModernBERT 當老師（在正常的 CAN 報文上做遮蓋填空，填不回去的程度＝異常分數），透過知識包把分數送到車上，教車端的小 Transformer 學生；車上只有正常流量、沒有攻擊標籤，各車本地訓練、FedAvg 聚合，原始 CAN 資料不出車。輸入是每條報文的 ID＋位元組＋時間間隔，不解碼訊號。主線是平台優先（D01）：論文要證明平台能把雲端基礎模型的知識穩定送到車端，蒸餾只是平台上的工作負載。資料集照 D30、D31（Car-Hacking 考平台、ROAD 考模型），老師、學生、輸入照 D32。IoTtalk 擱置，最後才接（4.6）。

## 先讀這些

| # | 檔案 | 內容 |
|---|---|---|
| 1 | `docs/handover.md` | 摘要、閱讀順序、**給 Codex 的規則** |
| 2 | `docs/implementation-plan.md` | 四個問題（討論到哪、哪些模組可以開工、實作進度、能不能跟教授報告）、每個模組的狀態、介面、假的對方、驗收、步驟、拓樸、組合、待討論；是使用者「CAN-FL 規劃與進度」看板的文字版。**代理不要改它，也不要改 `docs/plan.html`**：使用者在線上看板改，Claude 同步回 repo 後用 `python scripts/export_plan.py` 重新產生 |
| 3 | `docs/decisions.md` | 決策 D00–D41（D41：11/13 報告的準備和待確認事項）；新規劃是 D25–D37，老師、學生、輸入看 D32，模組化看 D33，老師的細節看 D34、D36、D37（ROAD），環境看 D35。改方向前先看有沒有相關決策 |
| 4 | `docs/lit-survey-20261104.md` | 資料集角色（D30）的根據、反證；老師和學生的部分已被 D32 取代 |
| 5 | `docs/proposal.md` | 完整規劃：研究問題、6 個 Part、資料、不做的事、要讀的論文 |
| 6 | `docs/interfaces.md` | 7 個介面和開發用的假對方；模組之間只靠這些溝通（D33） |

參考：`docs/hosts.md`（三台主機）、`docs/data.md`（Car-Hacking 的格式和坑）、`docs/steps/`（POC 各步的紀錄）、`README.md`（環境和 POC 的指令）。Markplane（`.markplane/`）11/07 起停用，停在 11/06 的狀態，不要再更新。

**已被取代、只留作歷史**：`docs/poc-plan.md`（POC 的步驟表）、`docs/blocks.md`、`docs/milestones.md`、`docs/experiments.md`。`C:\Users\asd45\reports\` 裡 10/12–13 的舊選題報告（AIoTtalk、ZTFM）也不用，不要拿來質疑現在的規劃。

## 跟使用者合作的方式

- **用繁體中文回覆**。使用者常用語音輸入，常見誤聽：Kala＝CARLA、Jason＝Jetson、數媒派＝樹莓派。
- **先確認需求再動手**：「我想 demo／show／看一下 X」這類需求，先問清楚給誰看、在哪台機器、要看哪幾項、要多簡單，再提最小的做法。
- **等使用者交代要做哪個模組**，不要自己開工。看板上「可以開工」只表示技術上能做，不表示現在要做。
- **一步一步做**：開工前照 `docs/implementation-plan.md` 那個模組的步驟列成表給使用者確認；每做完一步就在 `docs/steps/` 寫紀錄、向使用者回報（使用者在看板上打勾），**確認後才做下一步**，不要一次做好幾步。
- **只靠介面、用假的對方**（D33）：模組之間只透過 `docs/interfaces.md` 的介面溝通。對方還沒做好，就用模組卡片上寫的「假的對方」開發和驗收；不要等，也不要順手改別的模組。組合（A 單機、B 平台、C 車隊）要使用者說了才做。
- **不要改規劃**：研究設計、模組和組合的劃分、資料集角色、老師和學生的做法（D25–D37）都是使用者定的。標「建議」或「待討論」的還沒定，等使用者決定。有意見寫給使用者，不要直接改文件、`docs/plan.html` 或 `docs/implementation-plan.md`。
- 使用者要求每個方法都要有依據（論文做過，或是該模型的標準用法）；寫建議時講清楚哪些查證過、哪些是憑記憶。討論時直接講主題，不要只講編號。
- 使用者喜歡表格、具體數字和真實資料的例子；解釋概念時用簡單的話，必要時用比喻。
- 工作區要乾淨：論文相關的程式、圖、文件都放進 repo 或 `論文文件`，不要散在暫存資料夾或桌面。

## 開工前先檢查（可能有其他代理同時在做）

使用者可能同時開著 Claude 的工作階段，也在動這個 repo 和主機一。開工前：

1. 筆電 repo：`git status`、`git branch -a`、`git log origin/main -5`。有別人沒提交的改動，先問使用者。
2. 主機一有沒有工作在跑：`scripts/host1_job.sh status <名稱>`，或看 `~/logs/*.pid` 指的行程還在不在、`nvidia-smi` 的顯存。
3. 自己的工作用新分支，必要時用 `git worktree` 開另一個資料夾，不要切換別人正在用的分支。

## 怎麼開發、怎麼跑

- **筆電**（Windows 11，Git Bash／PowerShell）：repo 在 `C:\Users\asd45\Desktop\can-fl`（2026-11-04 從 `C:\Users\asd45\thesis\can-fl` 搬來，舊紀錄裡的舊路徑一律換成新的）。寫程式、提交、推上 GitHub（私人 repo `ting0525/can-fl`，`gh` 已登入）。
  - uv 環境只支援 Linux x86_64（D14），**筆電不能 `uv sync`**。lint 用 `uvx ruff@0.14 check .` 和 `uvx ruff@0.14 format --check .`；測試到主機一跑。只用 numpy 的模組可以在筆電用 `uvx --python 3.11 --with numpy pytest` 測。
- **主機一 `fl-cloud`**（Windows＋WSL2 Ubuntu-24.04，RTX 5060 Ti 16 GB）：所有實驗都在這台的 WSL 裡跑。
  - 程式在 `~/can-fl`，用唯讀 deploy key 從 GitHub 拉，**只在筆電推**。
  - 從筆電執行：`ssh fl-cloud "wsl -d Ubuntu-24.04 -- bash -lc '<指令>'"`；指令複雜時先 base64（`scripts/host1_job.sh` 裡有現成的寫法）。
  - **WSL 在 SSH 登出後會關**：超過幾分鐘的工作一律用 `scripts/host1_job.sh start <名稱> '<指令>'`，輸出在 `~/logs/<名稱>.log`（D15）。
  - GPU：顯存不夠時 WSL 不會報錯，而是借系統記憶體拖慢整台桌機，峰值控制在約 10 GB 以內（D19）。
- **主機二 `fl-fleet`**（Ubuntu 22.04，3 × RTX 4060 Ti 16 GB）：模擬車隊，共用機器，規則見 `docs/hosts.md`。sudo 密碼還沒拿到（5.0）。GPU 閒置時可以跑平行的訓練實驗（D39）：`scripts/host2_sync.sh` 複製程式、`scripts/host2_job.sh start` 開工作（只挑沒人用的卡）。論文要報的時間只在主機一量。
- **分支**：每個模組一個分支（例如 `1.1-car-hacking-data`），做完寫紀錄、告訴使用者；**提交、推送、合回 `main` 都要使用者明確說**。`main` 隨時要能跑。提交訊息用英文。
- **CI**（GitHub Actions）：`ruff check`、`ruff format --check`、`pytest`，用 CPU 版 torch。
- **每一步收尾**：在筆電跑 `scripts/sync_laptop.sh`，把主機一的 `~/data/can-fl` 同步到筆電的 `C:\Users\asd45\data\can-fl`，結果 JSON 複製到 `results/`，跟紀錄一起提交（D21）。

## 資料在哪

| 位置 | 內容 |
|---|---|
| 主機一 `~/data/can-fl/raw/car-hacking/` | 原始資料集（5 個檔）；ROAD 會下載到 `raw/road/`（1.2） |
| `~/data/can-fl/processed/car-hacking-10ms/` | POC 的前處理結果（10 ms × 29 通道）和切分 `split-seed0.json`；D32 起新規劃不用這種輸入 |
| `~/data/can-fl/fl/` | 新規劃的匯出檔（1.1、1.2 產生，格式見 `docs/interfaces.md` 第 1 節） |
| `~/data/can-fl/features/` | POC 的 MOMENT 特徵快取（D32 起不用 MOMENT） |
| `~/data/can-fl/knowledge/` | 知識包（POC 的 S11；新的寫到新路徑，不覆蓋舊檔） |
| `~/data/can-fl/outputs/` | 各步驟的結果 JSON（`results/` 有副本） |
| `~/data/can-fl/checkpoints/` | 老師的分類頭、微調後的權重 |
| `~/data/can-fl/demo-runs/` | `canfl.demo` 的輸出，只有這裡可以隨便寫 |
| 筆電 `C:\Users\asd45\data\can-fl\` | 上面整份的副本，`logs-host1/` 是主機一的 `~/logs` |

## 不能做的事

- **密碼、token 不寫進任何檔案**，文件裡寫「（向管理員索取）」。sudo 密碼需要時向使用者要。
- **主機一是使用者的日常桌機，重開機前一定要先問**；主機二重開機的時間也由使用者決定。
- 主機二是共用機器：別人的程序、目錄、容器和映像不動（清單在 `docs/hosts.md`），不能用 docker 群組繞過 sudo。
- 原始資料集只限學術使用，**不進 git、不轉給別人**。標［學校授權］的論文也一樣。
- 不要在步驟之外覆蓋 `outputs/`、`checkpoints/`、`knowledge/`、`features/`；試東西請寫到別的地方（例如 `demo-runs/`）。
- 主機一有其他工作在跑、或顯存不夠時，不要開新的 GPU 工作。

## 現況（2026-11-07）

- **POC**（S0–S12b，10/20–10/23）完成，已合回 `main`；只是 POC，新規劃不用管它的進度，但程式和結論可以沿用。
- **新規劃**：模組化（D33）。23 個模組各自用假的對方開發，最後組合成 A 單機（1.1、1.2、2.1、2.2、2.3、2.4）→ B 平台（4.1、4.2、4.3a、4.3b、4.5）→ C 車隊（5.0–5.3）；RQ2（3.1、3.2）在 A 之後，4.4 是 B 的驗收，RQ1、RQ3（6.1–6.3）在 C 之後。程式還沒開始寫，0／101 步。
- **2.2 老師進行中**（分支 `2.2-teacher`，還沒合回 main）：11/07 夜間在主機一訓練完 Car-Hacking 的老師（ModernBERT-base、遮 15%，測試 AUC 0.9996）和所有對照、檢查、知識包；紀錄在 `docs/steps/2.2-teacher-training.md`、結果在 `results/teacher/`、報告在 `docs/reports/2.2-teacher-2026-11-07.html`。模型權重在主機一 `~/data/can-fl/teacher/runs/`，知識包在 `~/data/can-fl/knowledge/teacher-mb15/`。ROAD 的老師（2.2-9）11/07 白天也訓練完（D37，`docs/steps/2.2-9-road-teacher.md`、`results/teacher-road/`，主機一 `~/data/can-fl/teacher-road/`、知識包 `knowledge/teacher-road-*`）：預訓練 ModernBERT 一次讀 128 條在 ROAD 偽裝攻擊上只有 0.68，每 32 條一段讀 0.86，**老師讀法要不要改由使用者決定**（看板「討論」）。ROAD 用 `--dataset road`。程式：`uv run python -m canfl.teacher.run <階段>`，整夜流程 `scripts/teacher_overnight.sh`。
- **2.1 進行中**：老師要用的指標和三個簡單基準先做了（`canfl.metrics`、`canfl.baselines`，在 `2.2-teacher` 分支）。
- **可以開工**（用假的對方）：1.1、1.2、2.4、4.1、4.2、4.3a、4.5、5.3。要做哪個等使用者交代。1.1-3 定稿時要讓每個片段至少有一塊驗證組（D36）。
- **先放著**：2.3 學生、4.3b 偵測要先跟使用者討論（4.3b 等「判斷頻率和延遲」），見 `docs/implementation-plan.md` 的「待討論」；5.0 等使用者給 sudo 密碼，5.1、5.2 跟著等。
- **11/06 實測**（Car-Hacking 正常資料）：一條報文 BERT／ModernBERT 斷詞約 11–14 個詞元；相鄰報文間隔 79% 四捨五入成 0 ms，同一個 ID 的間隔中位數 10 ms。細節在 D32。
- **卡住**：5.0 主機二 sudo 密碼。
- **11/13 指導教授報告**：簡報原始檔在 `論文文件\04-簡報\2026-11-13 碩論進度報告-原始檔\`；當天的討論、待確認（RQ3 改用實體樹莓派）和建議（RQ2 加 ②′ 對照、RQ3 量測項目）記在 D41，RQ3 的文獻依據在 `docs/lit-survey-20261113-edge.md`。
- **要跟指導教授確認**：ROAD 當主力、車端沒有攻擊標籤、拿掉時間序列模型、標題放 foundation model 但結果可能是「預訓練幫助有限」；網路找到的論文正式引用前要核對。
- **POC 的結論**（細節在 `docs/steps/`；POC 用 MOMENT 和每 10 ms 訊息數，新規劃為什麼改見 D30、D32）：
  - 老師用 T2：MOMENT 本體不動，每個通道共用分類頭（D23）。二分類 F1 0.993，訓練時沒看過的 gear 99.0%、RPM 96.7%。
  - 老師抓到沒看過的攻擊，主要靠攻擊時其他 ID 被擠亂的整體干擾，不是被偽造的 ID 變多（S12b）。
  - 蒸餾：資料少時加公開窗口有幫助（1% 時 F1 0.84→0.99），但軟標籤跟真實標籤一樣；零日攻擊傳不到學生。
  - 只用訊息數的高斯模型就抓得到 Car-Hacking 的所有攻擊：這個資料集太容易。
  - 所有數字都只有切分種子 0。

## 展示用的指令（主機一 `~/can-fl`，POC）

- `uv run python -m canfl.show data|teacher|best`：在 terminal 顯示資料集、老師的結果、最好的老師 vs 學生（成果、大小、速度），只讀檔案。
- `uv run --no-group teacher --group poc python -m canfl.demo`：現場重跑老師、學生、蒸餾約 16 分鐘（POC 的 MOMENT 要 poc 組，D35），最後跟報告的數字並排比對（2026-10-23 實測 19 項完全一樣）。

## repo 外的東西

- **`C:\Users\asd45\thesis\論文文件\`**：論文相關文件的整理區（全是副本，原檔不刪），目錄在 `README.md`，`bash 更新.sh` 從 repo（`C:\Users\asd45\Desktop\can-fl`）、桌面、下載重新複製。
- **桌面 `CAN-FL 碩論\`**：使用者整理的入口資料夾（規劃的捷徑、要讀的論文、工具、POC 封存）。
- **簡報、教材和「CAN-FL 規劃與進度」看板**放在 claude.ai，是使用者的私人連結，代理打不開；`論文文件` 裡有簡報和報告的離線版。看板（11/07 起）可以在頁面上勾步驟、改狀態、按儲存，存的是線上那一版；repo 的 `docs/plan.html` 是 Claude 同步回來的副本（瀏覽器直接打開也能看，但不能儲存），文字版是 `docs/implementation-plan.md`。**代理不要改這兩個檔**；Claude 要改看板時，先讀線上最新版再改、發布到同一個連結。
  - 簡報：改 `04-簡報\<日期> …-原始檔\` 裡的投影片原始檔，用同一個資料夾的 `build_deck.py` 重建離線版（指令在 `論文文件\README.md`）。
  - 原理圖解：原始檔在 `03-實驗報告\CAN-FL 原理圖解-原始檔\`。
  - 改完要告訴使用者：線上版沒有跟著更新。
- 論文本文寫在 Overleaf。
