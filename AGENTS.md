# 給 AI 代理的交接說明

這份給接手這個 repo 的代理（Codex、Claude 等）看。詳細內容都在 `docs/`，這裡只放規則、現況和該去哪裡找。2026-10-24 由 Claude 寫，**2026-11-04 更新成 6 個 Part 的新規劃**。進度和任務看 Markplane，每一步要做什麼看 `docs/implementation-plan.md`。

## 專案一句話

碩士論文：車用 CAN 入侵偵測的聯邦學習平台。雲端的時間序列基礎模型 MOMENT 當老師，透過知識蒸餾教車端的 LSTM 學生；車上只有正常流量、沒有攻擊標籤，各車本地訓練、FedAvg 聚合，原始 CAN 資料不出車。主線是平台優先（D01）：論文要證明平台能把雲端基礎模型的知識穩定送到車端，蒸餾只是平台上的工作負載。資料集和老師的做法暫定照 D30、D31。IoTtalk 擱置，最後才接（4.6）。

## 先讀這些

| # | 檔案 | 內容 |
|---|---|---|
| 1 | `docs/handover.md` | 摘要、閱讀順序、**給 Codex 的規則** |
| 2 | `docs/implementation-plan.md` | 執行順序、每個小項每一步要做什麼、待討論清單；是使用者「CAN-FL 實作規畫」網頁的文字版 |
| 3 | `docs/decisions.md` | 決策 D00–D31；11/04 的新規劃是 D25–D31。改方向前先看有沒有相關決策 |
| 4 | `docs/lit-survey-20261104.md` | 資料集和老師做法（D30）的根據、反證 |
| 5 | `docs/proposal.md` | 完整規劃：研究問題、6 個 Part、資料、不做的事、要讀的論文 |
| 6 | Markplane（`.markplane/`；筆電 `& "$env:LOCALAPPDATA\markplane\markplane.exe" ls`） | 卡片和進度 |

參考：`docs/hosts.md`（三台主機）、`docs/data.md`（Car-Hacking 的格式和坑）、`docs/steps/`（POC 各步的紀錄）、`docs/interfaces.md`（介面的參考初稿）、`README.md`（環境和 POC 的指令）。

**已被取代、只留作歷史**：`docs/poc-plan.md`（POC 的步驟表）、`docs/blocks.md`、`docs/milestones.md`、`docs/experiments.md`。`C:\Users\asd45\reports\` 裡 10/12–13 的舊選題報告（AIoTtalk、ZTFM）也不用，不要拿來質疑現在的規劃。

## 跟使用者合作的方式

- **用繁體中文回覆**。使用者常用語音輸入，常見誤聽：Kala＝CARLA、Jason＝Jetson、數媒派＝樹莓派。
- **先確認需求再動手**：「我想 demo／show／看一下 X」這類需求，先問清楚給誰看、在哪台機器、要看哪幾項、要多簡單，再提最小的做法。
- **等使用者交代要做哪個小項**，不要自己開工。
- **一步一步做**：開工前照 `docs/implementation-plan.md` 那個小項的步驟列成表給使用者確認；每做完一步就更新 Markplane（勾驗收項目、改狀態）、在 `docs/steps/` 寫紀錄、向使用者回報，**確認後才做下一步**，不要一次做好幾步。
- **不要改規劃**：研究設計、6 個 Part 和順序、資料集角色、老師的做法（D25–D31）都是使用者定的。有意見寫給使用者，不要直接改文件或 Markplane 的結構。Markplane 不要加跨 Part 的依賴線。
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
- **主機二 `fl-fleet`**（Ubuntu 22.04）：模擬車隊，共用機器，規則見 `docs/hosts.md`。sudo 密碼還沒拿到（5.0）。
- **分支**：每個小項一個分支（例如 `1.1-car-hacking-data`），做完更新 Markplane、寫紀錄；**提交、推送、合回 `main` 都要使用者明確說**。`main` 隨時要能跑。提交訊息用英文。
- **CI**（GitHub Actions）：`ruff check`、`ruff format --check`、`pytest`，用 CPU 版 torch。
- **每一步收尾**：在筆電跑 `scripts/sync_laptop.sh`，把主機一的 `~/data/can-fl` 同步到筆電的 `C:\Users\asd45\data\can-fl`，結果 JSON 複製到 `results/`，跟紀錄一起提交（D21）。

## 資料在哪

| 位置 | 內容 |
|---|---|
| 主機一 `~/data/can-fl/raw/car-hacking/` | 原始資料集（5 個檔）；ROAD 會下載到 `raw/road/`（1.2） |
| `~/data/can-fl/processed/car-hacking-10ms/` | POC 的前處理結果（10 ms × 29 通道）和切分 `split-seed0.json` |
| `~/data/can-fl/fl/` | 新規劃的匯出檔（1.1、1.2 產生，格式見 `docs/interfaces.md` 第 1 節） |
| `~/data/can-fl/features/` | MOMENT 特徵的快取 |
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

## 現況（2026-11-04）

- **POC**（S0–S12b，10/20–10/23）完成，已合回 `main`；只是 POC，新規劃不用管它的進度，但程式和結論可以沿用。
- **新規劃**：6 個 Part、照順序做（D27–D31），已合回 `main`。順序：1.1 → 1.2 資料 → 2.1 指標 → 2.2 老師 → 2.3 學生 → 2.4 單機聯邦 → 3.1、3.2 RQ2 → 4.1–4.5 平台 → 6.1–6.3 RQ1、RQ3；5 車隊環境是旁線。
- **下一步**：1.1 Car-Hacking 資料，等使用者交代。
- **卡住**：5.0 主機二 sudo 密碼。
- **要跟指導教授確認**：D30 的 ROAD 當主力、車端沒有攻擊標籤；網路找到的論文正式引用前要核對。
- **POC 的結論**（細節在 `docs/steps/`；新規劃為什麼改，見 `docs/lit-survey-20261104.md` 的「反證和風險」）：
  - 老師用 T2：MOMENT 本體不動，每個通道共用分類頭（D23）。二分類 F1 0.993，訓練時沒看過的 gear 99.0%、RPM 96.7%。
  - 老師抓到沒看過的攻擊，主要靠攻擊時其他 ID 被擠亂的整體干擾，不是被偽造的 ID 變多（S12b）。
  - 蒸餾：資料少時加公開窗口有幫助（1% 時 F1 0.84→0.99），但軟標籤跟真實標籤一樣；零日攻擊傳不到學生。
  - 只用訊息數的高斯模型就抓得到 Car-Hacking 的所有攻擊：這個資料集太容易。
  - 所有數字都只有切分種子 0。

## 展示用的指令（主機一 `~/can-fl`，POC）

- `uv run python -m canfl.show data|teacher|best`：在 terminal 顯示資料集、老師的結果、最好的老師 vs 學生（成果、大小、速度），只讀檔案。
- `uv run python -m canfl.demo`：現場重跑老師、學生、蒸餾約 16 分鐘，最後跟報告的數字並排比對（2026-10-23 實測 19 項完全一樣）。

## repo 外的東西

- **`C:\Users\asd45\thesis\論文文件\`**：論文相關文件的整理區（全是副本，原檔不刪），目錄在 `README.md`，`bash 更新.sh` 從 repo（`C:\Users\asd45\Desktop\can-fl`）、桌面、下載重新複製。
- **桌面 `CAN-FL 碩論\`**：使用者整理的入口資料夾（規劃的捷徑、要讀的論文、工具、POC 封存）。
- **簡報、教材和「CAN-FL 實作規畫」網頁**放在 claude.ai，是使用者的私人連結，代理打不開；`論文文件` 裡有簡報和報告的離線版，實作規畫的文字版是 `docs/implementation-plan.md`。
  - 簡報：改 `04-簡報\<日期> …-原始檔\` 裡的投影片原始檔，用同一個資料夾的 `build_deck.py` 重建離線版（指令在 `論文文件\README.md`）。
  - 原理圖解：原始檔在 `03-實驗報告\CAN-FL 原理圖解-原始檔\`。
  - 改完要告訴使用者：線上版沒有跟著更新。
- 論文本文寫在 Overleaf。
