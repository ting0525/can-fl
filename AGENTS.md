# 給 AI 代理的交接說明

**先讀 [專案進度](docs/project-status.md)。** 這頁紀錄目前階段、採用的分支和下一項工作。[實驗數據](results/README.md)保留每次實驗的設定、紀錄與結果，[文獻數據](results/literature/README.md)列出原文數字與評估條件。完成新實驗後，將可版本化的設定與結果放到 `results/`，在 `docs/steps/` 留下重現方式，再更新進度與結果索引。

這份文件記錄代理合作方式與程式入口。預設分支 `main` 收錄現行工作成果。模組設計與介面見 `docs/implementation-plan.md`，歷次設計決策見 `docs/decisions.md`。

## 專案一句話

碩士論文：車用 CAN 入侵偵測的聯邦學習平台。雲端預訓練的語言模型 ModernBERT 當老師（在正常的 CAN 報文上做遮蓋填空，填不回去的程度＝異常分數），透過知識包把分數送到車上，教車端的小 Transformer 學生；車上只有正常流量、沒有攻擊標籤，各車本地訓練、FedAvg 聚合，原始 CAN 資料不出車。輸入是每條報文的 ID＋位元組＋時間間隔，不解碼訊號。主線是平台優先（D01）：論文要證明平台能把雲端基礎模型的知識穩定送到車端，蒸餾只是平台上的工作負載。資料集 D43 起只用 ROAD（原本 D30、D31 是 Car-Hacking 考平台、ROAD 考模型，要跟指導教授確認），老師、學生、輸入照 D32。IoTtalk 擱置，最後才接（4.6）。

## 先讀這些

| # | 檔案 | 內容 |
|---|---|---|
| 1 | `docs/handover.md` | 摘要、閱讀順序、**給 Codex 的規則** |
| 2 | `docs/implementation-plan.md` | 四個問題（討論到哪、哪些模組可以開工、實作進度、能不能跟教授報告）、每個模組的狀態、介面、假的對方、驗收、步驟、拓樸、組合、待討論；是使用者「CAN-FL 規劃與進度」看板的文字版。**代理不要改它，也不要改 `docs/plan.html`**：使用者在線上看板改，Claude 同步回 repo 後用 `python scripts/export_plan.py` 重新產生 |
| 3 | `docs/decisions.md` | 決策 D00–D45（D42 新切分 v2、D43 只用 ROAD、D44 拿掉 POC 和 Car-Hacking、D45 2.2-14 篩選實驗）；新規劃是 D25–D37，老師、學生、輸入看 D32，模組化看 D33，老師的細節看 D34、D36、D37（ROAD），環境看 D35。改方向前先看有沒有相關決策 |
| 4 | `docs/lit-survey-20261104.md` | 資料集角色（D30）的根據、反證；老師和學生的部分已被 D32 取代 |
| 5 | `docs/proposal.md` | 完整規劃：研究問題、6 個 Part、資料、不做的事、要讀的論文 |
| 6 | `docs/interfaces.md` | 7 個介面和開發用的假對方；模組之間只靠這些溝通（D33） |

參考：`docs/hosts.md`（主機）、`docs/steps/`（實驗紀錄）、`docs/code-walkthrough.md`（Teacher 程式導讀）、`docs/branches.md`（分支與 tag）、`README.md`（環境和指令）。Markplane 任務與腳本可從 `archive/poc-car-hacking` 查閱。

**已拿掉**（D44）：POC 的步驟表和紀錄（`docs/poc-plan.md`、`docs/steps/S*.md`）、`docs/blocks.md`、`docs/milestones.md`、`docs/experiments.md`、`docs/data.md`（Car-Hacking），以及 POC 和 Car-Hacking 的程式、結果；都在 tag `archive/poc-car-hacking`，用 `git show archive/poc-car-hacking:<路徑>` 看。`C:\Users\asd45\reports\` 裡 10/12–13 的舊選題報告（AIoTtalk、ZTFM）也不用，不要拿來質疑現在的規劃。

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

1. repo：先跑 `scripts\sync.ps1`（拉最新，見下一節），再看 `git status`。有別人沒提交的改動，先問使用者。
2. 主機一有沒有工作在跑：`scripts/host1_job.sh status <名稱>`，或看 `~/logs/*.pid` 指的行程還在不在、`nvidia-smi` 的顯存。
3. 要做大改動才開新分支（先跟使用者說），必要時用 `git worktree` 開另一個資料夾；不要切換別人正在用的分支。

## 兩台電腦同步（筆電、主機一；2026-11-28 起）

使用者會分別在筆電（Claude）和主機一（Codex）上工作。GitHub 的 `main` 是中心，兩台都是 `main` 的 git 資料夾：

| 機器 | 工作資料夾 | 推送權限 |
|---|---|---|
| 筆電 | `C:\Users\asd45\Desktop\can-fl` | 使用者的 GitHub 帳號（`gh` 已登入） |
| 主機一（Windows） | `C:\Users\tim\Desktop\can-fl` | 只對 can-fl 有效的可寫 deploy key `C:\Users\tim\.ssh\id_canfl_github`，設在這個資料夾的 `core.sshCommand`（用 git 自帶的 ssh；Windows 內建的 ssh 會讓 clone 卡住） |
| 主機一（WSL）`~/can-fl` | 只拿來跑實驗，唯讀 deploy key，不在那裡改程式 | 不能推 |

1. **開工先拉**：`powershell -ExecutionPolicy Bypass -File scripts\sync.ps1`（`-Status` 只看狀態）。
2. **使用者說「同步」或「收工」**：`powershell -ExecutionPolicy Bypass -File scripts\sync.ps1 -Push -Message "<一句英文摘要>"`（Claude 另加 `-Trailer "Co-Authored-By: …"`）。腳本先拉、列出要提交的檔、提交、推送。**這是使用者 11/28 給的固定授權**；其他時候提交、推送照舊要使用者明確說。
3. 腳本停下來（衝突、單檔超過 50 MB、不在 `main`）就告訴使用者。不要強制推送，不要自己丟掉另一台的改動。
4. 同一個檔不要兩台同時改。改完就同步：小步、常推。
5. 不進 git 的照舊（`.gitignore`）：資料、權重、分數（`*.npz`）、`outputs/`。大檔放主機的 `~/data/can-fl`。draw.io 原始檔（`.drawio`）11/29 起進 git，放在 `docs/figures/`，在哪台畫都會同步。
6. 另一個工作階段沒做完的 2.2-12（注入融合）檔案，11/29 搬出 repo，放在筆電的 `C:\Users\asd45\data\can-fl\archive\2.2-12-wip-20261129\`（照原路徑保留，附 sha256）。要繼續做再照原路徑搬回來。
7. 主機一桌面的 `can-fl-20261121-old` 是 11/21 的舊快照（不是 git），只留作備份，不要在那裡工作。

## 怎麼開發、怎麼跑

- **筆電**（Windows 11，Git Bash／PowerShell）：repo 在 `C:\Users\asd45\Desktop\can-fl`（2026-11-04 從 `C:\Users\asd45\thesis\can-fl` 搬來，舊紀錄裡的舊路徑一律換成新的）。寫程式、提交、推上 GitHub（私人 repo `ting0525/can-fl`，`gh` 已登入）。
  - uv 環境只支援 Linux x86_64（D14），**筆電不能 `uv sync`**。lint 用 `uvx ruff@0.14 check .` 和 `uvx ruff@0.14 format --check .`；測試到主機一跑。只用 numpy 的模組可以在筆電用 `uvx --python 3.11 --with numpy pytest` 測。
- **主機一 `fl-cloud`**（Windows＋WSL2 Ubuntu-24.04，RTX 5060 Ti 16 GB）：所有實驗都在這台的 WSL 裡跑。
  - 程式在 `~/can-fl`，用唯讀 deploy key 從 GitHub 拉，只拿來跑實驗、不在那裡改。改程式和文件在筆電或主機一 Windows 的 `C:\Users\tim\Desktop\can-fl`（見「兩台電腦同步」）。
  - 從筆電執行：`ssh fl-cloud "wsl -d Ubuntu-24.04 -- bash -lc '<指令>'"`；指令複雜時先 base64（`scripts/host1_job.sh` 裡有現成的寫法）。
  - **WSL 在 SSH 登出後會關**：超過幾分鐘的工作一律用 `scripts/host1_job.sh start <名稱> '<指令>'`，輸出在 `~/logs/<名稱>.log`（D15）。
  - GPU：顯存不夠時 WSL 不會報錯，而是借系統記憶體拖慢整台桌機，峰值控制在約 10 GB 以內（D19）。
- **主機二 `fl-fleet`**（Ubuntu 22.04，3 × RTX 4060 Ti 16 GB）：模擬車隊，共用機器，規則見 `docs/hosts.md`。sudo 密碼還沒拿到（5.0）。GPU 閒置時可以跑平行的訓練實驗（D39）：`scripts/host2_sync.sh` 複製程式、`scripts/host2_job.sh start` 開工作（只挑沒人用的卡）。論文要報的時間只在主機一量。
- **分支**：日常進度直接在 `main` 上，用同步腳本在兩台之間同步（見「兩台電腦同步」）；要開新分支做大改動先跟使用者說（舊分支見 `docs/branches.md`）。做完寫紀錄、告訴使用者；**提交、推送都要使用者明確說**（說「同步」或「收工」就算）。`main` 隨時要能跑。提交訊息用英文。
- **CI**（GitHub Actions）：`ruff check`、`ruff format --check`、`pytest`，用 CPU 版 torch。
- **每一步收尾**：在筆電跑 `scripts/sync_laptop.sh`，把主機一的 `~/data/can-fl` 同步到筆電的 `C:\Users\asd45\data\can-fl`，結果 JSON 複製到 `results/`，跟紀錄一起提交（D21）。

## 資料在哪

| 位置 | 內容 |
|---|---|
| 主機 `~/data/can-fl/raw/road/` | ROAD 原始檔（`road/ambient`、`road/attacks`，sha256 在 `SOURCE.txt`）；主機一另有 `raw/car-hacking/`（D44 前用的 Car-Hacking，程式拿掉了，資料沒刪） |
| `~/data/can-fl/teacher-road/` | ROAD 老師：`frames-cache/`（讀好的報文）、`runs/<名稱>/`（權重、分數、整段打分）；主機二跑的在主機二 |
| `~/data/can-fl/knowledge/` | 知識包（`teacher-road-*`；POC 的 S11 舊包也在這裡，不覆蓋） |
| `~/data/can-fl/teacher/`、`processed/`、`features/`、`outputs/`、`checkpoints/`、`demo-runs/` | D44 前的 Car-Hacking 老師和 POC 留下的資料；程式已拿掉，資料先不刪 |
| 筆電 `C:\Users\asd45\data\can-fl\` | 主機一資料的副本，`logs-host1/` 是主機一的 `~/logs`；`archive/` 放從 repo 搬出來、沒進 git 的舊檔 |

## 不能做的事

- **密碼、token 不寫進任何檔案**，文件裡寫「（向管理員索取）」。sudo 密碼需要時向使用者要。
- **主機一是使用者的日常桌機，重開機前一定要先問**；主機二重開機的時間也由使用者決定。
- 主機二是共用機器：別人的程序、目錄、容器和映像不動（清單在 `docs/hosts.md`），不能用 docker 群組繞過 sudo。
- 原始資料集只限學術使用，**不進 git、不轉給別人**。標［學校授權］的論文也一樣。
- 不要在步驟之外覆蓋 `outputs/`、`checkpoints/`、`knowledge/`、`features/`；試東西請寫到別的地方（例如 `demo-runs/`）。
- 主機一有其他工作在跑、或顯存不夠時，不要開新的 GPU 工作。

## 現況

[專案進度](docs/project-status.md)集中紀錄目前階段、已驗證結果、待確認事項與下一步。Teacher 的設定和知識包交接見 [Teacher 階段交接](docs/teacher-handoff.md)。2.2-12 的注入融合屬早期工作階段，背景保留於 [11/21 歷史快照](docs/status-2026-11-21.md)。

## repo 外的東西

- **`C:\Users\asd45\thesis\論文文件\`**：論文相關文件的整理區（全是副本，原檔不刪），目錄在 `README.md`，`bash 更新.sh` 從 repo（`C:\Users\asd45\Desktop\can-fl`）、桌面、下載重新複製。
- **桌面 `CAN-FL 碩論\`**：使用者整理的入口資料夾（規劃的捷徑、要讀的論文、工具、POC 封存）。
- **簡報、教材和「CAN-FL 規劃與進度」看板**放在 claude.ai，是使用者的私人連結，代理打不開；`論文文件` 裡有簡報和報告的離線版。看板（11/07 起）可以在頁面上勾步驟、改狀態、按儲存，存的是線上那一版；repo 的 `docs/plan.html` 是 Claude 同步回來的副本（瀏覽器直接打開也能看，但不能儲存），文字版是 `docs/implementation-plan.md`。**代理不要改這兩個檔**；Claude 要改看板時，先讀線上最新版再改、發布到同一個連結。
  - 簡報：改 `04-簡報\<日期> …-原始檔\` 裡的投影片原始檔，用同一個資料夾的 `build_deck.py` 重建離線版（指令在 `論文文件\README.md`）。
  - 原理圖解：原始檔在 `03-實驗報告\CAN-FL 原理圖解-原始檔\`。
  - 改完要告訴使用者：線上版沒有跟著更新。
- 論文本文寫在 Overleaf。
