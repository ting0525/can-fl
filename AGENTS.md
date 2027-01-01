# 給 AI 代理的交接說明

Codex 會自動讀這份；Claude Code 透過 repo 根目錄的 `CLAUDE.md` 匯入這份。新代理照「先讀這些」的順序讀完，用表格向使用者回報理解，**等使用者交代再開工**。

**先讀 [專案進度](docs/project-status.md)。** 這頁紀錄目前階段、採用的分支和下一項工作。[實驗數據](results/README.md)保留每次實驗的設定、紀錄與結果，[文獻數據](results/literature/README.md)列出原文數字與評估條件。完成新實驗後，將可版本化的設定與結果放到 `results/`，在 `docs/steps/` 留下重現方式，再更新進度與結果索引。

這份文件記錄代理合作方式與程式入口。預設分支 `main` 收錄現行工作成果。模組設計與介面見 `docs/implementation-plan.md`，歷次設計決策見 `docs/decisions.md`。

## 專案一句話

碩士論文：車用 CAN 入侵偵測的聯邦學習平台。雲端預訓練的語言模型 ModernBERT 當老師（在正常的 CAN 報文上做遮蓋填空，填不回去的程度＝異常分數），透過知識包把分數送到車上，教車端的小 Transformer 學生；車上只有正常流量、沒有攻擊標籤，各車本地訓練、FedAvg 聚合，原始 CAN 資料不出車。輸入是每條報文的 ID＋位元組＋時間間隔，不解碼訊號。主線（D46，2027-01-01，取代 D01 的平台優先）：不變的只有 foundation model、CAN bus 入侵偵測、聯邦式學習；論文回答三題：foundation model 有沒有用、放進聯邦式學習還有沒有用、真的跑不跑得動。現行計畫書是 `docs/proposal.md`。資料集 D43 起只用 ROAD（原本 D30、D31 是 Car-Hacking 考平台、ROAD 考模型，要跟指導教授確認），老師、學生、輸入照 D32。IoTtalk 擱置，最後才接（4.6）。

## 先讀這些（照順序）

| # | 檔案 | 內容 |
|---|---|---|
| 1 | `docs/project-status.md` | **目前階段、下一步、等使用者決定的事**，每個數字附出處。以這頁為準，跟舊文件衝突時信這頁 |
| 2 | `docs/teacher-handoff.md`、`docs/student-handoff.md` | 定案的老師（2026-12-06）：`scr-data-ep3-s0-20261127`、打分 F0、測試成績與限制、怎麼重現、怎麼接知識蒸餾。定案的集中式學生（2026-12-18）：main-M＋新融合 `q_align_max`、成績與限制、檔案位置、怎麼接聯邦 |
| 3 | `results/README.md` | 每個結果資料夾對應哪一步、內容是什麼 |
| 4 | `docs/steps/` 最新的幾份 | 每一步的事前登記、執行紀錄、結果、結論。編號 2.2-* 是老師、2.3-* 是學生。最新：老師 2.2-17～2.2-20（12/03–12/06，定案）；學生 2.3-11（FM 引導 Student 的事前登記，含還沒做的 F 聯邦、Z 最終確認）、2.3-12（集中式執行紀錄）。每份前半是開跑前寫的規則，「結果」「結論」在後半 |
| 5 | `docs/decisions.md` | 決策 D00–D46。常用：D46 主線和三個研究問題（取代 D01、D25 的研究問題、D26）、D25–D37 新規劃（D32 老師、學生、輸入；D33 模組化）、D42 切分 v2、D43 只用 ROAD、D44 拿掉 POC 和 Car-Hacking、D45 篩選實驗。改方向前先看有沒有相關決策 |
| 6 | `docs/lit-survey-20261130-road-papers.md` | 最新的文獻整理：用 ROAD 做實驗的論文、做法和成效（逐篇筆記在同名 `-appendix.md`）。前幾版：`lit-survey-20261107-road.md`（ROAD）、`lit-survey-20261113-edge.md`（邊端模型）、`lit-survey-20261116-fm-road.md`（基礎模型＋ROAD） |
| 7 | `docs/interfaces.md` | 7 個介面和開發用的假對方；模組之間只靠這些溝通（D33） |
| 8 | `docs/implementation-plan.md` | 模組、介面、驗收、步驟；是使用者「CAN-FL 規劃與進度」看板的文字版。**代理不要改它，也不要改 `docs/plan.html`**：使用者在線上看板改，Claude 同步回 repo 後用 `python scripts/export_plan.py` 重新產生。已完成的實驗以進度頁和結果檔為準 |

**歷史參考**（背景用，跟上面衝突時以上面為準）：`docs/handover.md`（11/04 的交接摘要；裡面給 Codex 的規則已併進這份，「自己開分支」那條已改成直接在 `main` 上做）、`docs/lit-survey-20261104.md`（資料集角色 D30 的根據；老師和學生的部分已被 D32 取代）、`docs/status-2026-11-21.md`（11/21 快照）。

其他參考：`docs/hosts.md`（主機）、`docs/code-walkthrough.md`（Teacher 程式導讀）、`docs/claims/`（論文論點與證據）、`docs/branches.md`（分支與 tag）、`README.md`（環境和指令）。Markplane 任務與腳本可從 `archive/poc-car-hacking` 查閱。

**已拿掉**（D44）：POC 的步驟表和紀錄（`docs/poc-plan.md`、`docs/steps/S*.md`）、`docs/blocks.md`、`docs/milestones.md`、`docs/experiments.md`、`docs/data.md`（Car-Hacking），以及 POC 和 Car-Hacking 的程式、結果；都在 tag `archive/poc-car-hacking`，用 `git show archive/poc-car-hacking:<路徑>` 看。`C:\Users\asd45\reports\` 裡 10/12–13 的舊選題報告（AIoTtalk、ZTFM）也不用，不要拿來質疑現在的規劃。

## 跟使用者合作的方式

- **用繁體中文回覆**。使用者常用語音輸入，常見誤聽：Kala＝CARLA、Jason＝Jetson、數媒派＝樹莓派。
- **先確認需求再動手**：「我想 demo／show／看一下 X」這類需求，先問清楚給誰看、在哪台機器、要看哪幾項、要多簡單，再提最小的做法。
- **等使用者交代要做哪個模組**，不要自己開工。看板上「可以開工」只表示技術上能做，不表示現在要做。
- **一步一步做**：開工前照 `docs/implementation-plan.md` 那個模組的步驟列成表給使用者確認；每做完一步就在 `docs/steps/` 寫紀錄、向使用者回報（使用者在看板上打勾），**確認後才做下一步**，不要一次做好幾步。
- **只靠介面、用假的對方**（D33）：模組之間只透過 `docs/interfaces.md` 的介面溝通。對方還沒做好，就用模組卡片上寫的「假的對方」開發和驗收；不要等，也不要順手改別的模組。組合（A 單機、B 平台、C 車隊）要使用者說了才做。
- **不要改規劃**：研究設計、模組和組合的劃分、資料集角色、老師和學生的做法（D25–D37）都是使用者定的。標「建議」或「待討論」的還沒定，等使用者決定。有意見寫給使用者，不要直接改文件、`docs/plan.html` 或 `docs/implementation-plan.md`。
- 使用者要求每個方法都要有依據（論文做過，或是該模型的標準用法）；寫建議時講清楚哪些查證過、哪些是憑記憶（標法見「回覆格式」）。討論時直接講主題，不要只講編號。
- 工作區要乾淨：論文相關的程式、圖、文件都放進 repo 或 `論文文件`，不要散在暫存資料夾或桌面。

## 回覆格式（使用者的固定偏好）

- 繁體中文。多用表格、具體數字、真實資料的例子；檔案寫**完整路徑**（例如 `C:\Users\asd45\Desktop\can-fl\docs\project-status.md`）。
- 解釋概念用簡單的話，先舉一個小例子（例如 10 條報文的玩具例子）再講真實數字，必要時用比喻。字少、不要塞太多東西；不要用「…」省略本來該列出的內容。
- 攻擊名稱一律用 ROAD 的英文名稱（使用者 12/18）：`correlated_signal`、`max_speedometer`、`max_engine_coolant_temp`、`reverse_light_off`、`reverse_light_on`、`fuzzing`、`accelerator`；偽裝版寫成 `correlated_signal`（masquerade）或 `masq_correlated_signal`。不要翻成中文（例如「相關訊號」「油門」）。
- 引用論文或方法時標查證程度：✅ 主對話自己讀過原文；🟡 子代理或另一個 AI 讀過原文；📄 只讀摘要或節錄；⚠️ 憑記憶、未核對。
- **每次回覆的最後一行寫「我回答完了」**。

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
- **主機二 `fl-fleet`**（Ubuntu 22.04，3 × RTX 4060 Ti 16 GB）：模擬車隊，共用機器，規則見 `docs/hosts.md`。sudo 密碼需要時向使用者要，只在當下用一次，**不寫進任何檔案、紀錄、記憶或提交**。GPU 閒置時可以跑平行的訓練實驗（D39）：`scripts/host2_sync.sh` 複製程式、`scripts/host2_job.sh start` 開工作（只挑沒人用的卡）。論文要報的時間只在主機一量。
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

- **密碼、token 不寫進任何檔案**，文件裡寫「（向管理員索取）」。sudo 密碼需要時向使用者要，用完不留下來。
- **主機一是使用者的日常桌機，重開機前一定要先問**；主機二重開機的時間也由使用者決定。
- 主機二是共用機器：別人的程序、目錄、容器和映像不動（清單在 `docs/hosts.md`），不能用 docker 群組繞過 sudo。
- 原始資料集只限學術使用，**不進 git、不轉給別人**。標［學校授權］的論文也一樣。
- 不要在步驟之外覆蓋 `outputs/`、`checkpoints/`、`knowledge/`、`features/`；試東西請寫到別的地方（例如 `demo-runs/`）。
- 主機一有其他工作在跑、或顯存不夠時，不要開新的 GPU 工作。

## 現況

2026-12-11：**老師已定案**（2.2-20），學生的集中式階段做完（2.3-12，開發集）；**下一步是學生的聯邦訓練（2.3-11 的 F 階段），要等使用者確認分車方案才開始**。詳細見[專案進度](docs/project-status.md)，老師的設定和知識包交接見 [Teacher 階段交接](docs/teacher-handoff.md)。2.2-12 的注入融合屬早期工作階段，背景保留於 [11/21 歷史快照](docs/status-2026-11-21.md)。

## 報告與論文文件（repo 外）

**`C:\Users\asd45\Desktop\thesis\論文文件\` 只在筆電上**（原 `C:\Users\asd45\thesis` 留有目錄聯結轉址）：不在 git、主機一沒有，所以主機一的 Codex 看不到，要改報告得在筆電做。裡面全是整理用的副本（原檔不刪），目錄和每份報告的雲端連結在 `論文文件\README.md`；`bash 更新.sh` 從 repo、桌面、下載重新複製副本。

| 資料夾 | 內容 |
|---|---|
| `01-研究規劃` | 論文提案、決策紀錄副本、指導教授角色審查 |
| `03-實驗報告\學生模型實驗報告-原始檔\` | **HTML 報告的原始檔**（名字叫「學生」，但老師的報告也在這裡）和 `make_offline.py`；其他報告各有自己的 `…-原始檔` 資料夾 |
| `04-簡報` | 簡報原始檔，各資料夾裡有 `build_deck.py` |
| `08-參考文獻\論文庫\` | 128 篇論文；檔名標［學校授權］的不能外傳 |
| `10-HTML報告\` | **所有 HTML 報告的離線版**，分 1 學生模型、2 老師模型、3 ROAD 資料集、4 文獻導讀；先開 `00 報告導覽.html` |

**改或新增 HTML 報告的流程**（使用者要雲端版和離線版兩份都有）：

1. 改原始檔：`03-實驗報告\學生模型實驗報告-原始檔\<名稱>.html`。有些報告由程式產生，例如「老師模型訓練流程，一步一步看」的模板、資料和產生程式在同一個資料夾的 `teacher-steps-src\`：`python build3.py . ..\teacher-steps-report.html`（要讀筆電的 `C:\Users\asd45\data\can-fl\teacher-road\`；`extract*.py` 從 repo 用 `PYTHONPATH=src` 跑，重新抽資料才需要）。
2. 雲端版：Claude 用 artifact 工具發布到原本的連結（連結在 `論文文件\README.md` 的「線上文件」表）。雲端連結都是使用者的私人連結，其他代理打不開，也不能改分享設定。
3. 離線版：在原始檔資料夾跑 `python make_offline.py`，輸出到 `10-HTML報告\`。新報告先加進 `make_offline.py` 的 `PAGES`。
4. 新報告要補進 `10-HTML報告\00 報告導覽.html` 和 `論文文件\README.md` 的「線上文件」表。
5. 改完告訴使用者哪些版本更新了；線上版沒更新時要講清楚。

其他：

- **簡報**：改 `04-簡報\<日期> …-原始檔\` 裡的投影片原始檔，用同一個資料夾的 `build_deck.py` 重建離線版（指令在 `論文文件\README.md`）。
- **原理圖解**（10/22 POC 時期，已過時）：原始檔 12/21 封存到 `09-封存（舊版）\2026-12-21 整理\03-實驗報告\CAN-FL 原理圖解-原始檔\`。舊版檔案都在 `09-封存（舊版）`，早期實驗紀錄在 `02-實驗紀錄\早期（已被取代）\`。
- **「CAN-FL 規劃與進度」看板**在 claude.ai，是使用者的私人連結。看板（11/07 起）可以在頁面上勾步驟、改狀態、按儲存，存的是線上那一版；repo 的 `docs/plan.html` 是 Claude 同步回來的副本（瀏覽器直接打開也能看，但不能儲存），文字版是 `docs/implementation-plan.md`。**代理不要改這兩個檔**；Claude 要改看板時，先讀線上最新版再改、發布到同一個連結。
- **桌面 `CAN-FL 碩論\`**：使用者整理的入口資料夾（規劃的捷徑、要讀的論文、工具、POC 封存）。
- 論文本文寫在 Overleaf。
