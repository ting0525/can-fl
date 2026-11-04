# 給 AI 代理的交接說明

這份給接手這個 repo 的代理（Codex、Claude 等）看。詳細內容都在 `docs/`，這裡只放規則、現況和該去哪裡找。2026-10-24 由 Claude 寫，進度以 `docs/poc-plan.md` 為準，這份的「現況」一節可能過時。

> **2026-11-04 更新：先讀 `docs/proposal.md`（完整規劃：6 個 Part、小項、模組和介面、要讀的論文；11/04 改成先練模型再接平台，見 D27），再讀 `docs/handover.md`（交接摘要和閱讀順序）、`docs/implementation-plan.md`（執行順序、每一步要做什麼）。** 進度和任務看 Markplane（`.markplane/`；筆電 `& "$env:LOCALAPPDATA\markplane\markplane.exe" ls`）。`docs/poc-plan.md`、`docs/blocks.md`、`docs/milestones.md`、`docs/experiments.md` 都是被取代的舊規劃，留作歷史。下面「先讀這些」和「現況」兩節還是 10/24 的內容，跟 proposal 衝突時以 proposal 為準。下面的規則（合作方式、主機、不能做的事）仍然有效。

## 專案一句話

碩士論文：在實驗室的 IoTtalk 上做車用 CAN 入侵偵測的聯邦學習平台。雲端的時間序列基礎模型 MOMENT 當老師，透過知識蒸餾教車端的 LSTM 學生，各車本地訓練、FedAvg 聚合，原始 CAN 資料不出車。主線是平台優先（D01）：論文要證明平台能把雲端基礎模型的知識穩定送到車端，蒸餾只是平台上的工作負載。POC 期限 2026-12-31。

## 先讀這些

| 檔案 | 內容 |
|---|---|
| `docs/poc-plan.md` | 步驟表（S0–S16、支線 K1–K4），**進度的唯一來源** |
| `docs/decisions.md` | 決策紀錄 D00–D24：定了什麼、為什麼。改方向前先看有沒有相關決策 |
| `docs/steps/` | 每一步的紀錄：設定、結果、遇到的問題、之後要注意 |
| `docs/hosts.md` | 三台主機的規格、連線方式、規則 |
| `docs/data.md` | Car-Hacking 資料集的格式和坑（共用結尾、CRLF、截斷的最後一行） |
| `README.md` | 環境、各步驟的執行指令、展示用的指令 |

論文層級的規劃在使用者筆電的 `Desktop\can-fl-plan.html`。`C:\Users\asd45\reports\` 裡 10/12–13 的舊選題報告（AIoTtalk、ZTFM）已經不用，不要拿來質疑現在的規劃。

## 跟使用者合作的方式

- **用繁體中文回覆**。使用者常用語音輸入，常見誤聽：Kala＝CARLA、Jason＝Jetson、數媒派＝樹莓派。
- **先確認需求再動手**：「我想 demo／show／看一下 X」這類需求，先問清楚給誰看、在哪台機器、要看哪幾項、要多簡單，再提最小的做法。
- **一步一步做**：開工前先用表格列步驟；每做完一步就更新 `docs/poc-plan.md` 的狀態、在 `docs/steps/` 寫紀錄、向使用者回報，**確認後才做下一步**，不要一次做好幾步。
- 使用者喜歡表格、具體數字和真實資料的例子；解釋概念時用簡單的話，必要時用比喻。
- 工作區要乾淨：論文相關的程式、圖、文件都放進 repo 或 `論文文件`，不要散在暫存資料夾或桌面。

## 開工前先檢查（可能有其他代理同時在做）

使用者可能同時開著 Claude 的工作階段，也在動這個 repo 和主機一。開工前：

1. 筆電 repo：`git status`、`git branch -a`、`git log origin/main -5`。有別人沒提交的改動，先問使用者。
2. 主機一有沒有工作在跑：`scripts/host1_job.sh status <名稱>`，或看 `~/logs/*.pid` 指的行程還在不在、`nvidia-smi` 的顯存。
3. 自己的工作用新分支，必要時用 `git worktree` 開另一個資料夾，不要切換別人正在用的分支。

## 怎麼開發、怎麼跑

- **筆電**（Windows 11，Git Bash／PowerShell）：寫程式、提交、推上 GitHub（私人 repo `ting0525/can-fl`，`gh` 已登入）。
  - uv 環境只支援 Linux x86_64（D14），**筆電不能 `uv sync`**。lint 用 `uvx ruff@0.14 check .` 和 `uvx ruff@0.14 format --check .`；測試到主機一跑。
- **主機一 `fl-cloud`**（Windows＋WSL2 Ubuntu-24.04，RTX 5060 Ti 16 GB）：所有實驗都在這台的 WSL 裡跑。
  - 程式在 `~/can-fl`，用唯讀 deploy key 從 GitHub 拉，**只在筆電推**。
  - 從筆電執行：`ssh fl-cloud "wsl -d Ubuntu-24.04 -- bash -lc '<指令>'"`；指令複雜時先 base64（`scripts/host1_job.sh` 裡有現成的寫法）。
  - **WSL 在 SSH 登出後會關**：超過幾分鐘的工作一律用 `scripts/host1_job.sh start <名稱> '<指令>'`，輸出在 `~/logs/<名稱>.log`（D15）。
  - GPU：顯存不夠時 WSL 不會報錯，而是借系統記憶體拖慢整台桌機，峰值控制在約 10 GB 以內（D19）。
- **分支**：每個步驟一個分支（例如 `s13-flower`），做完更新步驟表、寫紀錄，再合回 `main`；`main` 隨時要能跑。提交訊息用英文。
- **CI**（GitHub Actions）：`ruff check`、`ruff format --check`、`pytest`，用 CPU 版 torch。
- **每一步收尾**：在筆電跑 `scripts/sync_laptop.sh`，把主機一的 `~/data/can-fl` 同步到筆電的 `C:\Users\asd45\data\can-fl`，結果 JSON 複製到 `results/`，跟紀錄一起提交（D21）。

## 資料在哪

| 位置 | 內容 |
|---|---|
| 主機一 `~/data/can-fl/raw/car-hacking/` | 原始資料集（5 個檔） |
| `~/data/can-fl/processed/car-hacking-10ms/` | 前處理結果（10 ms × 29 通道）和切分 `split-seed0.json` |
| `~/data/can-fl/features/` | MOMENT 特徵的快取 |
| `~/data/can-fl/knowledge/` | 知識包（S11） |
| `~/data/can-fl/outputs/` | 各步驟的結果 JSON（`results/` 有副本） |
| `~/data/can-fl/checkpoints/` | 老師的分類頭、微調後的權重 |
| `~/data/can-fl/demo-runs/` | `canfl.demo` 的輸出，只有這裡可以隨便寫 |
| 筆電 `C:\Users\asd45\data\can-fl\` | 上面整份的副本，`logs-host1/` 是主機一的 `~/logs` |

## 不能做的事

- **密碼、token 不寫進任何檔案**，文件裡寫「（向管理員索取）」。sudo 密碼需要時向使用者要。
- **主機一是使用者的日常桌機，重開機前一定要先問**；主機二重開機的時間也由使用者決定。
- 原始資料集只限學術使用，**不進 git、不轉給別人**。
- 不要在步驟之外覆蓋 `outputs/`、`checkpoints/`、`knowledge/`、`features/`；試東西請寫到別的地方（例如 `demo-runs/`）。
- 主機一有其他工作在跑、或顯存不夠時，不要開新的 GPU 工作。

## 現況（2026-10-24）

- **完成**：S0–S8、S11、S12、S12b，都已合回 `main`。
- **下一步**：S13，把訓練函式包進 Flower 跑多進程，先 1 台車，確認跟集中式（S12）的數字對得上；接著 S14 主要實驗。
- **卡住**：S9、S10（IoTtalk device model）要實驗室 IoTtalk 管理者協助。
- **等指導教授決定**：要不要加 ROAD 當第二個資料集（`docs/dataset-survey.md`）、論文主張怎麼寫。
- **目前的結論**（細節在各步紀錄）：
  - 老師用 T2：MOMENT 本體不動，每個通道共用分類頭（D23）。二分類 F1 0.993，訓練時沒看過的 gear 99.0%、RPM 96.7%。
  - 只用訊息數的監督式模型和學生 LSTM 抓不到沒看過的偽造攻擊（0–3%）。
  - S12b 通道歸因：老師抓到沒看過的攻擊，主要靠攻擊時其他 ID 被擠亂的整體干擾，不是被偽造的 ID 變多。S7 紀錄裡「不管哪個通道」的解讀要以這個為準。
  - 蒸餾（S12、S12b）：資料少時加公開窗口有幫助（1% 時 F1 0.84→0.99），但軟標籤跟真實標籤一樣；零日攻擊傳不到學生。
  - 只用訊息數的異常偵測也抓得到所有攻擊：Car-Hacking 太容易。
- 所有數字都只有切分種子 0；之後的主要實驗要用 3 個種子。

## 展示用的指令（主機一 `~/can-fl`）

- `uv run python -m canfl.show data|teacher|best`：在 terminal 顯示資料集、老師的結果、最好的老師 vs 學生（成果、大小、速度），只讀檔案。
- `uv run python -m canfl.demo`：現場重跑老師、學生、蒸餾約 16 分鐘，最後跟報告的數字並排比對（2026-10-23 實測 19 項完全一樣）。

## repo 外的東西

- **`C:\Users\asd45\thesis\論文文件\`**：論文相關文件的整理區（全是副本，原檔不刪），目錄在 `README.md`，`bash 更新.sh` 從 repo、桌面、下載重新複製。
- **簡報和教材**（41 頁進度報告、老師模型報告、原理圖解、實驗詳細報告）放在 claude.ai，是使用者的私人連結，代理打不開；`論文文件` 裡有離線版和原始檔。
  - 簡報：改 `04-簡報\<日期> …-原始檔\` 裡的投影片原始檔，用同一個資料夾的 `build_deck.py` 重建離線版（指令在 `論文文件\README.md`）。
  - 原理圖解：原始檔在 `03-實驗報告\CAN-FL 原理圖解-原始檔\`。
  - 改完要告訴使用者：線上版沒有跟著更新。
- 論文本文寫在 Overleaf。
