# can-fl

車用 CAN 入侵偵測的聯邦學習平台（碩士論文）。

雲端的時間序列基礎模型 MOMENT 當老師，透過知識蒸餾教車端的 LSTM 學生。各車在本地訓練、以 FedAvg 聚合，原始 CAN 資料不離開車輛。平台建在實驗室的 IoTtalk 上。

## 目錄

| 路徑 | 內容 | 從哪一步開始有 |
|---|---|---|
| `docs/` | 規劃、決策紀錄、主機資訊、架構圖、每一步的紀錄 | S0 |
| `src/canfl/` | 共用程式：前處理、老師、學生、本地訓練、聚合、知識包 | S2 |
| `tests/` | 單元測試，CI 會跑 | S2 |
| `scripts/` | 操作用的腳本，例如在主機一跑長時間工作、同步資料到筆電 | S2 |
| `results/` | 每一步的實驗結果檔（JSON），從主機一複製過來 | S7 |
| `poc/` | Flower 外殼、實驗設定、執行腳本 | S13 |
| `platform/` | 車端代理、FL 協調器、模型倉庫 | 第二階段 |
| `deploy/` | K8s 設定、設備安裝 | 第二階段 |

目錄等用到時才建，不先放空資料夾。

## 不進 git 的東西

原始資料、窗口資料、模型權重、知識包都很大，資料集也不該轉發，所以放在各主機的 `~/data/can-fl/`。每一步做完會同步一份到筆電的 `~/data/can-fl/`（D21，見 `docs/hosts.md`）。repo 只放下載和前處理的腳本，以及檔案的檢查碼。實驗結果檔很小，會進 git，放在 `results/`。

## 文件

- [POC 規劃與步驟表](docs/poc-plan.md)：目標、成功標準、每一步的進度
- [決策紀錄](docs/decisions.md)：定了什麼、為什麼
- [實驗室主機](docs/hosts.md)：規格、用途、連線方式
- [平台架構](docs/architecture.md)：架構圖與說明
- [資料集](docs/data.md)：來源、引用、格式、要注意的地方
- [每一步的紀錄](docs/steps/)：做了什麼、結果、遇到的問題

論文層級的規劃在提案網頁（本機 `Desktop\can-fl-plan.html`）和 Claude Docs 的論文規劃文件；論文本文寫在 Overleaf。

## 環境

用 [uv](https://docs.astral.sh/uv/) 管理，Python 3.11，版本鎖在 `uv.lock`（原因見 D14）。只支援 Linux x86_64。

有 NVIDIA GPU（主機一）：預設就裝 CUDA 12.8 版的 torch。

```bash
uv sync --frozen
uv run python -m canfl.envcheck  # 檢查套件和 GPU
uv run pytest -q
```

沒有 GPU（CI、之後的車端）：改用 CPU 版的 torch。`uv run` 每次都會照預設把環境同步回 cu128，所以要加 `UV_NO_SYNC=1`。

```bash
uv sync --frozen --no-group cu128 --group cpu
UV_NO_SYNC=1 uv run pytest -q
```

在筆電改了相依套件後執行 `uv lock`，把 `uv.lock` 一起提交。

預設裝 `teacher` 組（新版 transformers，給 ModernBERT 老師用）。POC 的 MOMENT 要的 momentfm 鎖舊版 transformers，放在互斥的 `poc` 組（D35）：跑 POC 的訓練、`canfl.demo`、`envcheck` 的 MOMENT 檢查時改用

```bash
uv run --no-group teacher --group poc python -m canfl.demo
```

切換組別時 uv 會重新同步 `.venv`，換回來時再用一般的 `uv run`。

## 資料

在主機一的 WSL 裡（細節見 [資料集](docs/data.md)）：

```bash
scripts/get_car_hacking.sh                # 下載原始檔到 ~/data/can-fl/raw/car-hacking/（S3）
uv run python -m canfl.data.preprocess    # 切成每 10 ms 的訊息數，存到 ~/data/can-fl/processed/（S4）
uv run python -m canfl.data.split         # 分成公開、本地（5 台車）、測試（S5）
```

## 老師

在主機一的 WSL 裡，要用 GPU（顯存的規則見 D19）：

```bash
uv run python -m canfl.teacher.bench      # 量 MOMENT 的顯存和速度（S6）
uv run python -m canfl.teacher.probe      # 線性探測：各類 F1、誤報率（S7）
uv run python -m canfl.teacher.explore    # 老師的其他訓練方式：分類頭、異常偵測、微調（S7b）
```

## 學生

```bash
uv run python -m canfl.student.s08        # 集中式 LSTM，不蒸餾（S8）；學生很小，加 --device cpu 也只要幾分鐘
```

## 展示

在 terminal 顯示資料集和老師的訓練結果。只讀現有的檔案，不重算、不用 GPU，實驗在跑時也能用。

```bash
ssh fl-cloud                              # 進主機一（Windows）
wsl                                       # 進 WSL
cd ~/can-fl
uv run python -m canfl.show data          # 資料集：原始檔、訊息範例、前處理、切分、熱圖
uv run python -m canfl.show teacher       # 老師：S7 線性探測、沒看過的攻擊、S7b、訓練過程
uv run python -m canfl.show best          # 最好的老師（T2）vs 最好的學生（S8）：成果、大小、速度
```

- 加 `--step`：每一段停下來，按 Enter 再往下，適合邊講邊翻。
- `data --attack dos`（或 `fuzzy`、`rpm`）：換訊息範例和熱圖的攻擊，預設 gear。
- terminal 視窗先放到最大（至少約 110 欄），表格和熱圖才不會被擠壓。

現場重跑幾項訓練，進度和結果印在 terminal，最後跟之前報告的數字並排比。設定跟原本的步驟一樣，數字應該一樣或只差一點點。結果只寫進 `~/data/can-fl/demo-runs/<時間>/`，不動原本的結果和模型。

下面的 `canfl.demo` 要用 poc 組：每行的 `uv run` 換成 `uv run --no-group teacher --group poc`（D35）。

```bash
uv run python -m canfl.demo --list           # 列出會跑什麼、大概多久
uv run python -m canfl.demo                  # 老師（MOMENT 抽特徵、S7、T2、知識包）＋學生（S8）＋蒸餾（S12），約 18 分鐘
uv run python -m canfl.demo --only student   # 只跑某幾段：teacher、student、distill
uv run python -m canfl.demo --finetune lora  # 另外微調 MOMENT 一次（lora 或 full），多約 25 分鐘
```

有其他工作在跑、或 GPU 顯存不夠時不會開始（D19），確定沒問題再加 `--force`。

## 工作方式

- 每個步驟開一個分支（例如 `s04-preprocess`），做完更新步驟表、在 `docs/steps/` 寫紀錄，再合回 `main`。
- `main` 隨時都要能跑。
- 在筆電寫程式，推上 GitHub，再到主機一拉下來跑實驗。
- 每一步做完跑 `scripts/sync_laptop.sh`：主機一的資料同步到筆電，結果檔複製到 `results/`，跟紀錄一起提交（D21）。
