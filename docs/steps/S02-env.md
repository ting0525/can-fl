# S2 Python 環境與 CI

日期：2026-10-21　狀態：完成

## 結果

三個完成條件都達到：

- **GPU 能用、套件都能載入**：在主機一的 WSL 裡執行 `uv run python -m canfl.envcheck --require-gpu`，結果如下。
- **環境檔進 repo**：`pyproject.toml`、`uv.lock`（120 個套件）、`.python-version`。
- **CI 綠燈**：GitHub Actions 上 ruff 和 pytest 都過，一次約 34 秒。

```
python      3.11.17
numpy       1.26.4
torch       2.11.0+cu128 (cuda build 12.8)
transformers 4.33.3
momentfm    0.1.4
flwr        1.41.0
gpu         NVIDIA GeForce RTX 5060 Ti, sm_120, 15.9 GiB, matmul ok=True
```

`pytest` 在主機一和 CI 都是 4 passed。3 個警告都是套件自己的棄用提醒（typer 對 click、transformers 對 torch），不影響使用。

| 項目 | 值 |
|---|---|
| 主機一環境位置 | WSL 裡的 `~/can-fl/.venv`（7.0 GB），uv 快取 `~/.cache/uv`（3.8 GB） |
| Python | 3.11.17，由 uv 下載管理，不動系統的 3.12 |
| 版本選擇的理由 | 見決策 D14 |
| CI | `.github/workflows/ci.yml`，每次 push 都跑；用 CPU 版 torch |

## 做了什麼

1. **建 uv 專案**：`pyproject.toml`、`uv.lock`、`src/canfl/`（套件本體）、`tests/`。
2. **主要套件**：`momentfm` 0.1.4、Flower 1.41、numpy 1.26、pandas、scikit-learn、PyYAML；開發用 pytest、ruff。
3. **torch 兩種版本**，寫成 dependency group：
   - `cu128`（預設）：主機一用，從 PyTorch 的 cu128 索引下載。
   - `cpu`：CI 和之後的車端用，從 cpu 索引下載。
4. **環境檢查** `src/canfl/envcheck.py`：
   - 印出各套件版本。
   - 試載入 MOMENT 和 Flower（不下載權重）。
   - 有 GPU 時做一次矩陣乘法，對照 CPU 的結果。
   - 加 `--require-gpu` 時，沒有 GPU 就回傳失敗。
5. **測試** `tests/test_env.py`：
   - 套件載得進來。
   - numpy 是 1.x。
   - torch 來自 PyTorch 的索引。
   - envcheck 回傳成功。
6. **CI** `.github/workflows/ci.yml`：ubuntu-24.04，依序執行 `uv sync`、`ruff check`、`ruff format --check`、`pytest`。
7. **主機一拿程式**：在 WSL 產生一把 deploy key，在 GitHub 設成這個 repo 的唯讀金鑰（標題 `fl-cloud WSL (read-only)`），把 repo clone 到 `~/can-fl`。核對過 github.com 的主機金鑰指紋。
8. **長時間工作** `scripts/host1_job.sh`：從筆電在主機一的 WSL 裡跑安裝和訓練，SSH 登出後會繼續跑（原因見下方問題 3、決策 D15）。

主機一第一次安裝：101 個套件、約 3.4 GB，下載 44 分鐘。之後套件都在快取裡，重建 `.venv` 只要幾秒。

## 遇到的問題

### 1. `uv run` 偷偷把 torch 換掉（已修正）

**現象**：一開始把 cpu／cu128 寫成 extra，主機一用 `uv sync --extra cu128` 安裝。但接著執行 `uv run` 時，uv 會照「沒有選 extra」的組合重新同步環境，把 torch 換成 PyPI 的 `2.11.0`（CUDA 13.0 版），還多下載了約 2.4 GB。CI 也一樣：先裝好 CPU 版，跑 `uv run ruff` 時又下載了整套 CUDA 套件。測試照樣通過，所以一開始沒發現。

**修正**：

- 改成 dependency group，並把 `cu128` 設成預設 group。這樣在主機一直接 `uv sync`、`uv run`，用的都是同一版 torch。
- CI 用 `--no-group cu128 --group cpu` 安裝，再設 `UV_NO_SYNC=1`，讓 `uv run` 不重新同步。
- 加了一個測試：torch 的版本號必須帶 `+cpu` 或 `+cu128`。以後再被換成 PyPI 版，測試就會失敗。

CI 從 1.5 分鐘縮到 34 秒。

### 2. 換回 cu128 後少了 `libcudnn.so.9`（已修正）

CUDA 12 和 13 的 cuDNN 套件（`nvidia-cudnn-cu12`、`nvidia-cudnn-cu13`）把檔案裝在同一個路徑。uv 移除 13 版時，把 12 版的檔案一起刪了。

修正方式是刪掉 `.venv` 重建（`rm -rf .venv && uv sync --frozen`）：套件都在快取裡，幾秒就裝好。**以後只要 torch 換過版本，就直接重建 `.venv`，不要就地更新。**

### 3. SSH 登出後 WSL 會關掉

在 SSH 裡開 tmux 跑安裝，登出後 WSL 閒置關閉，工作跟著被砍。

改用 `scripts/host1_job.sh`：它用 WMI 在主機一的 Windows 上開一個不屬於 SSH 連線的 `wsl.exe`，工作跑完才結束。實測登出後工作繼續跑。

主機一 Windows 端的輸出原本是 Big5，中文會變亂碼，腳本裡改成 UTF-8。

### 4. 其他

- **CI 第一次失敗**：`astral-sh/setup-uv@v10` 找不到。setup-uv 從 v8 起不再提供只寫主版本的標籤，改成寫完整版本 `@v10.3.0`。
- **lock 拉到 torch 2.14**：一開始在沒選版本的組合裡，momentfm 允許任何 torch 2.x，所以拉到了 2.14.1。加上 `constraint-dependencies = ["torch==2.11.*"]` 統一版本。

## 網路實測（主機一，2026-10-21）

比 S1 擔心的好，只有 GitHub 慢：

| 來源 | 速度 |
|---|---|
| PyPI | 單一連線約 0.7 MB/s；uv 同時下載多個檔案，合計 4–7 MB/s |
| download.pytorch.org | 約 4.7 MB/s |
| Hugging Face | 約 2.3 MB/s |
| GitHub 發布檔 | 64–490 KB/s，大檔仍要從筆電轉送 |

## 之後要注意

- 主機一的環境只用 `uv sync --frozen` 裝，不要在主機一執行 `uv add` 或 `uv lock`。相依套件在筆電改，提交 `uv.lock` 後再到主機一拉下來。
- 長時間工作一律用 `scripts/host1_job.sh start <名稱> '<指令>'`，用 `status` 看進度。
- uv 快取裡還留著 CUDA 13 的套件（約 2.4 GB）。空間不夠時可以清，現在不用管。
