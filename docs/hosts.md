# 實驗室主機

三台都透過 Tailscale 連線，帳號都是 `tim`（使用者自己的帳號），筆電用金鑰登入。在筆電的 `~/.ssh/config` 設好別名後，直接 `ssh fl-cloud`、`ssh fl-fleet`、`ssh fl-carla`。sudo 密碼（向使用者索取），不寫進任何檔案。

```
Host fl-cloud
  HostName 100.105.44.35
  User tim
Host fl-fleet
  HostName 100.108.112.32
  User tim
Host fl-carla
  HostName 100.104.68.77
  User tim
```

## 規格與用途

| 別名 | 主機名稱 | 系統 | CPU / 記憶體 | GPU | 用途 |
|---|---|---|---|---|---|
| fl-cloud（主機一） | DESKTOP-NH25F9D | Windows 11 25H2＋WSL2 Ubuntu 24.04 | Core Ultra 7 265K（20 核）/ 31 GB | RTX 5060 Ti 16 GB | 雲端：老師、協調器、聚合器、模型倉庫；POC 全在這台 |
| fl-fleet（主機二） | wmnet-RTX-4060Ti | Ubuntu 22.04 | i5-14400（16 執行緒）/ 31 GB | 3 × RTX 4060 Ti | 模擬車隊（K8s，Pod 只用 CPU） |
| fl-carla（主機三） | tim-System-Product-Name | Ubuntu 20.04 | i5-13400 / 15 GB | RTX 2080 SUPER 8 GB | CARLA 產生 CAN 資料（第三階段） |

## 目前狀態

- **主機一**：使用者的日常桌機，重開機前要先問使用者。C 槽約 1.5 TB 可用。
  - 2026-10-21 裝好 WSL2：發行版 `Ubuntu-24.04`（預設），使用者 `tim`（sudo 免密碼），systemd 已開，20 核、15 GB 記憶體，看得到 5060 Ti。細節見 `steps/S01-wsl.md`。
  - 從筆電執行 WSL 裡的指令：`ssh fl-cloud "wsl -d Ubuntu-24.04 -- bash -lc '<指令>'"`；指令複雜時先 base64 編碼。
  - WSL 裡：程式在 `~/can-fl`（唯讀 deploy key 從 GitHub 拉），資料在 `~/data/can-fl`，長時間工作的輸出在 `~/logs/`。uv 0.13.4 在 `~/.local/bin`。
  - 長時間工作（安裝、訓練）用 `scripts/host1_job.sh start|status|stop`，SSH 登出後會繼續跑（D15）。
  - GPU：桌面平常占約 1.5 GB 顯存。顯存不夠時 WSL 不會報錯，而是借系統記憶體，會拖慢整台桌機，工作的顯存峰值控制在約 10 GB 以內（D19）。
- **主機二**（2026-10-20 查看）：
  - `nvidia-smi` 報 Driver/library version mismatch（核心模組 580.173、函式庫 580.178，10/11 自動升級後沒重開機），要重開機才能用 GPU。
  - 根目錄已用 91%（約 43 GB 可用），裝 K8s 和映像前要清空間。
  - K3s v1.36.2 單節點（7/25 由 tim 安裝），上面有 feddronelab 的工作，多數已結束，`feddronelab-dashboard-staging` 還在跑。
  - Docker 有 `registry`、`opsim` 兩個容器在跑。
  - tim 在 sudo 群組，但需要密碼。另一個帳號 wmnet 從 9/1 起登入在桌面。
- **主機三**（2026-10-20 查看）：已裝 CARLA 0.9.16（`~/carla-venv`）、openpilot；家目錄有 `AIoTtalk_plus.zip`。約 673 GB 可用。

## 筆電上的資料副本

- 2026-10-22（S7 完成後）把主機一的 `~/data/can-fl/` 整份複製到筆電的 `C:\Users\asd45\data\can-fl\`，也就是程式預設的 `~/data/can-fl`，共 1.3 GB。主機一的 `~/logs/` 放在裡面的 `logs-host1/`。
- 主機一的資料不動，實驗照樣在主機一跑。
- 第一次是手動整份複製：在主機一的 WSL 裡用 `tar` 加 `xz -T0` 打包到 `C:\Users\tim\can-fl-transfer\`，從筆電 `scp` 取回（385 MB），解開後用每個檔案的 sha256 清單逐檔驗證，32 個檔案都相符。
- 之後每一步做完，在筆電跑 `scripts/sync_laptop.sh`（D21）：
  1. 主機一算每個檔案的檢查碼，跟筆電上的比對。
  2. 只把有變動的檔案打包到同一個暫存資料夾，`scp` 回來解開，逐檔驗證。
  3. 刪掉主機一的暫存資料夾。主機一已經刪掉的檔案，筆電不會跟著刪，只列出來。
  4. 把 `outputs/*.json` 複製到 repo 的 `results/`，再跟那一步的紀錄一起提交。
- 沒有變動時約 20 秒，大部分時間花在兩邊算檢查碼。

## 網路注意

2026-10-21 在主機一實測：

- 慢：GitHub 下載只有 64–490 KB/s，Ubuntu 官方伺服器約 330 KB/s（主機三也一樣）。這類大檔案先在筆電下載，再用 `scp` 經 Tailscale 傳過去（約 0.85 MB/s）。Windows 端的 scp 路徑寫成 `fl-cloud:/C:/Users/tim/...`。
- 主機一 → 筆電：2026-10-22 用 `scp` 取回 385 MB 花了 60 秒，約 6.4 MB/s，比上面筆電 → 主機一的 0.85 MB/s 快很多。
- 正常：PyPI（uv 同時下載多個檔案，合計 4–7 MB/s）、download.pytorch.org（約 4.7 MB/s）、Hugging Face（2.3–9 MB/s）、Dropbox（約 4.4 MB/s）。直接在主機一下載。

## 外部服務

| 服務 | 位址 | 說明 |
|---|---|---|
| 實驗室 IoTtalk | 140.114.77.93:9999 | 控制、狀態、警報用（D04） |
| 同學的 OFL 伺服器 | 140.114.77.72:3002 | 無人機聯邦學習，跟本論文的關係待定 |
