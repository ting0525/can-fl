# S1 主機一裝 WSL2

日期：2026-10-21　狀態：完成

## 結果

在 WSL 裡執行 `nvidia-smi` 看得到 `NVIDIA GeForce RTX 5060 Ti, 610.88, 16311 MiB`，達到完成條件。

| 項目 | 值 |
|---|---|
| WSL | 3.0.3.0，核心 6.18.54.1 |
| 發行版 | Ubuntu 24.04.5 LTS，名稱 `Ubuntu-24.04`，WSL2，設為預設 |
| 位置 | `C:\Users\tim\wsl\Ubuntu-24.04` |
| 使用者 | `tim`（UID 1000），預設登入；sudo 免密碼 |
| systemd | 已開啟（PID 1 是 systemd） |
| 資源 | 20 核、記憶體 15 GB（WSL 預設給一半）、虛擬磁碟 1 TB（955 GB 可用） |
| Python | 3.12.3（系統內建） |

## 做法

重開機前：

1. 確認可以裝：Windows 11 25H2（組建 26200），SSH 連線有管理員權限，Hypervisor 已在執行（虛擬化有開）。
2. 用 `Enable-WindowsOptionalFeature` 開啟 `Microsoft-Windows-Subsystem-Linux` 和 `VirtualMachinePlatform`。
3. 裝 WSL 3.0.3.0（微軟 GitHub 發布的 `wsl.3.0.3.0.x64.msi`，SHA256 `ae977286…f211` 核對無誤）。
4. 先把 Ubuntu 24.04.5 的 WSL 映像（`ubuntu-24.04.5-wsl-amd64.wsl`，SHA256 `bb415d82…039e` 核對無誤）放到主機一。

使用者自己重開機後：

5. `wsl --import Ubuntu-24.04 C:\Users\tim\wsl\Ubuntu-24.04 <映像檔> --version 2`，再 `wsl --set-default Ubuntu-24.04`。
6. 以 root 建立使用者 `tim`（sudo 群組），`/etc/sudoers.d/90-tim` 設免密碼，`/etc/wsl.conf` 加上 `[user] default=tim`（映像原本就有 `[boot] systemd=true`）。
7. 重啟發行版後確認預設使用者、systemd、sudo、GPU。
8. 刪掉主機一和筆電上的安裝檔。

sudo 設免密碼的理由：能在 Windows 上執行 `wsl -u root` 的人本來就有 root 權限，WSL 裡的 sudo 密碼擋不住什麼，只會讓 SSH 自動化卡住。

## 遇到的問題

- `wsl --install` 在 SSH 連線裡只印出「尚未安裝」就結束，改用上面的手動方式。
- 實驗室網路從 GitHub 下載只有約 64 KB/s（主機一、主機三都一樣），連 Ubuntu 官方伺服器約 330 KB/s。改在筆電下載（2–6 MB/s），再用 `scp` 經 Tailscale 傳到主機一（約 0.85 MB/s）。**S2、S3 下載大檔案時要注意。**
- PowerShell 5.1 的 `Invoke-WebRequest` 下載大檔非常慢，改用 Windows 內建的 `curl.exe`。
- 重開機後頭一兩分鐘 Tailscale 已通但 SSH 會逾時，稍等就好。
- 從 SSH 傳指令進 WSL 時，引號要經過 bash → PowerShell → wsl → bash 好幾層，容易壞。改成把指令 base64 編碼後在 WSL 裡解開執行。

## 之後要注意

- WSL 只分到 15 GB 記憶體。MOMENT 訓練如果不夠，可以在 `C:\Users\tim\.wslconfig` 調高，但會壓縮桌機其他程式能用的記憶體，要先跟使用者確認。
- WSL 在沒有程式執行時會自動關閉。之後跑長時間的訓練，要用 tmux 或 systemd 讓它在 SSH 斷線後繼續跑（S2 決定做法）。
