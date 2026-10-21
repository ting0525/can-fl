# S1 主機一裝 WSL2

日期：2026-10-21（進行中）

## 已完成（不需要重開機的部分）

- 確認可以裝：Windows 11 25H2（組建 26200），SSH 連線有管理員權限，Hypervisor 已在執行（虛擬化有開）。
- 用 `Enable-WindowsOptionalFeature` 開啟 `Microsoft-Windows-Subsystem-Linux` 和 `VirtualMachinePlatform`。
- 裝好 WSL 3.0.3.0（微軟 GitHub 發布的 `wsl.3.0.3.0.x64.msi`，SHA256 `ae977286…f211` 核對無誤）。
- Ubuntu 24.04.5 的 WSL 映像（`ubuntu-24.04.5-wsl-amd64.wsl`，SHA256 `bb415d82…039e` 核對無誤）已放在主機一的 `%TEMP%`，等重開機後安裝。

## 遇到的問題

- `wsl --install` 在 SSH 連線裡只會印出「尚未安裝」就結束，改用上面的手動方式。
- 實驗室網路從 GitHub 下載只有約 64 KB/s（主機一、主機三都一樣），連 Ubuntu 官方伺服器約 330 KB/s。改在筆電下載（約 2–6 MB/s），再用 `scp` 經 Tailscale 傳到主機一（約 0.85 MB/s）。之後 S2、S3 要下載大檔案時要注意這點。
- PowerShell 5.1 的 `Invoke-WebRequest` 下載大檔非常慢，改用 Windows 內建的 `curl.exe`。

## 重開機後要做

1. `wsl --import Ubuntu-24.04 C:\Users\tim\wsl\Ubuntu-24.04 <映像檔>`，放在固定位置。
2. 建立 Linux 使用者 `tim`（sudo 群組），在 `/etc/wsl.conf` 設為預設使用者並開啟 systemd。
3. 在 WSL 裡執行 `nvidia-smi`，確認看得到 RTX 5060 Ti。
4. 刪掉映像檔。

完成條件：在 WSL 裡 `nvidia-smi` 看得到 5060 Ti。
