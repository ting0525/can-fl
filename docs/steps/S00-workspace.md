# S0 建工作區、repo、文件骨架

日期：2026-10-20

## 做了什麼

- 建立工作區 `C:\Users\asd45\thesis\can-fl`（筆電），`git init`，主分支 `main`。
- 文件骨架：`README.md`、`docs/poc-plan.md`（步驟表）、`docs/decisions.md`（D00–D13）、`docs/hosts.md`、`docs/architecture.md`。
- 架構圖從桌面搬到 `docs/figures/platform-architecture.drawio.png`；產生它的腳本從暫存區搬到 `docs/figures/build_platform_arch.py`。確認搬過來的腳本產生的圖檔跟原本一模一樣。
- `.gitignore` 排除資料、模型權重、draw.io 中間檔。
- 筆電用 winget 裝了 GitHub CLI（`gh` 2.102.0，使用者範圍）。

## 順便查到的

- 三台主機都還沒有 Car-Hacking 資料集（S3 要下載）。
- 主機一還沒裝 WSL（S1）。
- 主機二的 K3s 是 7/25 由 tim 裝的，上面有 feddronelab 的工作，`feddronelab-dashboard-staging` 還在跑；Docker 有 `registry`、`opsim` 兩個容器。換 K8s 前要先盤點（K1）。

## 推上 GitHub（2026-10-21）

- 使用者在瀏覽器核准 `gh` 登入（帳號 ting0525，git 走 SSH）。
- 建立私人 repo https://github.com/ting0525/can-fl ，`main` 已推上去並追蹤 `origin/main`。
- 加了 `.gitattributes` 統一 LF 換行。筆電的 Git 預設會把換行轉成 CRLF，腳本到 Linux 主機上會壞掉。

S0 完成。
