# Git 分支和 tag

2026-11-16 整理（D44）。GitHub 私人 repo `ting0525/can-fl`。

## 現在用的

| 分支 | 內容 |
|---|---|
| `2.2-teacher` | 現在的工作分支：ROAD 上的老師（2.2-9 到 2.2-13）。11/16 拿掉了 POC 和 Car-Hacking（D44）。還沒合回 `main` |
| `main` | 合到 11/07 為止（POC、D32–D34 的規劃）。**`main` 裡還有 POC 和 Car-Hacking 的檔案**，等 `2.2-teacher` 合回去時才會跟著拿掉；要不要合由使用者決定 |

## 舊的（GitHub 上還在，不再更新）

都已經合進 `main`，內容在 `main` 和 tag `archive/poc-car-hacking` 都找得到。筆電上同名的分支 11/16 刪了，GitHub 上的保留（使用者決定）。

| 分支 | 最後一次提交 | 內容 |
|---|---|---|
| `s02-env` | 10/21 | POC S2：環境（uv、CI）、主機網路 |
| `s03-dataset` | 10/21 | POC S3：下載 Car-Hacking、來源和格式 |
| `s04-preprocess` | 10/21 | POC S4：Car-Hacking 前處理（每 10 ms 的訊息數） |
| `s05-split` | 10/21 | POC S5：切分（D18） |
| `s06-moment` | 10/22 | POC S6：MOMENT 的速度和顯存 |
| `s07-probe` | 10/22 | POC S7：MOMENT 線性探測 |
| `s07-report` | 10/22 | POC S7 的報告頁 |
| `s07b-teacher` | 10/22 | POC S7b：老師的其他訓練方式 T0–T9 |
| `laptop-data`、`laptop-sync` | 10/22 | 主機一的資料同步到筆電（D21） |
| `s08-student` | 10/22 | POC S8：LSTM 學生 |
| `s11-pack` | 10/23 | POC S11：知識包 |
| `s12-distill` | 10/23 | POC S12：蒸餾 |
| `s12b-augment` | 10/23 | POC S12b：擾動窗口 |
| `show`、`demo`、`show-best` | 10/23–10/26 | POC 的展示指令（`canfl.show`、`canfl.demo`） |
| `agents-md`、`codex-new-session` | 10/24–11/04 | 給 Codex 的交接說明 |
| `plan-tools`、`plan-6parts` | 11/04 | 論文規劃（Markplane、6 個 Part） |

筆電上另外有一個沒推上 GitHub 的 `plan-d32`（D32–D34 的規劃），已經合進 `main`，11/16 一起刪了。

## Tag

| tag | 指到 | 用途 |
|---|---|---|
| `archive/poc-car-hacking` | `7fc39cc`（`2.2-teacher`，11/16 拿掉之前的最後一版） | 找回被拿掉的 POC 和 Car-Hacking 檔案 |

找回的方法（筆電 Git Bash，repo 資料夾）：

```bash
git show archive/poc-car-hacking:docs/steps/S07-probe.md          # 只看內容
git checkout archive/poc-car-hacking -- src/canfl/teacher/poc_frames.py   # 拿回工作目錄
git ls-tree -r --name-only archive/poc-car-hacking | less          # 列出當時所有檔案
```
