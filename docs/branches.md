# Git 分支和 tag

2026-11-28 更新。GitHub 私人 repo `ting0525/can-fl`。

## 現在用的

| 分支 | 內容 |
|---|---|
| `main` | 預設分支，收錄 ROAD Teacher 成果、實驗與文獻數據。最新狀態見 [專案進度](project-status.md)。 |
| `2.2-teacher` | ROAD Teacher 的歷史開發分支，成果已合入 `main`。 |

## 舊的（GitHub 上還在，不再更新）

2026-11-28 已核對下表 **21 個遠端舊分支**的最新提交，都能從 `main` 的歷史與 `archive/poc-car-hacking` 找到，且當時沒有開放中的 PR 使用它們。這 21 個分支可列入清理。Teacher 開發分支 `2.2-teacher` 的提交由 `main` 保留，也可移除分支名稱。實際清理前應再核對有無新增提交或 PR。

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
| `archive/poc-car-hacking` | `7fc39cc`（D44 前的封存快照） | 查閱 POC、Car-Hacking 結果、Markplane 與舊儀表板腳本 |

找回的方法（筆電 Git Bash，repo 資料夾）：

```bash
git show archive/poc-car-hacking:docs/steps/S07-probe.md          # 只看內容
git checkout archive/poc-car-hacking -- src/canfl/teacher/poc_frames.py   # 拿回工作目錄
git ls-tree -r --name-only archive/poc-car-hacking | less          # 列出當時所有檔案
```
