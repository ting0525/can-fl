# 實驗結果檔

主機上的結果抓回筆電後放這裡（D21）。模型權重、每個窗口的分數（`scores.npz`）、整段打分的逐條分數不進 git，留在主機和筆電的 `~/data/can-fl/teacher-road/`。說明和表格在 `docs/steps/` 各步的紀錄。

| 資料夾 | 步驟 | 內容 |
|---|---|---|
| `teacher-road/` | 2.2-9、2.2-10 | ROAD 老師，舊切分 v1（D37）：每次訓練的 `config.json`、`train.json`、`metrics.json`；`summary.md` 是整理好的表（`scripts/teacher_summary.py`）；`baselines.json` 三個簡單基準；`knowledge/` 知識包的說明檔 |
| `teacher-road-lit/` | 2.2-11 | v1 的老師照三篇論文的規則重算（Moriano 2026、Koltai 2026、Blevins 2021；`scripts/teacher_road_lit_eval.py`） |
| `teacher-road-v2/` | 2.2-13 | 新切分 v2（D42）的老師：`v2-amb-seg4-s*`（台架＋上路，主要）、`v2-dyno-seg4-s*`（只用台架，對照）；`summary.md` 主表；`allfiles-*.json` 29 個攻擊錄製整段打分；`fpr-src.json` 誤報按來源；`purge.json` 邊界窗口；`split-stats.json` 切分統計；`baselines-v2-ambient.json` 簡單基準；`v2-hwy-seg4-s*`：只用 highway_long 訓練（2.2-15，對齊 Moriano 2026） |
| `teacher-road-lit-v2/` | 2.2-13 | v2 的老師照三篇論文的規則重算 |
| `teacher-road-screen/` | 2.2-14、2.2-16 | 篩選實驗：`dev.md` 開發集、`fold-nll.md` 錄製隔離、`final.md` 凍結後的測試集、`basic-metrics.md` Jiao 的四個指標加 AUROC、AP、平衡準確率、MCC；`seeds.md` 2.2-16 新設定 3 種子對基線（原本 3 個、分層選 checkpoint 重訓 3 個） |
| [2026-11-27 的 3 epochs 對照](teacher-road-screen/ep3-20261127.md) | Teacher 收尾 | 同一個 ROAD v2 測試集的 1.5／3 epochs、seed 0 比較，含 12 類 AUROC 及主機匯出的設定、訓練紀錄和原始結果 |
| `moriano-rerun/` | 2.2-15 | 跟 Moriano 2026 對齊：`compare.md` 驗收表（重現他們的表 2、評分規則逐窗口驗證、只用 highway_long 的老師、TTW），`compare.json` 全部數字（`scripts/moriano_compare.py`） |

D44（11/16）拿掉了 POC 的結果（`s06`–`s12b`）和 Car-Hacking 老師的結果（`teacher/`）；在 tag `archive/poc-car-hacking` 找得到（`docs/branches.md`）。
