# 實驗結果檔

主機上的結果抓回筆電後放這裡（D21）。模型權重、每個窗口的分數（`scores.npz`）、整段打分的逐條分數不進 git，留在主機和筆電的 `~/data/can-fl/teacher-road/`。說明和表格在 `docs/steps/` 各步的紀錄。

| 資料夾 | 步驟 | 內容 |
|---|---|---|
| `teacher-road/` | 2.2-9、2.2-10 | ROAD 老師，舊切分 v1（D37）：每次訓練的 `config.json`、`train.json`、`metrics.json`；`summary.md` 是整理好的表（`scripts/teacher_summary.py`）；`baselines.json` 三個簡單基準；`knowledge/` 知識包的說明檔 |
| `teacher-road-lit/` | 2.2-11 | v1 的老師照三篇論文的規則重算（Moriano 2026、Koltai 2026、Blevins 2021；`scripts/teacher_road_lit_eval.py`） |
| `teacher-road-v2/` | 2.2-13 | 新切分 v2（D42）的老師：`v2-amb-seg4-s*`（台架＋上路，主要）、`v2-dyno-seg4-s*`（只用台架，對照）；`summary.md` 主表；`allfiles-*.json` 29 個攻擊錄製整段打分；`fpr-src.json` 誤報按來源；`purge.json` 邊界窗口；`split-stats.json` 切分統計；`baselines-v2-ambient.json` 簡單基準 |
| `teacher-road-lit-v2/` | 2.2-13 | v2 的老師照三篇論文的規則重算 |

D44（11/16）拿掉了 POC 的結果（`s06`–`s12b`）和 Car-Hacking 老師的結果（`teacher/`）；在 tag `archive/poc-car-hacking` 找得到（`docs/branches.md`）。
