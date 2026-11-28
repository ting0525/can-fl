# can-fl

車用 CAN 入侵偵測的聯邦學習平台（碩士論文）。

雲端的預訓練語言模型 ModernBERT 當老師：把 CAN 報文寫成文字（ID＋位元組＋同 ID 間隔），只在正常流量上做遮蓋填空，填不回去的程度當異常分數（D32、D34）。老師的分數做成知識包送到車上，教車端的小模型學生；各車本地訓練、FedAvg 聚合，原始 CAN 資料不出車。完整規劃在 `docs/proposal.md`、`docs/implementation-plan.md`。

**目前在收尾 2.2 Teacher**。預設分支 `main` 收錄 ROAD v2 的現行程式與結果。新接手的 agent 請從 [專案進度](docs/project-status.md) 開始，再依需要查看 [實驗數據](results/README.md)、[文獻數據](results/literature/README.md) 與 [Teacher 階段交接](docs/teacher-handoff.md)。

> 舊 POC（MOMENT、LSTM 與早期蒸餾）、Car-Hacking 和停用的 Markplane 已存入 [封存版本](https://github.com/ting0525/can-fl/tree/7fc39ccd7a6a8127eb5383ecfe3c96c54e355c56)。復原方式見[分支與 tag](docs/branches.md)。

## 目錄

| 路徑 | 內容 |
|---|---|
| `src/canfl/teacher/` | 老師：讀 ROAD 和切分（`road.py`、`dataset.py`）、報文寫成文字（`text.py`）、模型和訓練（`mlm.py`）、各階段指令（`run.py`）、整段錄製評估（`capture.py`） |
| `src/canfl/` | 共用的指標（`metrics.py`）和三個簡單基準（`baselines.py`） |
| `tests/` | 單元測試，CI 會跑 |
| `scripts/` | 在主機上跑實驗（`teacher_road*.sh`）、抓結果、整理表格、主機工具 |
| `results/` | 實驗結果檔（JSON、Markdown），說明在 `results/README.md` |
| `docs/` | 決策紀錄、每一步的紀錄、程式導讀、主機資訊、文獻調查、規劃 |

## 不進 git 的東西

原始資料、frames 快取、模型權重、每個窗口的分數（`scores.npz`）、知識包都很大，放在各主機的 `~/data/can-fl/`，筆電有一份副本在 `C:\Users\asd45\data\can-fl\`。實驗結果的 JSON 很小，會進 git，放在 `results/`（D21）。

## 文件

| 文件 | 內容 |
|---|---|
| [決策紀錄](docs/decisions.md) | 定了什麼、為什麼（D00–D45） |
| [每一步的紀錄](docs/steps/) | 2.2-9 ROAD 老師、2.2-10 對照、2.2-11 文獻規則、2.2-13 新切分 v2、2.2-14 篩選實驗、2.2-15 跟 Moriano 2026 對齊、2.2-16 新設定補種子 |
| [程式導讀](docs/code-walkthrough.md) | 老師的程式一個函式一個函式講 |
| [說法與證據](docs/claims/) | 論文要寫的每個說法：結論、核對過的證據（標核對程度）、我們的數據、建議寫法 |
| [Teacher 階段交接](docs/teacher-handoff.md) | 1.5 與 3 epochs 結果、重現指令及知識包交接 |
| [指導教授角色審查（11/16）](docs/advisor-review-2026-11-16.md) | 前處理、訓練有沒有問題，怎麼提升（有論文依據的 6 項、6 GPU 小時的順序） |
| [實驗室主機](docs/hosts.md) | 規格、用途、連線方式、主機二的使用規則 |
| [分支和 tag](docs/branches.md) | 哪些分支在用、哪些是舊的；怎麼找回拿掉的檔案 |
| [提案](docs/proposal.md)、[規劃與進度](docs/implementation-plan.md) | 研究問題、模組、步驟（看板的文字版，代理不改） |
| [資料集調查](docs/dataset-survey.md)、文獻調查 `docs/lit-survey-*.md` | 為什麼用 ROAD、其他論文的做法和成績 |

論文本文寫在 Overleaf；簡報、影片、報告的整理區在 `C:\Users\asd45\thesis\論文文件\`。

## 環境

用 [uv](https://docs.astral.sh/uv/) 管理，Python 3.11，版本鎖在 `uv.lock`（原因見 D14）。只支援 Linux x86_64（主機的 WSL、Ubuntu）。

有 NVIDIA GPU：預設裝 CUDA 12.8 版的 torch 和 transformers（`teacher` 組，D35）。

```bash
uv sync --frozen
uv run pytest -q
```

沒有 GPU（CI）：改用 CPU 版的 torch。`uv run` 每次都會照預設把環境同步回 cu128，所以要加 `UV_NO_SYNC=1`。

```bash
uv sync --frozen --no-group cu128 --group cpu
UV_NO_SYNC=1 uv run pytest -q
```

筆電（Windows）不能 `uv sync`。lint 用 `uvx ruff@0.14 check .`、`uvx ruff@0.14 format --check .`；只用 numpy 的測試可以跑：

```bash
PYTHONPATH=src uvx --python 3.11 --with numpy --with pytest pytest -q tests/test_teacher_text.py tests/test_teacher_road.py tests/test_teacher_capture.py
```

在筆電改了相依套件後執行 `uv lock`，把 `uv.lock` 一起提交。

## 資料

ROAD（Verma 等 2024，Zenodo 10462796，CC BY 4.0）的 `road/ambient`、`road/attacks` 放在主機的 `~/data/can-fl/raw/road/`。怎麼下載、怎麼核對、怎麼標注入報文，見 `docs/steps/2.2-9-road-teacher.md` 的「資料」。

## 老師

實驗在主機二跑（D39；共用機器，規則見 `docs/hosts.md`）。在筆電的 repo 資料夾（Git Bash）：

```bash
bash scripts/host2_sync.sh                                         # 把筆電的程式複製到主機二 ~/can-fl
scripts/host2_job.sh gpus                                          # 看哪張卡沒人用
scripts/host2_job.sh start v2-s0 'bash scripts/teacher_road_v2.sh 0'   # 挑一張閒置的卡跑，輸出在主機二 ~/logs/v2-s0.log
scripts/host2_job.sh status v2-s0
```

`run.py` 的各階段（在主機的 `~/can-fl`）：

```bash
uv run python -m canfl.teacher.run prep --split v2            # 切塊、做窗口，印出各組窗口數
uv run python -m canfl.teacher.run train --name <名稱> --split v2 --train-source ambient …
uv run python -m canfl.teacher.run score --name <名稱>        # 驗證組定門檻、測試組評估
uv run python -m canfl.teacher.run capture --name <名稱>      # 整段攻擊錄製逐條打分（文獻規則用）
```

`--split` 預設 v1（舊腳本重跑照舊），v2 要明寫。完整的設定見 `scripts/teacher_road_v2.sh`。

抓結果回筆電、整理成表：`scripts/teacher_road_v2_summary.py` 開頭有抓檔和執行的指令；其他整理和檢查的腳本（`teacher_road_v2_*.py`、`teacher_road_lit_eval.py`）也都在開頭寫了用法。
