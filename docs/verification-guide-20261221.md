# 給驗證 AI 的閱讀與檢查指南（2026-12-21）

這份是交給另一個 AI 的入口：先理解整個專案和 12/19～20 的重跑實驗，再**檢驗數字和程式的正確性**，最後檢查報告草稿。路徑都是筆電上的完整路徑。

## 0. 你的任務和規則

| 項目 | 內容 |
|---|---|
| 任務 1 | 讀懂專案：雲端 ModernBERT 老師 → 知識包 → 車上小 Transformer 學生；車上沒有攻擊標籤；之後做聯邦學習 |
| 任務 2 | **數字**：文件寫的數字，跟結果檔（JSON、npz）重算的一不一致 |
| 任務 3 | **程式**：程式做的事，跟文件說的做法一不一致；有沒有資料外洩、標籤用錯、指標算錯 |
| 任務 4 | **報告草稿**：`模型定案審查報告\main.tex` 的數字和說法對不對（第 7 節列了已知錯誤） |
| 規則 | 只讀和重算，**不改任何檔案**，發現問題寫成報告交給使用者決定。不提交、不推送。不在主機上開 GPU 工作 |
| 規則 | `docs\plan.html`、`docs\implementation-plan.md` 不能改 |
| 規則 | ROAD 原始資料只限學術使用，**不能上傳或轉給別人**；標［學校授權］的論文同樣 |
| 回報 | 繁體中文、表格；每一項附「檔案:行號」和你怎麼核對的（重算／讀程式／只看文件）。第 8 節有格式 |

## 1. 位置

| 東西 | 路徑 | 備註 |
|---|---|---|
| repo（正本，進 git） | `C:\Users\asd45\Desktop\can-fl\` | GitHub `main`。`AGENTS.md`、`docs\project-status.md` 各有一行還沒推上去 |
| 論文文件（副本和報告，不進 git） | `C:\Users\asd45\Desktop\thesis\論文文件\` | 只在筆電；主機一看不到 |
| 筆電資料和分數 | `C:\Users\asd45\data\can-fl\` | 不進 git |
| ROAD 原始資料 | `C:\Users\asd45\data\can-fl\raw\road\` | 只限學術使用；sha256 在 `raw\SOURCE.txt` |
| 老師分數（`*.npz`） | `C:\Users\asd45\data\can-fl\teacher-road\runs\<老師名稱>\` | 2.2-21 的 30 個對照老師都在這裡；hash 清單在 `results\teacher-rerun-final-20261219\score-files-sha256.txt` |
| 學生分數 | 2.3-17 的分數只在主機二 `~/data/can-fl/student-road/runs/student-rerun-20261219/` | 筆電只有 JSON 結果，學生的數字用 JSON 核對 |
| 老師、學生權重 | 主機一、主機二（主機二在 `/data/tim/can-fl`） | 不用碰 |

## 2. 閱讀順序

### 第 1 層：專案全貌（約 600 行，先讀）

| # | 檔案 | 內容 |
|---|---|---|
| 1 | `C:\Users\asd45\Desktop\can-fl\AGENTS.md` | 專案一句話、合作規則、檔案地圖 |
| 2 | `C:\Users\asd45\Desktop\can-fl\docs\project-status.md` | 目前進度；跟其他文件衝突時以這份為準 |
| 3 | `C:\Users\asd45\Desktop\can-fl\docs\teacher-handoff.md` | 定案老師 `scr-data-ep3-s0-20261127` |
| 4 | `C:\Users\asd45\Desktop\can-fl\docs\student-handoff.md` | 定案學生 main-M＋`q_align_max` |
| 5 | `C:\Users\asd45\Desktop\can-fl\docs\student-status-20261218.md` | 學生的優缺點和建議說法（裡面有幾句說太滿，見第 7 節） |
| 6 | `C:\Users\asd45\Desktop\can-fl\results\README.md` | 結果資料夾 ↔ 步驟 |
| 7 | `C:\Users\asd45\Desktop\can-fl\docs\claims\README.md` | 論文說法、證據、狀態 |
| 8 | `C:\Users\asd45\Desktop\can-fl\README.md` | 環境、指令、資料位置 |

### 第 2 層：這次的重跑實驗（12/19～20）

| # | 檔案 | 內容 |
|---|---|---|
| 9 | `C:\Users\asd45\Desktop\can-fl\docs\steps\2.2-21-teacher-rerun-final.md` | 老師：事前登記、判定規則、執行紀錄、結論 |
| 10 | `C:\Users\asd45\Desktop\can-fl\results\teacher-rerun-final-20261219\README.md` | 老師結果表（由 `scripts\teacher_rerun_20261219_report.py` 產生） |
| 11 | `C:\Users\asd45\Desktop\can-fl\results\teacher-rerun-final-20261219\windows.json`、`captures.json` | 老師原始數字（由 `scripts\teacher_rerun_20261219_eval.py` 產生） |
| 12 | `C:\Users\asd45\Desktop\can-fl\results\teacher-rerun-final-20261219\runs\<老師>\config.json` | 每個對照老師的設定、commit、GPU |
| 13 | `C:\Users\asd45\Desktop\can-fl\docs\steps\2.3-17-student-rerun.md` | 學生：A 部分（舊模型換新合併）、B 部分（6 個變體）、判定規則、結論 |
| 14 | `C:\Users\asd45\Desktop\can-fl\results\student-rerun-20261219\README.md`、`summary.json`、`test-result.json`、`lock.json` | 學生結果 |
| 15 | `C:\Users\asd45\Desktop\thesis\論文文件\10-HTML報告\定案模型重做實驗（老師和學生，離線版）.html` | 給人看的白話版；產生程式在 `C:\Users\asd45\Desktop\thesis\論文文件\03-實驗報告\學生模型實驗報告-原始檔\rerun-final-src\build.py` |

### 第 3 層：定案前的關鍵實驗（每份前半是事前登記，後半是結果）

都在 `C:\Users\asd45\Desktop\can-fl\docs\steps\`。

| 步驟 | 檔案 | 主題 | 結果資料夾（`results\`） |
|---|---|---|---|
| 2.2-13 | `2.2-13-road-split-v2.md` | 資料切分 v2、簡單基準 | `teacher-road-v2\`、`teacher-road-lit-v2\` |
| 2.2-14 | `2.2-14-screening.md` | 篩選（1.5 對 3 epochs） | `teacher-road-screen\` |
| 2.2-15 | `2.2-15-moriano-alignment.md` | 照 Moriano 規則重算（論文 0.656、重跑 0.664） | `moriano-rerun\` |
| 2.2-16 | `2.2-16-scr-data-seeds.md` | 3 個種子 | `teacher-road-screen\` |
| 2.2-17 | `2.2-17-current-teacher-rerun.md` | 定案老師的 E1～E5 | `teacher-rerun-20261203\` |
| 2.2-18 | `2.2-18-recording-holdout.md` | 換行程的過擬合（B1 不通過） | `recording-holdout-20261204\` |
| 2.2-19 | `2.2-19-teacher-supplementary.md` | 打分算法、輸入、窗口長度、LSTM | `teacher-supp-20261206\` |
| 2.2-20 | `2.2-20-teacher-field-scoring.md` | 分欄位打分、冷卻液、老師定案 | `teacher-field-20261206\` |
| 2.3-11 | `2.3-11-student-fm-guided-preregistration.md` | 學生事前登記：5 項過擬合檢查、F／Z 計畫、變更紀錄（第 166 行起） | — |
| 2.3-12 | `2.3-12-student-fm-guided-centralized.md` | 集中式訓練、大小、排程、檢查 A～D、換錄製、事件 | `student-fm-guided-20261129\` |
| 2.3-13 | `2.3-13-student-synthetic-coolant.md` | 人工冷卻液 | `student-synthetic-coolant-20261218\` |
| 2.3-14 | `2.3-14-student-fm-centralized-test.md` | 第一次考測試集（舊合併） | `student-fm-test-20261218\` |
| 2.3-15 | `2.3-15-student-fusion-qalign.md` | 改用新合併 `q_align_max` | `student-fusion-qalign-20261218\` |
| 2.3-16 | `2.3-16-student-host1-cpu-time.md` | CPU 推論時間、學生定案 | `student-cpu-time-20261218\` |

### 第 4 層：背景（需要時查）

| 檔案 | 內容 |
|---|---|
| `C:\Users\asd45\Desktop\can-fl\docs\decisions.md` | 決策 D00～D45（591 行）。常用：D01 平台優先、D32 老師／學生／輸入、D39 同型卡才比、D42 切分 v2、D43 只用 ROAD |
| `C:\Users\asd45\Desktop\can-fl\docs\claims\C01～C13*.md` | 各論點的證據 |
| `C:\Users\asd45\Desktop\can-fl\docs\lit-survey-20261130-road-papers.md`、`results\literature\README.md` | 文獻和文獻數字 |
| `C:\Users\asd45\Desktop\can-fl\docs\code-walkthrough.md` | 老師程式導讀 |
| `C:\Users\asd45\Desktop\can-fl\docs\interfaces.md` | 模組介面 |
| `C:\Users\asd45\Desktop\can-fl\docs\steps\2.2-9～2.2-11`、`2.3-0～2.3-10` | 早期實驗（舊切分的老師、第一代學生），已被取代 |
| `C:\Users\asd45\Desktop\can-fl\notebooks\README.md`、`01～03_*.ipynb` | 三份可獨立交接的 notebook（由 `scripts\build_notebooks.py` 產生） |

## 3. 程式地圖

### 3.1 函式庫 `C:\Users\asd45\Desktop\can-fl\src\canfl\`

| 檔案 | 行數 | 做什麼 | 對應測試（`tests\`） |
|---|---:|---|---|
| `teacher\road.py` | 292 | 讀 candump、用中繼資料標注入報文、切分 v2 | `test_teacher_road.py` |
| `teacher\dataset.py` | 62 | 片段、塊、128 條窗口的資料結構 | `test_teacher_road.py` |
| `teacher\text.py` | 124 | 報文序列轉十六進位文字給斷詞器 | `test_teacher_text.py` |
| `teacher\mlm.py` | 473 | 遮蓋填空訓練、分組遮蓋打分、逐條 NLL | `test_teacher_mlm.py` |
| `teacher\run.py` | 918 | 老師流程：`prep`、`train`、`score`、`capture` | — |
| `teacher\capture.py` | 60 | 整段錄製逐條打分（文獻規則用） | `test_teacher_capture.py` |
| `teacher\screen.py` | 130 | 篩選實驗的小函式（只用 numpy） | `test_teacher_screen.py` |
| `teacher\synthetic.py` | 140 | 人工攻擊（2.2-19） | `test_teacher_synthetic.py` |
| `teacher\lstm_base.py` | 173 | LSTM 基線（2.2-19） | — |
| `metrics.py` | 52 | AUROC 等指標 | — |
| `baselines.py` | 76 | 3 個簡單基準 | — |
| `student\model.py` | 102 | 學生 Transformer：填空頭＋窗口分數頭 | `test_student_fm.py` |
| `student\fm_pack.py` | 401 | 不看標籤的知識包：老師分數、逐條特徵 `msg32` | `test_student_fm.py` |
| `student\fm_train.py` | 514 | 集中式訓練、排程 T、選 checkpoint、雙頭融合 | `test_student_fm.py` |
| `student\fm_holdout.py` | 165 | 換錄製的資料和評估 | `test_student_fm.py` |
| `student\fm_fl.py` | 281 | F 階段的 FedAvg 模擬（還沒正式跑） | `test_student_fm.py` |
| `student\data.py`、`prepare.py`、`experiment.py`、`followup_*.py` | — | 第一代學生（2.3-0～2.3-10）用的 | `test_student_road.py`、`test_student_report.py` |

### 3.2 腳本 `C:\Users\asd45\Desktop\can-fl\scripts\`（每一步用了哪些）

| 步驟 | 腳本 |
|---|---|
| 2.2-13 | `teacher_road_split_stats.py`、`teacher_road_v2_allfiles.py`、`teacher_road_v2_fpr_src.py`、`teacher_road_v2_purge.py`、`teacher_road_v2_summary.py`、`teacher_road_lit_eval.py`；函式庫 `baselines.py` |
| 2.2-14、2.2-16 | `teacher_road_screen.sh`、`teacher_road_screen_eval.py`、`teacher_road_v2.sh` |
| 2.2-15 | `moriano_rerun.py`、`moriano_compare.py`、`road_fetch_signals.py`、`teacher_road_highway.sh` |
| 2.2-17 | `teacher_rerun_20261203.sh`、`teacher_rerun_eval.py`、`teacher_rerun_report.py`、`teacher_road_lit_eval.py` |
| 2.2-18 | `recording_holdout_20261204.sh`、`recording_holdout_a.py`、`recording_holdout_b.py` |
| 2.2-19 | `teacher_supp_20261206.sh`、`teacher_supp_20261206.py` |
| 2.2-20 | `teacher_field_20261206.sh`、`teacher_field_20261206.py` |
| **2.2-21** | `teacher_rerun_20261219.sh`（訓練）、`teacher_rerun_fetch.sh`（抓回）、**`teacher_rerun_20261219_eval.py`（算指標、配對差、判定）**、`teacher_rerun_20261219_report.py`（寫 README）、`gpu_queue.py` |
| 2.3-12 | `student_fm_pipeline.sh`、`student_fm_size_check.sh`、`student_fm_m_complete.sh`、`student_fm_extra.sh`、`student_fm_report.py`、`student_fm_lastckpt.py`、`student_fm_events.py`、`student_fm_bootstrap.py`、`student_fm_queue.py` |
| 2.3-13 | `student_synthetic_coolant.py` |
| 2.3-14 | `student_fm_test.py`（鎖定檔＋只跑一次） |
| 2.3-15 | `student_fm_fusion_3a.py`、`student_fm_events.py` |
| 2.3-16 | `student_cpu_time.py` |
| **2.3-17** | `student_rerun_jobs.py`（產生工作）、**`student_rerun_eval.py`（評估）**、`student_rerun_report.py`（寫 README）、`gpu_queue.py` |
| F 階段分車 | `student_fm_cars.json` |

## 4. 在筆電上能跑的檢查

筆電（Windows）不能 `uv sync`（環境只支援 Linux，D14）。能做的：

```bash
cd /c/Users/asd45/Desktop/can-fl
uvx ruff@0.14 check .
uvx ruff@0.14 format --check .
# 只用 numpy 的測試
PYTHONPATH=src uvx --python 3.11 --with numpy --with pytest pytest -q tests/test_teacher_text.py tests/test_teacher_road.py tests/test_teacher_capture.py
# 重算 2.2-21 老師的指標（讀筆電的 npz，約 11 分鐘；輸出到別的資料夾，不要覆蓋 results\）
PYTHONPATH=src uvx --python 3.11 --with numpy --with scikit-learn --with scipy python scripts/teacher_rerun_20261219_eval.py \
  C:/Users/asd45/data/can-fl/raw/road C:/Users/asd45/data/can-fl/teacher-road/frames-cache \
  C:/Users/asd45/data/can-fl/teacher-road/runs <你的輸出資料夾> --only windows,captures
```

- 完整 `pytest` 要在主機一 WSL（`uv run pytest -q`）或 GitHub CI（`.github\workflows\ci.yml`：ruff check、format、pytest）。要用主機一先問使用者。
- 驗 npz 沒被換過：在 `C:\Users\asd45\data\can-fl\teacher-road\runs\` 用 `sha256sum` 對 `score-files-sha256.txt`。
- 配對 95% 區間：同種子的「定案 − 對照」3 個差 d₁..d₃，平均 ± 4.303 × 標準差 ÷ √3（t 分布，自由度 2）。

## 5. 要核對的關鍵數字

| 數字 | 文件寫的 | 出處（文件） | 用哪個檔重算 |
|---|---|---|---|
| 老師測試合併 AUROC（3 種子） | 0.9721 ± 0.0008 | `teacher-handoff.md`、2.2-17 | `results\teacher-rerun-20261203\`、2.2-21 `windows.json` |
| 老師開發 10 類 | 0.9933 ± 0.0004 | 2.2-17 | 同上 |
| 老師 q99 偵測率／誤報率 | 76.3%／2.6%（seed 0 門檻 5.773） | `teacher-handoff.md` | 同上 |
| 老師 Moriano 偽裝 5 類 | 0.968 ± 0.025（論文 0.656、重跑 0.664） | 2.2-17 E2、2.2-15 | 2.2-21 `captures.json` |
| 老師換行程過擬合 B1 | 誤報 +5.54 個百分點（+1.99～+11.28），不通過 | 2.2-18 | `results\recording-holdout-20261204\` |
| 2.2-21 判定 | 7 組定案較好、2 組看不出差別、監督式只報 | 2.2-21「結果」 | `windows.json`（自己重算 9 組的開發和測試區間） |
| 監督式上限 | 測試 0.9727（差 −0.0006）、開發較好（區間 < 0）、偵測率 87.8% | 2.2-21 | `windows.json` |
| 學生測試 10 類／偵測率／誤報 | 0.9994／95.2%／0.87%（新合併） | 2.3-17 | `results\student-rerun-20261219\test-result.json`、`summary.json` |
| 學生沒見過的 6 家族 | 0.951（2080 Ti）／0.938（4060 Ti），新合併、3 種子 | 2.3-17 | `summary.json` |
| 檢查 3（主方法 − 標籤參考） | 新 +0.021（−0.014～+0.055）、舊 +0.026（−0.0002～+0.052） | 2.3-17 第 163 行 | `summary.json` |
| 學生換錄製誤報 | 新合併 2.29% → 車上重定 1.62%；舊合併 3.22% → 1.19% | 2.3-17、2.3-12 | `summary.json`、`results\student-fm-guided-20261129\` |
| 事件誤報 | 新合併每小時 33 次（連 3 窗）、攻擊前 35～42 次 | 2.3-15 第 80～84 行 | `results\student-fusion-qalign-20261218\` |
| CPU 時間 | 2 執行緒 11.2 ms（批次）、14.6 ms（一次一窗） | 2.3-16 | `results\student-cpu-time-20261218\` |
| 測試集攻擊窗用過幾次 | 學生：2.3-4、2.3-14、2.3-17 共 3 次，Z 是第 4 次；老師在 2.2-17、2.2-19、2.2-20、2.2-21 也在同一批 3,090 窗上報過 | `project-status.md`、2.2-21 第 147 行 | — |

## 6. 要核對的程式重點

| # | 項目 | 文件說的做法 | 看哪裡 |
|---|---|---|---|
| 1 | 切分 v2 | 正常錄製每 15 秒一塊，照 15／5／60／20 分公開／驗證／本地／測試；攻擊整檔分；偽裝檔跟對應的注入檔同組；本地組 0 個攻擊窗 | `teacher\road.py`、D42、2.2-13 |
| 2 | 注入報文標註 | 用 ROAD 中繼資料標出注入報文；偽裝的標籤怎麼來 | `teacher\road.py` |
| 3 | 窗口和輸入 | 128 條、4 段各 32 條；欄位 ID＋位元組＋同 ID 間隔（`fields="ibg"`、`decimals=0`） | `teacher\text.py`、`teacher\dataset.py` |
| 4 | 老師訓練 | 整條報文遮蓋 15%、lr 1e-4、3 epochs、只用公開正常窗（28,909） | `teacher\mlm.py`、`teacher\run.py` |
| 5 | 老師打分 F0 | 分組輪流遮蓋，每窗取 NLL 最高 5 條的平均；填充報文（ID 0xFFF、8 個 0 位元組）怎麼處理 | `teacher\mlm.py`、`teacher\run.py` |
| 6 | 門檻和指標 | 校準集 q99；開發 10 類不含冷卻液、測試 12 類；macro 是各類 AUROC 平均 | `teacher\run.py`、`metrics.py` |
| 7 | 文獻規則 | Moriano（13 段偽裝、180 組窗口）、Koltai、Blevins | `teacher\capture.py`、`scripts\teacher_road_lit_eval.py`、`scripts\moriano_rerun.py` |
| 8 | 知識包 | 從公開組（正常＋10 個公開攻擊檔）**不看標籤**抽 8,192 窗（種子 2311）；留一類時整個家族都拿掉 | `student\fm_pack.py` |
| 9 | 學生訓練 | 排程 T：填空＋特徵 10,557 步，再加分數 2,048 步；填空只用本地正常窗，知識包不做填空 | `student\fm_train.py` |
| 10 | 學生融合和門檻 | 校準集用種子 2312 分 A／B 半；A 半做 `(x − q50)/(q99 − q50)` 對齊取最大；B 半 q99 當門檻 | `student\fm_train.py`、2.3-15 |
| 11 | 選 checkpoint | 用什麼選、有沒有用到測試集 | `student\fm_train.py` |
| 12 | 資料外洩 | 測試窗沒進訓練、校準、知識包；開發窗沒進訓練 | 1、8、9 一起看 |
| 13 | 配對判定 | 老師：開發 10 類和測試合併兩個區間都 > 0 才判定案較好；學生：開發和測試的沒見過家族兩個區間 | `scripts\teacher_rerun_20261219_eval.py`、`scripts\student_rerun_eval.py`、2.2-21／2.3-17「判定規則」 |
| 14 | 測試只跑一次 | 鎖定檔 sha256、只跑一次 | `scripts\student_fm_test.py`、`results\student-rerun-20261219\lock.json` |
| 15 | CPU 計時 | 執行緒數、重複次數、量的範圍 | `scripts\student_cpu_time.py` |

## 7. 報告草稿和已知問題

草稿：`C:\Users\asd45\Desktop\thesis\論文文件\03-實驗報告\模型定案審查報告\main.tex`（`main.pdf` 16 頁；圖由同資料夾的 `build_figs.py` 產生，8 張；`slides.tex` 還沒人檢查）。

Claude 12/20～21 已找到的問題（行號是 `main.tex` 的），請逐條確認，再找有沒有其他的：

| 行 | 問題 | 依據 |
|---|---|---|
| 130、364、421 | 「文獻 0.664」：論文是 0.656，0.664 是重跑 | 2.2-15 |
| 375 | 冷卻液寫成「單一 byte 異常被稀釋」；紀錄是「ID 出現的時間不對」被 10 個位元組詞元平均掉 | 2.2-20 第 7、116 行 |
| 519 | 「最佳與最後 checkpoint 差 ≤ 0.0017」；看過的攻擊差 0.0009，沒見過 0.942 → 0.925（差 0.017） | 2.3-12 第 44 行 |
| 570、574 | 「冷卻液不是蒸餾失敗」：真的冷卻液老師 0.777／0.803、學生 0.615／0.549；人工多插一條老師 0.625、學生 0.513 | 2.3-13、2.3-14 |
| 135、498、502 | 沒見過的攻擊「贏」標籤參考：區間跨 0，只能說「不輸」 | 2.3-17 第 163 行 |
| 499 | 「納入知識包重新蒸餾後 5.9% → 100%」：沒做過更新實驗，是兩個模型比較 | 2.3-14 |
| 274 | 視窗長度「最佳 0.01 內判合理」：登記是只報不判 | 2.2-19 第 80、187 行 |
| 663 | 「10 組消融＋監督上限＋打分公式」：30 個老師＝10 組 × 3 種子 | 2.2-21 |
| 232、376、571 | 老師 `accelerator` 偵測率 31.3% 和 38.8% 兩個數字 | 2.2-17、2.3-14 |
| 182 等 | 判定規則只寫「區間 > 0」，漏了「開發和測試兩個都要」 | 2.2-21、2.3-17 |
| 135、539、546、590 | 換錄製用舊合併 3.22%／1.19%，定案是新合併 2.29%／1.62% | 2.3-12、2.3-17 |
| 136、499、551 | 63.0%、5.9%、10.3%、冷卻液 0.615／0.549 是舊合併，沒註明 | 2.3-14 |
| 各節結論框 | 全寫「通過」：T2 含 E5 不成立、T7 含 B1 不通過；很多項沒有事前標準 | 2.2-17、2.2-18 |
| 第 4 章 | 揭露漏了老師的測試集使用、2.2-21 兩組在主機一訓練偏離 D39、2.2-20 的更正 | 2.2-21 第 147 行、2.2-20 |
| 542、602、519 | 找不到出處：老師誤報 11/25 來自 `benign_anomaly`；Di et al.（Zenodo）時間戳；2.3-7 早停 → 2,048 步的因果 | — |

另外 `docs\student-status-20261218.md` 第 81、83 行的建議說法也有同樣的問題（5.9% → 100%、冷卻液「不是蒸餾造成的」）。

## 8. 不是錯、是已知限制（不要當 bug 報）

- 冷卻液只有 1 個檔（測試集注入、偽裝各 43 窗），開發集沒有。
- 看過結果後改了 3 條規則：排程改 T、大小改用沒見過的攻擊判定、融合改 `q_align_max`（2.3-11 第 166 行起的變更紀錄）。
- 只有一台車（ROAD）。
- 2.2-21 的「一次讀 128 條」和「只用 `highway_long`」在主機一（RTX 5060 Ti）訓練，2.2-21 自己寫了揭露。
- 學生過擬合檢查 4、5 的正式版在 Z 階段才做（2.3-11 第 113～124 行）。

## 9. 回報格式

| 欄位 | 寫什麼 |
|---|---|
| 編號 | 自己編 |
| 類別 | 數字不一致／程式錯誤／資料外洩疑慮／說法太滿／找不到出處 |
| 位置 | 檔案:行號（可以多個） |
| 文件寫的 | 原文 |
| 實際 | 你重算或讀程式得到的 |
| 怎麼核對 | 重算（附指令）／讀程式（附函式名）／只看文件 |
| 嚴重程度 | 會改結論／只改數字或用字／小問題 |

最後附一張「已核對、沒問題」的清單，讓使用者知道哪些查過了。
