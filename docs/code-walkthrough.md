# 老師程式逐行導讀（2026-11-13 起）

使用者想自己弄懂老師（2.2）的每一段程式，Claude 照資料流動的方向一個主題一個主題講，逐行看。每個主題講完就補進這份筆記，之後寫論文的「實作」章節可以直接用。

- 分支：`2.2-teacher`。行號以 2026-11-13 的工作目錄為準（還沒提交），之後改程式行號會變。11/16 加了 v2 切分（D42）、再拿掉 POC 和 Car-Hacking（D44）、加了 2.2-14 的篩選程式之後，「逐函式閱讀清單」已照 11/16 晚上的版本更新（`road.py` 292 行、`run.py` 778 行、`mlm.py` 371 行、`dataset.py` 62 行）；1b 的「11/16 更新」表是 D44 時的行號；1b 的逐行說明仍是 11/14 的行號。
- POC 時期（MOMENT、LSTM 學生、蒸餾）和 Car-Hacking 的程式 11/16 從 repo 拿掉了（D44）。要看舊版：`git show archive/poc-car-hacking:<路徑>`。
- 每個主題的格式：比喻 → 這段在做什麼 → 逐行說明 → 真實資料走一遍 → 為什麼這樣寫 → 自己驗證 → 確認問題。
- 帶讀的方式（11/13 跟使用者定的）：檔案一律寫完整路徑（repo 在 `C:\Users\asd45\Desktop\can-fl\`，資料在 `C:\Users\asd45\data\can-fl\`）；每段開頭先列「這次要開的檔案」；一次只講一個函式（約 10–40 行），程式碼連行號貼進對話；指令寫清楚用哪個終端機、先 `cd` 到哪裡。1b 用這個方式重講，分 5 段：讀檔、認攻擊種類、標籤、快取、切片段。
- 圖解網頁（11/14）：所有 A 類函式加文獻腳本，照「每一步方框＋真實資料」的樣式畫成一頁，線上 https://claude.ai/artifact/7JabXqUAUzwUskRVJdcsPd ，離線版 `C:\Users\asd45\thesis\論文文件\03-實驗報告\老師程式圖解（離線版）.html`。
- 11/14 再調整：每個檔先看「函式總覽」（每個函式在做什麼、輸入輸出、誰呼叫誰），再一個函式一個函式看；每個函式也是先講在做什麼、舉真實例子，再貼程式逐行。
- 在 VS Code 看：PowerShell 輸入 `code C:\Users\asd45\Desktop\can-fl` 開 repo；`Ctrl+P` 找檔案，`Ctrl+G` 跳到第幾行。

## repo 全部程式的分類（11/16 D44 之後）

| 類別 | 檔案 | 行數 | 怎麼看 |
|---|---|---|---|
| **A 老師** | `teacher/road.py`、`text.py`、`dataset.py`、`mlm.py`、`run.py`、`capture.py`、`screen.py`（2.2-14）；共用的 `metrics.py`、`baselines.py` | 約 1,900 | 逐行，下面的主題 |
| **B 老師的實驗腳本** | 跑實驗：`teacher_road.sh`、`teacher_road_ablation.sh`、`teacher_road_lit.sh`、`teacher_road_v2.sh`；抓結果：`teacher_fetch.sh`、`teacher_fetch_capture.sh`；評估和檢查：`teacher_road_lit_eval.py`、`teacher_road_check.py`、`teacher_road_split_stats.py`、`teacher_road_v2_allfiles.py`、`teacher_road_v2_fpr_src.py`、`teacher_road_v2_purge.py`；做表：`teacher_summary.py`、`teacher_road_v2_summary.py` | 約 2,000 | `teacher_road_lit_eval.py` 逐行（主題 13）；其他看用途和流程（主題 16） |
| **C 主機工具** | `host1_job.sh`、`host2_job.sh`、`host2_sync.sh`、`sync_laptop.sh` | 約 300 | 看用途和怎麼用（主題 16） |
| **D 規劃看板工具** | `export_plan.py`（Markplane 的 `plan_dashboard.py` D44 拿掉了） | 約 320 | 只有 Claude 同步看板時用，不看 |
| **E 測試** | `tests/test_teacher_text.py`、`test_teacher_capture.py`、`test_teacher_mlm.py`、`test_teacher_road.py` | 約 400 | 跟著對應的主題一起看 |

11/13 的分類（`6b47d14`）還有 POC（MOMENT、學生、蒸餾、`data/`）和 Car-Hacking 的讀檔、下載、整夜腳本，D44 拿掉了。2.2-12 的 `perid.py`、`teacher_road_injection.py`、`teacher_road_views.*` 是另一個工作階段的，還沒提交。

## 閱讀順序（11/14 定）

照資料流動的方向。第一輪看每個檔的函式總覽（先有地圖），第二輪照同樣順序一個函式一個函式看（下面主題清單的編號）。

| 站 | 檔案 | 行數 | 在流程裡做什麼 | 第一輪總覽 | 第二輪逐行 |
|---|---|---|---|---|---|
| 0 | `C:\Users\asd45\Desktop\can-fl\src\canfl\teacher\run.py` 第 681–778 行（`main`；11/14 是 577–652） | 98 | 目錄：老師有哪些步驟、照什麼順序跑 | | — |
| 2 | `C:\Users\asd45\Desktop\can-fl\src\canfl\teacher\road.py` | 292（11/14 是 214） | 讀 ROAD、標攻擊、切窗口 | ✓ 11/14 | 1b（`read_log` ✓） |
| 3 | `C:\Users\asd45\Desktop\can-fl\src\canfl\teacher\dataset.py` | 62（D44 前 139） | `Segment`、128 條窗口、窗口文字 | | 3 |
| 4 | `C:\Users\asd45\Desktop\can-fl\src\canfl\teacher\text.py` | 124 | 窗口裡的報文寫成文字 | | 2 |
| 5 | `C:\Users\asd45\Desktop\can-fl\src\canfl\teacher\mlm.py` | 371（11/16 加了 2.2-14 的打分） | 模型：斷詞、遮、訓練、打分 | | 4、5、6、8 |
| 6 | `C:\Users\asd45\Desktop\can-fl\src\canfl\teacher\run.py`（其餘） | 680（11/14 是 576） | 把上面串起來的各階段指令 | | 7、9、12、14 |
| 7 | `C:\Users\asd45\Desktop\can-fl\src\canfl\metrics.py` | 52 | 門檻、AUC、F1 | | 10 |
| 8 | `C:\Users\asd45\Desktop\can-fl\src\canfl\baselines.py` | 76 | 3 個簡單方法 | | 11 |
| 9 | `C:\Users\asd45\Desktop\can-fl\src\canfl\teacher\capture.py` | 60 | 照文獻規則，整段錄製切窗口評估 | | 13 |

最後看主題 15（結果檔）、16（主機上的腳本）。每站的測試在 `C:\Users\asd45\Desktop\can-fl\tests\`，跟著那一站一起看。

## 逐函式閱讀清單（11/14 定，取代上面「閱讀順序」的站別表）

先讀被呼叫的小函式，最後讀把全部串起來的 `run.py`。檔案都在 `C:\Users\asd45\Desktop\can-fl\` 底下。

行號照 11/16 晚上的版本（D44 之後、加了 2.2-14 的篩選程式：`road.py` 292 行、`run.py` 778 行、`mlm.py` 371 行、`dataset.py` 62 行、`text.py` 124 行、`metrics.py` 52 行）。11/14 定清單時的舊行號用 `git show 6b47d14:<檔案>` 對照；`baselines.py`、`capture.py` 從 `6b47d14` 起沒改，行號不變。

| # | 檔案 | 函式 | 行 | 狀態 |
|---|---|---|---|---|
| 1 | `src\canfl\teacher\road.py` | `read_log` | 54–81 | ✓ 11/13 |
| 2 | 同上 | `CATEGORIES`、`LABELS`、`ATTACKS`、`category` | 37–51、84–91 | ✓ 11/14（另講了資料放在哪、.npz、前處理做幾次） |
| 3 | 同上 | `injected_mask` | 94–116 | 11/14 第二次講（照新格式），進行中 |
| 4 | 同上 | `_cached` | 119–129 | |
| 5 | 同上 | `_split` | 159–169 | |
| 6 | 同上 | `load_segments` | 132–156 | |
| 7 | 同上 | 切分：`SPLITS`、`BLOCK_S_V2`；入口 `make_blocks`；v2 的 `_normal_parts`、`_block_ranges`、`attack_file_parts`、`_make_blocks_v2`；v1 的 `_make_blocks_v1` | 34–35；172–178；181–232；235–283 | |
| 8 | 同上 | `make_windows` | 286–292 | |
| 9 | `src\canfl\teacher\dataset.py` | 常數、`Segment` | 17–28 | |
| 10 | 同上 | `make_windows`（v1、v2 共用） | 31–42 | |
| 11 | 同上 | `window_lines`、`window_frames` | 45–53 | |
| 12 | 同上 | `summary` | 56–62 | |
| 13 | 同上 | （D44 拿掉 Car-Hacking 版的 `load_segments`、`make_blocks`，這一列不用看了） | — | |
| 14 | `src\canfl\teacher\text.py` | 常數、`Frames` | 22–42 | |
| 15 | 同上 | `same_id_gaps_ms` | 45–61 | |
| 16 | 同上 | `gap_token` | 64–71 | |
| 17 | 同上 | `message_text` | 74–84 | |
| 18 | 同上 | `lines` | 87–104 | |
| 19 | 同上 | `window_starts`、`window_text`、`segments`（流程沒用到，略讀） | 107–124 | |
| 20 | `src\canfl\teacher\mlm.py` | `MODELS`、`GROUPS`、`ENCODE_CHUNK`（2.2-14）、`Seq` | 21–32 | |
| 21 | 同上 | `char_msg_map` | 35–42 | |
| 22 | 同上 | `token_msgs` | 45–56 | |
| 23 | 同上 | `encode`（11/16 改成分批斷詞，結果一樣） | 59–87 | |
| 24 | 同上 | `mask_messages` | 90–100 | |
| 25 | 同上 | `pad` | 103–108 | |
| 26 | 同上 | `Teacher`（含 2.2-14 的 `masked_stats`） | 111–171 | |
| 27 | 同上 | `train` | 174–285 | |
| 28 | 同上 | `score_grouped`；`score_grouped_stats`（2.2-14，同遮法另回傳 p_max） | 288–315；318–350 | |
| 29 | 同上 | `score_pll` | 353–371 | |
| 30 | `src\canfl\metrics.py` | `threshold` | 11–12 | |
| 31 | 同上 | `evaluate`（D44 起攻擊名稱一定要傳） | 15–52 | |
| 32 | `src\canfl\baselines.py` | `id_vocab`、`counts` | 17–29 | |
| 33 | 同上 | `CountGaussian` | 32–39 | |
| 34 | 同上 | `GapZ` | 42–63 | |
| 35 | 同上 | `CountOCSVM` | 66–76 | |
| 36 | `src\canfl\teacher\capture.py` | `tile`、`windows` | 18–25、56–60 | |
| 37 | 同上 | `assemble` | 28–33 | |
| 38 | 同上 | `select` | 36–53 | |
| 39 | `src\canfl\teacher\run.py` | `main`（目錄；含 `--split`、2.2-14 的 `--ckpt-val`、`--holdout`、`msgscore`） | 681–778 | |
| 40 | 同上 | 設定、`use_dataset`（D44 起只剩 ROAD） | 31–52 | |
| 41 | 同上 | `log`、`commit`、`write_json` | 55–76 | |
| 42 | 同上 | `load`（多了 `split` 參數） | 79–83 | |
| 43 | 同上 | `normal_ok`（11/16 新加，v2 用）、`eval_sets`、`val_attacks` | 86–126 | |
| 44 | 同上 | `texts`、`_sfx`（11/16 新加） | 129–138 | |
| 45 | 同上 | `cmd_prep` | 141–146 | |
| 46 | 同上 | `cmd_train`（2.2-14 加了分層選 checkpoint、留出錄製） | 149–229 | |
| 47 | 同上 | `_score_run` | 232–242 | |
| 48 | 同上 | `holdout_windows`、`cmd_msgscore`（2.2-14 新加）；`top_k` | 245–310；313–316 | |
| 49 | 同上 | `cmd_score` | 319–380 | |
| 50 | 同上 | `cmd_capture` | 383–416 | |
| 51 | 同上 | `cmd_pll` | 419–462 | |
| 52 | 同上 | `cmd_supervised` | 465–548 | |
| 53 | 同上 | `cmd_baselines` | 551–583 | |
| 54 | 同上 | `cmd_pack` | 586–644 | |
| 55 | 同上 | `cmd_choose`、`cmd_table` | 647–678 | |
| 56 | `scripts\teacher_road_lit_eval.py`（選讀） | `native_scores`、`RangeMax`、`range_reduce` | 50–93 | |
| 57 | 同上 | `best_f1`、`at_threshold`、`Data` | 96–151 | |
| 58 | 同上 | `moriano` | 154–204 | |
| 59 | 同上 | `koltai`、`blevins`、`main` | 207–326 | |
| 60 | `src\canfl\teacher\screen.py`（2.2-14，選讀） | 分層抽樣、挑留出錄製、填充報文、窗口分數變體、開發集指標 | 1–112 | |

## 主題清單

| # | 主題 | 程式 | 狀態 |
|---|---|---|---|
| 1a | 統一的報文表格 `Frames`（原本跟 Car-Hacking 的讀檔一起講，D44 拿掉讀檔那部分） | `teacher/text.py` 的 `Frames` | ✓ 11/13 |
| 1b | 讀 ROAD 原始檔和攻擊標籤 | `teacher/road.py` 第 1–154 行 | ✓ 11/13 |
| 2 | 報文寫成文字 | `teacher/text.py` | |
| 3 | 切資料、做窗口、抽驗證組和測試組 | `teacher/dataset.py`、`road.py` 的 `make_blocks`（v1、v2）、`make_windows`（172–292 行）、`run.py` 的 `load`、`normal_ok`、`eval_sets` | |
| 4 | 載入模型和斷詞 | `teacher/mlm.py` 的 `Teacher`、斷詞 | |
| 5 | 整條遮 | `mlm.py` 的 `mask_messages` | |
| 6 | 訓練迴圈 | `mlm.py` 的訓練函式 | |
| 7 | 訓練指令 | `run.py` 的 `cmd_train` | |
| 8 | 分組輪流遮、逐個遮對照 | `mlm.py` 的 `score_grouped`、`run.py` 的 `cmd_pll` | |
| 9 | 分段合回窗口、窗口分數的算法 | `run.py` 的 `_score_run`、`top_k`、`cmd_score` | |
| 10 | 門檻、AUC、F1 | `metrics.py` | |
| 11 | 3 個簡單方法 | `baselines.py` | |
| 12 | 對照組：BERT、監督式上限 | `run.py` | |
| 13 | 照文獻規則算 | `teacher/capture.py`、`scripts/teacher_road_lit_eval.py` | |
| 14 | 知識包 | `run.py` 的 `cmd_pack` | |
| 15 | 結果檔的內容 | `results/teacher-road/` | |
| 16 | 在主機上怎麼跑 | `scripts/*.sh` | |

---

## 1a 統一的報文表格：`Frames`（`src/canfl/teacher/text.py` 第 28–42 行）

**比喻**：公司統一的表格。不管原始檔是什麼格式，讀進來都抄成這張表，後面的程式只看這張表。

11/13 這一節原本是「讀 Car-Hacking 原始檔」（`poc_frames.py`），D44 把 Car-Hacking 拿掉了，只留 ROAD 也用的 `Frames`。舊的講解用 `git show archive/poc-car-hacking:docs/code-walkthrough.md` 看。

| 欄位 | 型別 | 內容 |
|---|---|---|
| `ts` | float64 | 時間戳（秒）。用 64 位元才保得住微秒：ROAD 的時間戳約 10–11 億秒，加上 6 位小數共 16 位數 |
| `can_id` | uint16 | CAN ID。標準 ID 是 11 位元（最大 0x7FF），16 位元的整數放得下 |
| `dlc` | uint8 | 資料長度：這條報文有幾個位元組（0–8） |
| `data` | [N, 8] uint8 | 位元組。不滿 8 個的後面補 0，所以要另外記 `dlc` 才知道哪些是真的 |
| `injected` | bool | 是不是注入的假報文。正常錄製全部是 False |

- `__len__`：報文有幾條。
- `__getitem__(slice)`：切一段出來，例如 `f[0:128]` 拿前 128 條，5 個欄位一起切。

---

## 1b 讀 ROAD 原始檔和攻擊標籤（`src/canfl/teacher/road.py` 第 1–154 行）

**範圍**：`road.py` 共 214 行。這裡講 1–154 行（讀檔、標籤、切成片段）；157–214 行的 `make_blocks`、`make_windows` 是切分，放在主題 3。

> **11/16 更新（D42）**：`road.py` 加了新切分 v2，變成 292 行。下面這一節的行號是 11/14 的版本（`6b47d14`＋邊界修正，214 行），對照時照函式名稱找，或用 `git show 6b47d14:src/canfl/teacher/road.py`。新加的部分（行號照 11/16 的工作目錄，還沒提交）：
>
> | 函式（現在的行號） | 在做什麼 |
> |---|---|
> | `SPLITS`、`BLOCK_S_V2`（34–35） | 兩版切分的名稱；v2 正常錄製的塊長 15 秒 |
> | `load_segments`（132–156） | 多記每段 `dyno`（141–143、154 行）：中繼資料的 `on_dyno`（台架 True、上路 False；缺就是 None），給 `--train-source dyno` 用。141–143 行是同一個敘述，被 ruff 排成 3 行 |
> | `make_blocks(..., scheme)`（172–178） | `scheme="v1"`（D37 替身，舊的 22 組老師）或 `"v2"`（D42）；預設 v1，新的訓練由 `run.py --split v2` 指定 |
> | `_normal_parts`（181–188）、`_block_ranges`（191–198） | v2 用：一段的 n 塊照比例四捨五入、打亂；塊的起訖列號 |
> | `attack_file_parts`（201–215） | v2：每種攻擊的注入檔用種子 0 打亂，第 1 個測試、第 2 個公開、第 3 個驗證、其餘測試；回傳 {檔名: 組別}，偽裝版用同一個檔名查 |
> | `_make_blocks_v2`（218–232） | 正常錄製每段 15 秒一塊、照比例分；攻擊錄製整段一塊、照 `attack_file_parts` |
> | `_make_blocks_v1`（235–283） | 原本的 `make_blocks`，內容沒改 |
> | `make_windows`（286–292） | 沒改，只是往後移 |
>
> `run.py`（D44 之後 683 行）也為 v2 加了兩個小函式和一個選項（主題 3、7 再細講）：
>
> | 函式（現在的行號） | 在做什麼 |
> |---|---|
> | `normal_ok`（86–95） | v2 的門檻和測試正常窗口只能用正常錄製的窗口（2.2-13 稽核 C1，保守的選擇）。回傳每個窗口「能不能當正常窗口」的 True／False 陣列；v1 和 Car-Hacking 回傳 None（不限制）。`eval_sets(ok=)` 用它挑窗口，`cmd_train`、`cmd_score`、`cmd_pll`、`cmd_supervised`、`cmd_baselines`、`cmd_pack` 都經過它 |
> | `_sfx`（136–138） | v2 的輸出檔名加 `-v2`（例如 `baselines-v2.json`、`split-summary-w128-v2.json`），不蓋到 v1 的舊檔 |
> | `--split`（`main` 第 608、610、649、657 行：prep、train、supervised、baselines） | 預設 v1，舊腳本重跑照舊；v2 要明寫 `--split v2`，存進 config。score、capture、pll、pack 從 config 讀，沒有這個欄位的舊 run 當 v1 |
>
> 切法怎麼來的見 `docs/decisions.md` D42、`docs/steps/2.2-13-road-split-v2.md`。

**比喻**：看監視器對帳的警衛。錄影（紀錄檔）裡沒有人身上寫著「我是小偷」，只有一張事後的報案單（`capture_metadata.json`）：「42.0 到 66.4 秒之間，有人冒充 0xD0 號，手上的東西第 6 格是 FF」。警衛把錄影從頭看一遍，時間、號碼、手上的東西三個條件都對上的，就蓋「注入」的章。

**這段在做什麼**：

1. 讀 ROAD 的 candump 紀錄，抄成 `Frames` 表格（1a）。
2. 照中繼資料逐條標出哪些報文是注入的。
3. 錄製中間停超過 1 秒的地方切開，變成好幾個片段（`Segment`）。

### `road.py` 的函式總覽（`C:\Users\asd45\Desktop\can-fl\src\canfl\teacher\road.py`，214 行）

整個檔在做什麼：把 ROAD 的原始資料，變成老師能用的「128 條一個的窗口」，每個窗口有標籤（正常或哪種攻擊）和組別（公開／驗證／本地／測試）。

| 順序 | 函式 | 行 | 在做什麼 | 輸入 → 輸出 |
|---|---|---|---|---|
| — | `CATEGORIES`、`LABELS`、`ATTACKS`（常數） | 27–41 | 攻擊的名稱和編號：正常 0、攻擊 1–7、偽裝版 8–12 | — |
| 1 | `load_segments` | 122–141 | **總入口**：45 個檔全部讀進來、標好、切成片段 | 資料夾 → 片段清單 |
| 2 | `_cached` | 109–119 | 讀一個檔；讀過的存成 `.npz`，下次直接拿 | 檔案路徑 → `Frames` |
| 3 | `read_log` | 44–71 | 把 candump 文字一行一行抄成表格 | 檔案路徑 → `Frames`（`injected` 全 False） |
| 4 | `category` | 74–81 | 從檔名看出是哪種攻擊、是不是偽裝版 | `"max_speedometer_attack_1_masquerade"` → `("max_speedometer", True)` |
| 5 | `injected_mask` | 84–106 | 照中繼資料的時間、ID、資料，標出哪些報文是注入的 | `Frames`＋中繼資料 → 每條 True／False |
| 6 | `_split` | 144–154 | 一個檔在停超過 1 秒的地方切開 | `Frames` → 片段清單 |
| 7 | `make_blocks` | 157–205 | 每個片段切成 60 秒一塊，每塊分到公開／驗證／本地／測試 | 片段清單 → 塊清單（每塊：哪個片段、第幾條到第幾條、哪一組） |
| 8 | `make_windows` | 208–214 | 每塊切成 128 條一個窗口、標上標籤；偽裝版的正常窗口拿掉 | 塊清單 → 窗口表 |

名稱前面有底線（`_cached`、`_split`）是 Python 的慣例：只給這個檔自己用的小幫手。

誰呼叫誰：

```
run.py 的 load（run.py 第 79–83 行）
├─ load_segments(資料夾)                     1
│   ├─ 每個正常檔（12 個）
│   │   ├─ _cached → read_log                2、3
│   │   └─ _split                            6
│   └─ 每個攻擊檔（33 個）
│       ├─ category                          4
│       ├─ _cached → read_log                2、3
│       ├─ injected_mask                     5
│       └─ _split                            6
├─ make_blocks(片段)                          7
└─ make_windows(片段, 塊, 128)                 8（裡面用 dataset.py 的 make_windows）
```

資料一路變成什麼（`max_speedometer_attack_1` 為例）：

| 經過 | 變成 | 例子 |
|---|---|---|
| `read_log` | `Frames` 表 | 213,397 條，每條 5 欄 |
| `injected_mask` | `injected` 欄填好 | 2,445 條 True（11/14 修正前是 2,443） |
| `_split` | 片段（`Segment`） | 沒有空檔，1 個片段 `max_speedometer_attack_1#0` |
| `make_blocks` | 60 秒塊 | 88 秒 → 2 塊（0–60 秒、60–88 秒）；注入期間 42–66 秒橫跨兩塊 |
| `make_windows` | 128 條窗口 | 窗口裡只要有 1 條注入報文就標 max_speedometer（3），沒有就是正常（0） |

### ROAD 的檔案（筆電 `C:\Users\asd45\data\can-fl\raw\road\road\`）

| 資料夾 | 檔案 | 內容 |
|---|---|---|
| `ambient\` | 12 個 `.log`＋`capture_metadata.json` | 正常駕駛，共 24,149,519 條、10,727 秒（約 3 小時） |
| `attacks\` | 33 個 `.log`＋`capture_metadata.json` | 7 種攻擊；其中 5 種另有偽裝版（檔名結尾 `_masquerade`） |

紀錄檔一行一條報文（candump 格式）：

```
(1110000000.000000) can0 354#1FFF40000003E380
```

| 段 | 內容 |
|---|---|
| `(1110000000.000000)` | 時間戳（秒）。起點是整數，不是真實的錄製時間（這個攻擊檔從 1,110,000,000 起，正常檔 `basic_short` 從 1,030,000,000 起） |
| `can0` | 哪一條匯流排，沒用到 |
| `354#1FFF40000003E380` | `#` 前面是 ID（十六進位），後面是資料。ROAD 一律補滿 8 個位元組，所以沒有 DLC 欄 |

攻擊的中繼資料（`max_speedometer_attack_1` 那一筆）：

```json
{"injection_id": "0xd0", "injection_data_str": "XXXXXXXXXXFFXXXX",
 "injection_interval": [42.009204, 66.449011], "elapsed_sec": 88.021577, "modified": false, ...}
```

| 欄位 | 意思 |
|---|---|
| `injection_id` | 冒充的 ID。Fuzzing 是 `XXX`（任何 ID），Accelerator 是 null |
| `injection_data_str` | 注入報文的資料。16 個字元＝8 個位元組，一個字元是半個位元組。`X`＝沒改、照原本的，其他字元＝攻擊者寫死的值。`XXXXXXXXXXFFXXXX` 是第 6 個位元組（第 11–12 個字元）改成 FF。（11/16 補：Verma 2024 p.26 的原話是 X 表示「the byte in the given position was not modified」，以位元組為單位；ROAD 的 5 種資料樣式裡 X 都成對出現，程式一個字元一個字元比，結果一樣。`road.py` 模組說明寫的「X 是沒改的半位元組」不精確，程式沒改） |
| `injection_interval` | 從錄製開始算，第幾秒到第幾秒在注入 |
| `modified` | 偽裝版是 true（事後把衝突的正常報文刪掉） |

readme 寫的欄位名稱是 `injected_aid`、`injection_data`，實際檔案是 `injection_id`、`injection_data_str`，程式兩種都接受（D37）。

### 逐行

| 行 | 內容 | 說明 |
|---|---|---|
| 1–17 | 說明文字 | D33 的替身：1.2 ROAD 資料模組還沒做，老師先直接讀原始檔。第 8 行原本寫錯 Fuzzing 的規則，11/14 已改正（見「發現的問題」） |
| 19–25 | 載入 | 從 `dataset.py` 借 60 秒塊、1 秒空檔、切分比例、`Segment`；從 `text.py` 借 `Frames` 和算同 ID 間隔的函式 |
| 27–35 | `CATEGORIES` | 7 種攻擊的名稱，順序決定標籤號碼 |
| 36–40 | `LABELS` | 正常＝0；7 種攻擊 1–7；前 5 種的偽裝版 8–12（Fuzzing、Accelerator 沒有偽裝版）。共 13 類，監督式上限分的 13 類就是這個 |
| 41 | `ATTACKS` | 反查：號碼 → 名稱（不含 0） |
| 44–45 | `read_log`、3 個空清單 | 讀一個紀錄檔 |
| 46–48 | 一行一行讀，`split()` 用空白切 | 切成 `(時間戳)`、`can0`、`ID#資料` 3 段 |
| 49–50 | 少於 3 段就跳過 | 空行 |
| 51–52 | 第 1 段要有括號、第 3 段要有 `#`，否則報錯並印行號 | 跟 1a 一樣，格式不對就停下來 |
| 53 | `p[2].split("#", 1)` | `354#1FFF…` → ID `354`、資料 `1FFF40000003E380` |
| 54 | `float(p[0][1:-1])` | 去掉頭尾的括號再轉數字 |
| 55 | `int(i, 16)` | `354` → 852 |
| 56 | 資料先留著文字 | 全部讀完再一起轉 |
| 57–60 | `bytes.fromhex(d)[:8]`，填進 [N, 8] 的表 | `1FFF40000003E380` → [31, 255, 64, 0, 0, 3, 227, 128]；`[:8]` 防萬一超過 8 個位元組 |
| 61–67 | 組成 `Frames` | DLC 全部填 8（ROAD 補滿了）；`injected` 先全部 False，標籤到第 135 行才放 |
| 68–70 | 時間戳有倒退就照時間排好 | `kind="stable"`：時間戳一樣的維持原本順序。跟 1a 不同，這裡是排好、不報錯。⚠ 實測 45 個檔都沒有倒退，這段沒作用到 |
| 74–81 | `category(name)` | 檔名 → (攻擊種類, 是不是偽裝版)。先拿掉結尾 `_masquerade`，再取 `_attack` 前面那段。`max_speedometer_attack_1_masquerade` → (`max_speedometer`, True)；`accelerator_attack_drive_1` → (`accelerator`, False)；不認得就報錯 |
| 84 | `injected_mask(f, meta, cat)` | **標籤的核心**：回傳每條報文是不是注入的 |
| 90–92 | 沒有區間、或是 Accelerator → 全部 True | Accelerator 在錄製開始前就動了手腳，沒有注入的報文，整段當「攻擊狀態」 |
| 93 | `t = np.round(f.ts - f.ts[0], 6)` | 換成「從錄製開始第幾秒」，跟中繼資料的區間同一個單位；四捨五入到微秒，避免浮點誤差（11/14 修正，見「發現的問題」） |
| 94–95 | 條件 1：時間在區間內（頭尾都算） | |
| 96 | 找 ID 欄位 | 先找實際的 `injection_id`，沒有再找 readme 的 `injected_aid` |
| 97–98 | 條件 2：ID 相同 | ID 是 null、空的、或全是 X（Fuzzing 的 `XXX`）就不檢查。`int("0xd0", 16)` 可以直接轉，Python 認得 `0x` 開頭 |
| 99 | 找資料欄位 | 一樣兩種名稱；轉大寫；null 變空字串 |
| 100 | 有資料樣式、不是全 X、還有候選的報文才比 | |
| 101 | `idx` | 前兩個條件都過的報文編號 |
| 102 | 每條轉成 16 個大寫十六進位字元 | [2, 115, 4, 100, 137, 255, 110, 0] → `0273046489FF6E00` |
| 103 | 條件 3：一個字元一個字元比 | 樣式是 `X` 就不管，其他要一模一樣 |
| 104–105 | 重開一個全 False 的遮罩，只把三個條件都過的設成 True | |
| 109–119 | `_cached` | 第一次讀文字檔後存成 `.npz`（numpy 的打包格式；`np.savez` 只打包、不壓縮，45 個檔共 564,946,040 位元組），之後直接讀，快很多。存的是還沒標籤的 `Frames`，改標籤規則不用清快取；改了 `read_log` 就要手動刪快取。主機一的快取在 `~/data/can-fl/teacher-road/frames-cache/` |
| 122–125 | `load_segments`；有 `road\road\` 就往下一層 | 壓縮檔解開後多一層同名資料夾，兩種放法都接受 |
| 127–130 | 正常錄製 | 照中繼資料的 12 個名稱讀檔、切片段，種類 `normal`、沒有 group |
| 131–135 | 攻擊錄製 | 33 個：認種類、讀檔，**第 135 行放上標籤** |
| 136 | 種類 | 偽裝版前面加 `masq_`，例如 `masq_max_speedometer` |
| 137 | `base` | 去掉 `_masquerade` 的名稱；注入版和偽裝版一樣，拿來當 group |
| 138–140 | 切片段；偽裝版設 `skip_normal = True` | group 讓兩個版本的第 k 塊分到同一邊，`skip_normal` 讓偽裝版的正常窗口不用（主題 3；D31） |
| 144–146 | `_split`：相鄰兩條隔超過 1 秒就切 | `np.diff(f.ts) > 1.0` 找斷點，`bounds` 是每段的頭尾 |
| 148–149 | 每段用 `f[a:b]` 切出來 | 1a 講過的 `__getitem__` |
| 150 | 同 ID 間隔在**片段裡**算 | 跨過空檔的間隔沒意義（函式在主題 2） |
| 151–153 | 做成 `Segment`，名稱是 `檔名#第幾段` | 例如 `ambient_highway_street_driving_long#11` |

### 33 個攻擊檔的種類和編號（11/14 用 `category` 實際跑的）

| 編號 | 種類 | 檔數 |
|---|---|---|
| 0 | normal | 正常錄製 12 個（不經過 `category`） |
| 1 | correlated_signal | 3 |
| 2 | max_engine_coolant_temp | 1 |
| 3 | max_speedometer | 3 |
| 4 | reverse_light_off | 3 |
| 5 | reverse_light_on | 3 |
| 6 | fuzzing | 3 |
| 7 | accelerator | 4 |
| 8–12 | 前 5 種的偽裝版（masq_…） | 3、1、3、3、3 |

共 33 個。ROAD 的中繼資料沒有「攻擊種類」這個欄位，所以只能從檔名認。正常錄製的檔名（例如 `ambient_dyno_reverse`）丟進 `category` 會報錯「不認得的攻擊」。

### 真實資料走一遍（11/13 在筆電上實際跑的）

**Max Speedometer（車速表跳到最大）**：`max_speedometer_attack_1.log` 213,397 條、88.0 秒。三個條件一層一層篩（11/14 修正邊界誤差後的數字；修正前是 61,370、4,887、2,443）：

| 條件 | 剩幾條 |
|---|---|
| 全部 | 213,397 |
| 時間在 42.009–66.449 秒 | 61,372 |
| ID 是 0xD0 | 4,889 |
| 第 6 個位元組是 FF | **2,445**（注入） |

區間內相鄰的兩條 0xD0：

| 時間（秒） | 資料 | 標籤 |
|---|---|---|
| 42.019205 | `02 73 04 64 89 05 6E 00` | 正常 |
| 42.020209 | `02 73 04 64 89 FF 6E 00` | 注入 |

只差第 6 個位元組（05 → FF）：攻擊者照抄真的車速報文，只改車速那一格。

偽裝版 `max_speedometer_attack_1_masquerade.log` 210,953 條，少了 2,444 條。區間內的 0xD0 只剩 2,445 條、全部是 FF：真的那些被刪掉，只剩假的。注入一樣是 2,445 條。第一條注入報文剛好在區間起點 42.009204 秒，最後一條剛好在終點 66.449011 秒：區間就是從第一條注入到最後一條注入。

**Correlated Signal**：ID 0x6E0、資料 `595945450000FFFF`（沒有 X，整條寫死）。注入版 81,262 條、注入 2,087 條；偽裝版 79,176 條（少 2,086 條，是被拿掉的真報文）、注入 2,087 條。

**Fuzzing**：ID `XXX`、資料 `FFFFFFFFFFFFFFFF`。20.3 秒的錄製，區間內 8,570 條，標注入的 592 條：592 個不同的 ID、資料全是 FF。區間內其他 7,978 條是正常行車的報文，標正常。

**Accelerator**：中繼資料的區間、ID、資料都是 null，204,760 條全部標攻擊。

**切成片段**（超過 1 秒的空檔）：12 個正常錄製切成 30 段（`benign_anomaly` 3 段、`exercise_all_bits` 5 段、`idle_radio_infotainment` 2 段、`highway_street_driving_long` 12 段，其他各 1 段）；33 個攻擊錄製都沒有空檔，各 1 段。45 個檔都沒有時間戳倒退。

### 發現的問題（11/13 讀程式時發現；11/14 使用者選「修程式、不重跑」，已改）

| # | 問題 | 影響 | 處理（11/14） |
|---|---|---|---|
| 1 | **區間邊界的報文漏標**。時間戳約 11 億秒，float64 在這個大小只精確到約 0.24 微秒。`1110000042.009204 − 1110000000.0` 算出 42.00920391，比區間起點 42.009204 小，剛好在區間起點（或終點）的那條注入報文被當成區間外 | 33 個攻擊檔裡 22 個有，共 34 條（每個檔 1–2 條，例如 `max_speedometer_attack_1` 的第一條和最後一條注入報文）。只影響注入期間頭尾的窗口；11/14 實測：29 個窗口各多 1 條注入報文，標籤變的只有公開組 2 個；**測試組、驗證組的標籤和評估集完全沒變** | 第 93 行改成四捨五入到微秒，補測試 `test_injection_interval_boundary`。現有結果不重跑，理由見 `docs/steps/2.2-9-road-teacher.md` 最後一節 |
| 2 | 第 8 行說明寫「Fuzzing 區間內的報文都當攻擊」，程式（和 D37）只標資料全是 FF 的 | 只有說明文字錯，結果沒影響 | 已改說明文字 |
| 3 | 第 69 行註解說「少數紀錄有時間戳倒退」，實測 45 個檔都沒有 | 沒影響，排序只是防呆 | 註解改成「保險」，排序留著 |

### 誰呼叫它

- `teacher/run.py:79–83`：讀全部 ROAD、切分、做窗口（主題 3），快取放 `teacher-road/frames-cache/`。
- `scripts/teacher_road_check.py:27`：檢查切分結果。
- `scripts/teacher_road_lit_eval.py:130`：照文獻規則算分數（主題 13）。

### 為什麼這樣寫

| 做法 | 理由 | 依據 |
|---|---|---|
| 照中繼資料逐條標 | ROAD 的報文本來就沒有標籤，只給注入的區間、ID、資料 | ROAD readme；D37 |
| 欄位名稱兩種都接受 | readme 和實際檔案的名稱不一樣 | D37 |
| Fuzzing 只標全 FF 的 | 區間內還有正常行車的報文（8,570 條裡 7,978 條），全部當攻擊會把正常的也標成攻擊 | D37 |
| Accelerator 整段當攻擊、另外報 | 沒有注入報文，沒辦法逐條標；所以注入攻擊的平均只算 6 種 | D37 |
| 偽裝版跟注入版同一組 | 兩個版本是同一段錄製，區間外的報文一模一樣；分到不同組，就等於拿測試資料訓練 | D31 |
| 隔 1 秒就切 | `dataset.py:18`（`MAX_GAP_S`），空檔兩邊當不同次錄製 | POC 的 `split_at_gaps` |
| 快取成 `.npz` | 正常錄製有 2,400 萬條，每次讀文字太慢 | |

### 測試（`tests/test_teacher_road.py`）

| 測試 | 檢查什麼 |
|---|---|
| `test_read_log_and_injection_labels` | 自己造 20 條報文（ID 0D0、1A0 輪流）：第 11 條在區間內、被改了最後一個位元組；第 3 條在區間外也被改了。只有第 11 條標注入。Fuzzing 規則：區間內 6 條，資料符合的 5 條。Accelerator：全部 True |
| `test_injection_interval_boundary` | 11/14 補：時間戳約 10 億秒、注入報文剛好在區間終點 30.050109 秒（照 `correlated_signal_attack_1` 第 73964 條造的）。修正前這條會漏掉 |
| `test_category_and_labels` | 檔名轉種類；標籤號碼（`masq_reverse_light_on`＝12、6＝fuzzing） |
| `test_paired_blocks_and_masquerade_normals` | 注入版和偽裝版的第 k 塊放同一邊、偽裝版只留攻擊窗口（主題 3 再看） |

原本的測試區間邊界上沒有注入報文，所以測不出問題 1；11/14 補了上面的邊界測試。

### 自己驗證（在 repo 資料夾的 Git Bash 執行，只要 numpy）

```bash
uvx --python 3.11 --with numpy python -c "
import sys, json; sys.path.insert(0, 'src')
from pathlib import Path
from canfl.teacher import road
R = Path(r'C:/Users/asd45/data/can-fl/raw/road/road/attacks')
meta = json.loads((R/'capture_metadata.json').read_text(encoding='utf-8'))
name = 'max_speedometer_attack_1'
f = road.read_log(R/f'{name}.log')
m = road.injected_mask(f, meta[name], road.category(name)[0])
print(len(f), m.sum())
"
PYTHONPATH=src uvx --python 3.11 --with numpy --with pytest pytest tests/test_teacher_road.py -q
```

應該印出 `213397 2445`，測試 `4 passed`。

### 確認問題

1. `XXXXXXXXXXFFXXXX` 檢查的是第幾個位元組？為什麼要用 X？
2. 偽裝版比注入版少了哪些報文？為什麼兩個版本要分到同一組？
3. Fuzzing 的區間內有 8,570 條報文，為什麼只標 592 條？
