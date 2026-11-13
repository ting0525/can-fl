# 老師程式逐行導讀（2026-11-13 起）

使用者想自己弄懂老師（2.2）的每一段程式，Claude 照資料流動的方向一個主題一個主題講，逐行看。每個主題講完就補進這份筆記，之後寫論文的「實作」章節可以直接用。

- 分支：`2.2-teacher`。行號以 2026-11-13 的工作目錄為準（還沒提交），之後改程式行號會變。
- 不看 POC 時期 MOMENT 的程式（`moment.py`、`adapt.py`、`probe.py`、`explore.py`、`heads.py`、`anomaly.py`、`attribution.py`、`bench.py`、`chronos_embed.py`）。
- 每個主題的格式：比喻 → 這段在做什麼 → 逐行說明 → 真實資料走一遍 → 為什麼這樣寫 → 自己驗證 → 確認問題。

## 主題清單

| # | 主題 | 程式 | 狀態 |
|---|---|---|---|
| 1a | 讀 Car-Hacking 原始檔 | `teacher/poc_frames.py`、`teacher/text.py` 的 `Frames` | ✓ 11/13 |
| 1b | 讀 ROAD 原始檔和攻擊標籤 | `teacher/road.py` | |
| 2 | 報文寫成文字 | `teacher/text.py` | |
| 3 | 切資料、做窗口、抽驗證組和測試組 | `teacher/dataset.py`、`run.py` 的 `load`、`eval_sets` | |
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

## 1a 讀 Car-Hacking 原始檔（`src/canfl/teacher/poc_frames.py`，77 行）

**比喻**：收貨員。把廠商送來的兩種不同格式的貨單（正常檔、攻擊檔），抄成公司統一的表格（`Frames`），抄的時候順便檢查格式，有錯就停下來。

**這段在做什麼**：讀 Car-Hacking 的 5 個原始檔，每一條報文變成 5 個欄位：時間戳、ID、DLC、8 個位元組、是不是注入的。

### 統一的表格：`Frames`（`text.py:29–43`）

| 欄位 | 型別 | 內容 |
|---|---|---|
| `ts` | float64 | 時間戳（秒）。用 64 位元才保得住微秒：1,479,121,434.850202 有 16 位數 |
| `can_id` | uint16 | CAN ID。標準 ID 是 11 位元（最大 0x7FF），16 位元的整數放得下 |
| `dlc` | uint8 | 資料長度：這條報文有幾個位元組（0–8） |
| `data` | [N, 8] uint8 | 位元組。不滿 8 個的後面補 0，所以要另外記 `dlc` 才知道哪些是真的 |
| `injected` | bool | 是不是注入的假報文。正常檔全部是 False |

- `__len__`：報文有幾條。
- `__getitem__(slice)`：切一段出來，例如 `f[0:128]` 拿前 128 條，5 個欄位一起切。

### 逐行

| 行 | 內容 | 說明 |
|---|---|---|
| 1–8 | 說明文字 | 這是 D33 的「假的對方」：1.1 Car-Hacking 資料模組還沒做好，老師先直接讀原始檔；POC 的讀檔程式只讀時間戳和 ID（D06），所以另寫一支連位元組一起讀，不去改別的模組。兩種檔的格式寫在 `docs/data.md` |
| 10–14 | 載入 | `Path` 處理路徑、`numpy` 做陣列、`Frames` 是上面那個表格 |
| 16–22 | `FILES` | 5 種資料對應的檔名：正常、DoS、Fuzzy、假檔位（gear）、假轉速（RPM） |
| 25 | `_frames(ts, ids, dlcs, rows, inj)` | 把 5 個 Python 清單轉成 `Frames`；兩個讀檔函式共用 |
| 26 | `data = np.zeros((len(rows), 8), np.uint8)` | 先開一個「報文數 × 8」、全部是 0 的表 |
| 27–28 | `data[k, : len(r)] = r` | 每條報文有幾個位元組就填幾格，剩下的維持 0（DLC 5 的報文後 3 格是 0） |
| 29–35 | `Frames(...)` | 5 個欄位轉成上面說的型別 |
| 36–37 | `np.diff(f.ts) < 0` 就報錯 | 檢查時間戳由小到大。之後算「同一個 ID 的間隔」和切窗口都假設照時間順序 |
| 41–42 | `read_attack_csv`、5 個空清單 | 讀攻擊檔（DoS、Fuzzy、gear、RPM） |
| 43 | `open(..., encoding="ascii", newline="")` | 檔案只有英數字；`newline=""` 讓 Python 不自動改換行字元 |
| 44 | `for n, line in enumerate(f, 1)` | 一行一行讀，`n` 是行號（從 1 起算），報錯時用 |
| 45 | `line.rstrip("\r\n").split(",")` | 去掉行尾換行，用逗號切開 |
| 46 | `dlc = int(p[2])` | 第 3 欄是 DLC |
| 47–48 | 欄數要等於 `4 + dlc`，最後一欄要是 T 或 R，否則報錯並印出行號 | 4＝時間戳、ID、DLC、旗標；欄數會隨 DLC 變（`docs/data.md`：DLC 2 的列只有 2 個資料欄），所以旗標讀**最後一欄** `p[-1]`，不能固定讀第 12 欄 |
| 49 | `float(p[0])` | 時間戳 |
| 50 | `int(p[1], 16)` | ID 是十六進位文字，例如 `"0316"` → 790 |
| 52 | `[int(b, 16) for b in p[3 : 3 + dlc]]` | 第 4 欄起取 `dlc` 個，每個十六進位轉成 0–255 的整數 |
| 53 | `p[-1] == "T"` | T＝注入（True），R＝正常（False） |
| 57–58 | `read_normal_txt` | 正常檔是另一種格式（空白分隔、有欄位名稱） |
| 61 | `line.split()` | 用空白切（連續空白當一個） |
| 62–63 | 少於 7 段就跳過 | 正常檔最後一行被截斷、只剩時間戳（`docs/data.md`：原始檔本來就這樣） |
| 64 | `dlc = int(p[6])` | 第 7 段是 DLC 的數字 |
| 65–66 | 第 1、3、6 段要是 `Timestamp:`、`ID:`、`DLC:`，段數要等於 `7 + dlc`，否則報錯 | 確認格式沒有讀歪 |
| 67–70 | 時間戳 `p[1]`、ID `p[3]`、位元組 `p[7:]` | `p[4]` 那個 `000` 沒用到 |
| 71 | `injected` 全部 False | 正常檔沒有攻擊 |
| 74–76 | `read(raw_dir, kind)` | 對外的入口：正常檔用 `read_normal_txt`，其他用 `read_attack_csv` |

### 真實資料走一遍（11/13 在筆電上實際跑的）

正常檔第 1 行：

```
Timestamp: 1479121434.850202        ID: 0350    000    DLC: 8    05 28 84 66 6d 00 00 a2
```

切開後 15 段：`Timestamp:`、`1479121434.850202`、`ID:`、`0350`、`000`、`DLC:`、`8`、`05`…`a2`。DLC＝8，段數 7＋8＝15 ✓。結果：

| 欄位 | 值 |
|---|---|
| `ts` | 1479121434.850202 |
| `can_id` | 848（＝0x350） |
| `dlc` | 8 |
| `data` | [5, 40, 132, 102, 109, 0, 0, 162]（＝05 28 84 66 6d 00 00 a2） |
| `injected` | False |

截斷的最後一行 `Timestamp: 1479121941.287013` 只有 2 段，被跳過。

攻擊檔（RPM）第 1,709 行，一條注入的假轉速：

```
1478191030.966732,0316,8,45,29,24,ff,29,24,00,ff,T
```

12 欄＝4＋8 ✓，最後一欄 T。結果：ID 790（0x316）、DLC 8、位元組 [69, 41, 36, 255, 41, 36, 0, 255]、`injected` True。

DLC 5 的例子（`docs/data.md` 的範例行）：`1478195721.905736,02b0,5,ff,7f,00,05,49,R` → 9 欄＝4＋5 ✓，位元組 [255, 127, 0, 5, 73, 0, 0, 0]，後 3 格是補的 0，`dlc` 記 5。

### 誰呼叫它

- `teacher/dataset.py:40`、`50`：切資料時讀 5 個檔（主題 3）。
- `scripts/teacher_token_count.py:70`：11/06 量一條報文幾個詞元時用過。

### 為什麼這樣寫

- **另寫一支、不改 POC 的讀檔程式**：模組化（D33），1.1 做好、匯出報文檔之後，老師改讀報文檔，這支就不用了。
- **格式錯就停下來，不默默略過**：讀歪一欄，後面所有東西都會錯，寧可報錯。
- **補 0 但另外記 DLC**：用固定 8 欄的陣列比較好算；寫成文字時（主題 2）照 DLC 只寫真的位元組。

### 自己驗證（在 repo 資料夾的 Git Bash 執行，只要 numpy）

```bash
uvx --python 3.11 --with numpy python -c "
import sys; sys.path.insert(0, 'src')
from pathlib import Path
from canfl.teacher import poc_frames as pf
f = pf.read(Path(r'C:/Users/asd45/data/can-fl/raw/car-hacking'), 'normal')
print(len(f), [hex(x) for x in f.can_id[:3]], f.data[0], f.injected.any())
"
```

應該印出：報文總數、`['0x350', '0x2c0', '0x430']`、`[  5  40 132 102 109   0   0 162]`、`False`。

### 確認問題

1. 攻擊檔的旗標為什麼讀 `p[-1]`，不直接讀第 12 欄？
2. DLC 5 的報文，`data` 那一列後面 3 格是什麼？為什麼還要另外記 `dlc`？
