# v2 流程報告獨立審查紀錄

- 審查日期：2026-11-26
- 審查對象：`v2/src/body.html`、`v2/src/app.js`、`v2/src/style.css`、`v2/build_v2.py`、`v2/index.html`、`v2/artifact.html`、`v2/trace_extra.py`、`v2/evidence-extra.json`、`v2/README.md`
- 對照基準：第一版 `../report-template.html`（第 21–48 行靜態文字、第 53–130 行 JS、第 54–59 行插入文字）、`../index.html`（瀏覽器實際畫面）、`../build_report.py`、`../evidence.json`
- 本審查只新增這份檔案；沒有改動 v2 報告檔、第一版檔案、專案程式、原始資料或權重，也沒有跑模型、GPU 或 WSL。

## 1. 結論

內容與第一版一致、畫面上的數字全部正確（18 章文字與 34 個完整輸出區塊逐一比對沒有遺漏，72 項數字獨立驗算全過），但有 **5 項必須修正**：6 個章節的播放動畫實際上看不到、第 06 章與第 10 章在手機（第 06 章另含 961～1100 px）版面壞掉、報告模式第 10 章「播放動畫」沒有作用、下載的完整資料少了第一版的 `report` 欄位。

## 2. 修正清單

截圖檔名都在 `C:\Users\tim\AppData\Local\Temp\claude\e4de8d65dda11b89\06dbb948-7730-4aad-86de-b10d1de2fc77\scratchpad\flow\review2-shots\`（暫存資料夾）。標「已注入驗證」的改法，是在測試頁面臨時注入 CSS 或移除行內樣式後重新量測過，沒有改檔案。

### 2.1 必須修正（5 項）

#### M1　6 個播放鈕按了幾乎看不到動畫（00、02、04、07、08、11）

- **位置**：`v2/src/app.js` 的 `const replay = (el) => {`（第 20–25 行），以及 `v2/src/style.css` 的 `.prep` 規則：`.film.prep .cell`、`.prep .byte .dc`、`.prep .conv .to`、`.prep .blk`、`.prep .segcol`、`.prep .toks.split .tok`、`.prep .padbar .tk`。
- **問題**：`replay()` 先加 `.prep`（隱藏狀態），兩個 animation frame 後移除，讓元素依序出現。但元素在 `.prep` 狀態仍套用自己的 `transition` 與 `transition-delay`，還沒變成隱藏，`.prep` 就被移除，延遲中的轉場被取消，畫面幾乎不動。受影響的按鈕：00「播放兩筆報文的變化」、02「播放字串 → 數值」（右欄數值與 bytes 下方的十進位）、04「播放分組」、07「播放分段」、08「播放拆分」、11「播放一次推論」中的 PAD 長條（流程方塊亮燈正常）。報告模式換頁自動播放這幾章也一樣沒效果。使用者要求的「用動畫呈現資料的前後變化」在這 6 章沒有做到。
- **依據**：headless Edge 1440 px，按下後 40／120／250／450／700／1000／1500／2200 ms 截取目標區塊，與按下前比較，數字是變化的像素數：

  | 動畫 | 現況 | 注入修法後 |
  |---|---|---|
  | 07 分段 `#segs4` | 每個時間點都是 0 | 40 ms 26,162 → 700 ms 0 |
  | 11 PAD 長條 `#padrows` | 每個時間點都是 0 | 40 ms 66,236 → 450 ms 0 |
  | 04 分組 `#blockgrid` | 只有 40 ms 3,683，之後 0 | 40 ms 106,331 → 1000 ms 0 |
  | 00 總覽表 `#filmGrid` | 最多 5,523（只有第一欄閃一下） | 40 ms 21,019 → 1000 ms 0 |
  | 08 拆分 `#token-cases` | 最多 552 | 40 ms 10,731 → 1000 ms 0 |
  | 02 換算 `#vis-frames .grid2` | 最多 3,148 | 40 ms 7,980 → 1000 ms 0 |

  其他用 `later()` 逐步改樣式的動畫（01、03、05、06、09、10、11 流程、12、13、14、15、16）都正常。對照截圖：`frame-blocks-450.png`（現況，450 ms 時跟播放前一樣）、`frame-fix-blocks-450.png`（修法後，450 ms 時約一半已上色）。
- **改法**：`v2/src/style.css` 在 `[hidden] { display: none !important; }` 的下一行加入：

  ```css
  .prep, .prep * { transition: none !important; }
  ```

  `.prep` 期間不做轉場、元素立刻隱藏；移除 `.prep` 時才用元素原本的 transition-delay 依序出現。已注入驗證（上表右欄），播完都回到原狀。

#### M2　第 06 章換算列在手機與 961～1100 px 寬度被擠成一兩個字一行

- **位置**：`v2/src/style.css` 的
  `.conv-rows { display: grid; grid-template-columns: minmax(0, 1fr) auto minmax(0, auto); gap: 6px 12px; align-items: center; font-size: 13.5px; }`
  與 `.conv-rows .to { font: 700 14px/1.4 var(--font-mono); white-space: nowrap; }`
- **問題**：右欄（`.to`）不能換行，把左欄「原本的數值」擠到 18～41 px，`[32, 101, 22, 2, 8, 9, 117, 100]`、`10.416985 ms` 變成一兩個字一行，單格高到 597 px，兩筆報文的換算完全不能讀。961～1100 px 是筆電小螢幕與平板橫放的常見寬度（兩欄並排、旁邊有目錄）。
- **依據**：量測左欄寬度：320 px → 18、390 px → 29、961 px → 18、1024 px → 41、1180 px → 119、1280 px → 148（正常）。截圖 `mz390-textcases.png`、`t1024-text.png`。
- **改法**：把上面兩行換成

  ```css
  .conv-rows { display: grid; grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr); gap: 6px 12px; align-items: center; font-size: 13.5px; }
  .conv-rows .to { font: 700 14px/1.4 var(--font-mono); overflow-wrap: anywhere; }
  ```

  並在 `@media (max-width: 640px) {` 區塊內加

  ```css
    .conv-rows { grid-template-columns: minmax(0, 1fr); gap: 2px; }
    .conv-rows .op::after { content: " ↓"; }
    .conv-rows .to { margin-bottom: 8px; }
  ```

  已注入驗證：390 px 左欄 294 px、1024 px 左欄 117 px（數值分 2～3 行），整頁沒有水平溢出（`fix1024-text.png`）。

#### M3　第 10 章遮蓋格子在手機上文字疊在一起

- **位置**：`v2/src/app.js` 的 `<div class="mgrid" id="mask-grid" style="grid-template-columns:repeat(16,minmax(0,1fr))"></div>`
- **問題**：行內樣式蓋掉 `style.css` 在 ≤640 px 改成 8 欄的規則，手機上仍是 16 欄：390 px 每格 18×14 px、320 px 每格 13×11 px、600 px 每格 31×25 px。格內的報文編號和 CAN ID 疊在一起，看不出哪 5 筆被抽中。第 05、14 章同樣的格子在手機是 8 欄，正常。
- **依據**：量測 `#mask-grid` 的 grid 欄數為 16；截圖 `mz390-maskgrid.png`。
- **改法**：拿掉行內樣式（`.mgrid` 本來就是桌面 16 欄、手機 8 欄）：

  ```html
  <div class="mgrid" id="mask-grid"></div>
  ```

  已注入驗證：390 px 變 8 欄、每格 38×31 px，清楚可讀（`fix390-maskgrid.png`）；桌面仍是 16 欄。

#### M4　報告模式第 10 章：「播放動畫」、P 鍵、換頁自動播放都沒有作用

- **位置**：`v2/src/app.js` 的 `const playKeyOf = (ch) => { const b = ch.querySelector('[data-play]'); return b ? b.dataset.play : null; };`。第 10 章的按鈕 `<button class="play" id="mask-toggle" ...>` 沒有 `data-play`，所以 `PLAY.mask` 永遠不會被叫到。
- **問題**：報告時翻到第 10 章，按下方「播放動畫」或 P 鍵都沒反應，也不會自動播放；README 寫「換頁時會自動播放」「P 重播這一章的動畫」。
- **依據**：報告模式翻到「11 / 18」（第 10 章），按 P、再按「播放動畫」後，`#mask-toggle` 的 `aria-pressed` 仍是 `false`（截圖 `present-mask.png`）。
- **改法**：`v2/src/body.html` 第 10 章的 section 加 `data-autoplay`：

  ```html
  <section class="chapter slide" id="mask" data-title="整筆遮蓋與答案" data-step="10" data-stage="02 模型輸入" data-autoplay="mask">
  ```

  `v2/src/app.js` 的 `playKeyOf` 換成：

  ```js
  const playKeyOf = (ch) => { if (ch.dataset.autoplay) return ch.dataset.autoplay; const b = ch.querySelector('[data-play]'); return b ? b.dataset.play : null; };
  ```

  不要直接在 `#mask-toggle` 加 `data-play`：它已經有自己的 click 事件，全頁的 `[data-play]` 處理會再跑一次 `PLAY.mask`，等於切兩次。

#### M5　「下載完整實跑資料」少了第一版的 `report` 欄位

- **位置**：`v2/build_v2.py` 的 `d["near"] = ex["near"]` 之前。
- **問題**：第一版 `build_report.py` 會在內嵌資料加 `report`（scope、inference、real_outputs、teaching_only，標明哪些是實跑、哪些是教學示意），下載按鈕存下來的就是這份資料。v2 沒有這個欄位，完整輸出少了一段原版內容。畫面上看不到，只影響下載的 JSON。
- **依據**：兩版頁面的 `Object.keys(window.reportState.data)`：第一版結尾是 `'blocks', 'code', 'report'`；v2 結尾是 `'blocks', 'code', 'near', 'segment_start_ts'`。第一版內容見 `../build_report.py` 第 24–29 行。
- **改法**：在 `d["near"] = ex["near"]` 前加（字串照抄第一版）：

  ```python
  d["report"] = {
      "scope": "ROAD v2 / ModernBERT seg4 / 2026-11-21 snapshot",
      "inference": "CPU FP32 evaluation of existing historical v1 mb15-seg4; no training or optimizer update",
      "real_outputs": ["original source lines", "read_log arrays", "v2 block assignment", "128-row window",
                       "message_text", "4 segments", "tokenizer IDs and offsets", "character/message map", "fixed-seed masks",
                       "PAD/attention", "historical checkpoint forward probabilities/NLL", "8-group message scores/top5"],
      "teaching_only": ["gradient-update animation", "validation-loss example", "threshold slider and ROC/AUC 4-window example"],
  }
  ```

  修完重跑 `python -I build_v2.py`。

### 2.2 建議修正（9 項）

#### S1　總覽「兩筆報文在每一步的樣子」在所有桌面寬度都切掉最後一欄

- **位置**：`v2/src/style.css` 的 `.film-grid { display: grid; grid-template-columns: 64px repeat(8, minmax(136px, 1fr)); min-width: 1180px; }`
- **問題**：章節最寬 1,120 px（表格可用約 1,114 px），表格最小 1,180 px，任何桌面寬度都得橫向捲動：1440 px 藏 66 px（「14 報文分數」只露一半）、1366 px 藏 140 px（整欄看不到）、1280 px 藏 226 px。
- **依據**：量測 `.film-scroll` 的 scrollWidth／clientWidth：1600 px → 1180／1118、1440 → 1180／1114、1366 → 1180／1040、1280 → 1180／954。截圖 `overview.png`。
- **改法**：

  ```css
  .film-grid { display: grid; grid-template-columns: 56px repeat(8, minmax(108px, 1fr)); min-width: 920px; }
  ```

  已注入驗證：1280 px（954／954）、1440 px（1114／1114）整張放得下；手機仍可左右滑動。

#### S2　手機上 4 張圖的字小到看不見

- **位置**：`v2/src/app.js` 產生的 `#gapSvg`（03）、`#lossSvg`（12）、`#valSvg`（13）、`#topSvg`（14）；`v2/src/style.css` 的 `.chart { width: 100%; height: auto; display: block; overflow: visible; }`
- **問題**：390 px 手機上 SVG 被縮成 328 px 寬，寬 1,000 的時間軸與排序圖字約 3.8 px、寬 760 的約 5 px；時間軸上的「Δt ≈ …」「原檔第 … 行」「15 秒塊邊界…」都讀不到。
- **依據**：量測 4 張 SVG 在 390 px 的寬度都是 328 px；截圖 `m-segment.png`、`mz390-topsvg.png`。
- **改法**：在 `@media (max-width: 640px) {` 區塊內加

  ```css
    #gapSvg, #topSvg { min-width: 820px; }
    #lossSvg, #valSvg { min-width: 560px; }
    #vis-loss > div:last-child, #vis-val > div:last-child { overflow-x: auto; }
  ```

  `#gapSvg`、`#topSvg` 外層本來就是 `overflow-x:auto`，加最小寬度後可以左右滑動閱讀。已注入驗證：整頁沒有水平溢出。

#### S3　程式碼字型的連字把運算子顯示成別的符號

- **位置**：`v2/src/style.css` 的 `--font-mono: "JetBrains Mono", "Cascadia Mono", Consolas, "Noto Sans TC", monospace;`
- **問題**：JetBrains Mono 預設開連字：「看原始程式」裡 `y = lab != 0` 顯示成「≠」，`-> Frames`、`-> dict` 顯示成長箭頭；第 16 章說明框的 `roc_auc_score(labels != 0, scores)` 也顯示成「≠」。第一版（Consolas）是照原字元顯示。不熟 Python 的人會以為程式碼寫的是 ≠。
- **依據**：截圖 `zoom-code-metrics.png`（metrics.py 第 15、22 行）、`zoom-code-read.png`（road.py 第 54 行）、`auc.png`；`getComputedStyle(code).fontVariantLigatures` 為 `normal`。
- **改法**：`v2/src/style.css` 加

  ```css
  code, pre, .mono, .codeblock, .term, .sum, .chart text, .tok, .ch, .mc, .sc, .selout, .lines-mini, .fmt-line, .conv, .conv-rows { font-variant-ligatures: none; font-feature-settings: "calt" 0, "liga" 0; }
  ```

  已注入驗證：`fontVariantLigatures` 變成 `none`。

#### S4　第 14 章「外框標出最高5筆」在淺色模式找不到外框

- **位置**：`v2/src/style.css` 的 `.sc.top { box-shadow: inset 0 0 0 2px var(--mask); }`
- **問題**：新版把 128 格改成熱度色（分數越高越粉紅），最高 5 筆的外框也是同一種粉紅，跟 #69、#73（3.26）等高分格幾乎一樣。說明文字寫「外框標出最高5筆」，卻看不出是哪 5 格（第一版是淺底＋深紅外框，很清楚）。
- **依據**：截圖 `zoom-scoregrid.png`。
- **改法**：

  ```css
  .sc.top { box-shadow: inset 0 0 0 2px var(--ink), 0 0 0 1px var(--ink); }
  ```

  已注入驗證：#42、#45、#83、#89、#107 外框清楚（`fix1440-scoregrid.png`），深色模式下 `--ink` 是淺色，一樣明顯。

#### S5　附錄「來源與重現」的 v2 補充句不完整

- **位置**：`v2/src/app.js` 的 `這一版的呈現由 <code>v2/build_v2.py</code> 以同一份 <code>evidence.json</code> 組成。`
- **問題**：前一句（照抄第一版）寫「build_report.py將evidence.json與模板組成此單檔HTML」，在 v2 頁面上「此單檔HTML」已經不是它組的；補充句也沒提到 01 的原始檔片段與 03 的時間軸來自 `v2/evidence-extra.json`。
- **改法**（第一版原句不動，只換補充句）：

  ```html
  上一句是第一版的做法；這一版由 <code>v2/build_v2.py</code> 以同一份 <code>evidence.json</code> 組成，01 的原始檔片段與 03 的時間軸另由 <code>v2/trace_extra.py</code> 唯讀讀取原始檔第 1 行與第 71,700～71,760 行（<code>v2/evidence-extra.json</code>，產生時核對過原檔 SHA-256）。
  ```

#### S6　第一版的重現說明與審查紀錄從頁面上點不到

- **位置**：`v2/src/body.html` 的 `<a href="README.md">使用與重現說明</a><a href="review-v2.md">獨立檢查紀錄</a>`
- **問題**：第一版連到第一版的 `README.md`（trace_report.py、qa_report.py 的重現步驟）與 `review.md`（第一版內容審查與兩項內容修正）。v2 改連 v2 自己的 README 與這份紀錄後，第一版那兩份點不到了；v2 的內容沿用第一版，第一版的審查仍是內容正確性的依據。
- **改法**：

  ```html
  <a href="README.md">使用與重現說明</a><a href="review-v2.md">獨立檢查紀錄</a><a href="../README.md">第一版重現說明</a><a href="../review.md">第一版內容審查</a>
  ```

  這些連結都在 `.row.local-only` 內，artifact 版仍會隱藏。

#### S7　列印／存成 PDF：總覽表只印出一半、下拉選單和滑桿照印

- **位置**：`v2/src/style.css` 的 `@media print {` 區塊。
- **問題**：列印時 `.film-scroll` 仍是捲動容器，A4 寬度只印出 01～08 欄的一部分，10、11、14 欄沒印出；09、11、14 章的下拉選單與 15 章的滑桿照印（第一版列印時隱藏 button／select／input）。v2 印出 35 頁（第一版 21 頁，多的是新圖，屬合理）。
- **依據**：列印媒體模擬（720 px）`.film-scroll` scrollWidth 1180／clientWidth 686；截圖 `print-v2-overview.png`；Chromium 產生的 `print-v2.pdf`。
- **改法**：在 `@media print {` 區塊內加

  ```css
    .film-scroll { overflow: visible; }
    .film-grid { min-width: 0; grid-template-columns: 36px repeat(8, minmax(0, 1fr)); }
    .film-grid > div { padding: 6px; }
    .film-grid .cell, .film-grid .fh, .film-grid .fh i { font-size: 9px !important; }
    select, input[type="range"] { display: none !important; }
  ```

#### S8　noscript 提示的檔案位置

- **位置**：`v2/src/body.html` 的 `完整資料也保存在 evidence.json。`
- **問題**：第一版寫「同資料夾的 evidence.json」；v2 刪掉「同資料夾的」，但 v2 的 evidence.json 在上一層，讀者不知道去哪找。
- **改法**：`完整資料也保存在上一層資料夾的 evidence.json。`

#### S9　`v2/README.md` 要更新

- 第 5 行「數字全部來自同一份 `../evidence.json`」改成：「數字來自同一份 `../evidence.json`；只有 01 的原始檔片段與 03 的時間軸另外讀原始檔第 1 行與第 71,700～71,760 行（`evidence-extra.json`，產生時核對過原檔 SHA-256）。」
- 「呈現上加了什麼」表格補上目前沒寫到的變動（可直接接在表格最後）：

| 加的東西 | 在哪裡 | 用的資料 |
|---|---|---|
| `make_blocks()`、`make_windows()`、tokenizer、`encode() → Seq` 函式輸出卡片 | 04、05、08、09 | 原有 |
| 空格改用底線框符號，註解補「（tokenizer 內部寫成 Ġ）」；字元對照表的上排／下排說明移到圖上方 | 08、09 | — |
| 格子內顯示 CAN ID、組別 g0～g7；TP／FP／TN／FN 加中文說明 | 05、10、14、15 | 原有 |
| 附錄補 v2 建置說明；「使用與重現說明」「獨立檢查紀錄」改連 v2 的 README 與 review-v2.md | 17 | — |
| A、B 配色改為琥珀／青藍；頁面標題改為「CAN → ModernBERT 流程報告」 | 全頁 | — |
| 下載的 JSON 另含 `near`、`segment_start_ts` | 全頁 | `evidence-extra.json` |

- 修完 M1、M4 後，「每章的播放鈕會從前播到後」與「P 重播這一章的動畫」才對所有章成立；修完 M5 可補一句「下載的 JSON 與第一版欄位相同（含 `report`），另加 `near`、`segment_start_ts`」。

### 2.3 可以更好（15 項）

- **C1　03 時間軸標籤被虛線穿過**：「A · 第 71,748 行」正好壓在 15 秒塊邊界的虛線上（`zoom-gapsvg.png`）。`app.js` 的 `brk()` 裡，在 `const nearRight = xb2 > Wd - R - 90;` 後加 `const nearB = !nearRight && Math.abs(xb2 - xb) < 70;`，最後一個 `<text>` 改成 `x="${nearRight ? xb2 + 6 : nearB ? xb2 + 8 : xb2}"`、`text-anchor="${nearRight ? 'end' : nearB ? 'start' : 'middle'}"`（`xb` 是同一區塊前面算好的邊界 x 座標）。
- **C2　12 章機率→NLL 曲線左上角被壓平**：曲線從 p = 0.28 開始，但 y 軸上限 1.2（−ln 0.28 = 1.27），p 在 0.28～0.30 之間畫成一段水平線。`for (let k = 0; k <= 200; k++) { const p = 0.28 + (0.72 * k) / 200;` 改成 `const p0 = Math.exp(-ymax); for (let k = 0; k <= 200; k++) { const p = p0 + ((1 - p0) * k) / 200;`。B 的 13 個點都在範圍內（NLL 最大 0.3392），不受影響。
- **C3　04 函式名稱**：點選結果寫 `make_blocks()[2] →`，但證據是 `trace_report.py` 第 33 行直接呼叫 `road._make_blocks_v2(segs, seed=0)` 產生的，「看原始程式」顯示的也是 road.py:218 的 `_make_blocks_v2`。建議 `make_blocks()[${i}] →` 改成 `_make_blocks_v2()[${i}] →`。
- **C4　08 卡片標題**：`tokenizer(texts[0])` 與實際呼叫 `tok(texts[c : c + ENCODE_CHUNK], return_offsets_mapping=True, add_special_tokens=True)` 不同，且 `tokens` 欄是 `convert_ids_to_tokens` 換回的字串，不是 tokenizer 的輸出欄位。建議 `app.js` 的 token-output 那一行改成：

  ```js
  return oc('tok(texts[0], return_offsets_mapping=True)', `第一段的第 ${ii[0]}～${ii.slice(-1)[0]} 個 token（tokens 欄由 convert_ids_to_tokens 換回字串）`, jhtml({ input_ids: ii.map((i) => S.ids[i]), tokens: ii.map((i) => S.tokens[i]), offset_mapping: ii.map((i) => S.offsets[i]) }), badge(c));
  ```
- **C5　寫死的「13」**：body.html `逐個看 13 個 token`、app.js 的 `'13 個被遮 token'`（左側面板與總覽表兩處）、`報文 B 的 13 個被遮 token`（12 章說明與 aria-label）。數字正確（已驗算 B 有 13 個被遮 token），但建議改用 `bt.length`，避免日後重建證據時不一致。
- **C6　報告模式兩種頁碼並存**：頂端顯示「10 / 17」（章號），下方顯示「11 / 18」（第幾頁）。建議加 `body.present .progress .lbl { display: none; }`，保留第一版的「n / 18」。
- **C7　格子裡的 CAN ID 容易跟 B 的十進位 ID 搞混**：05、10 章格內寫十六進位（例如 `354` 是 0x354），但 02、06 章 B 的十進位 ID 也是 354（0x162），不熟的人會以為 B 出現好幾次。05 章圖例 `格子裡是 CAN ID（十六進位），點任何一格看那筆報文` 可改成 `格子裡是 CAN ID（十六進位；例如 354 是 0x354，不是報文 B 的十進位 354），點任何一格看那筆報文`。
- **C8　05 窗口條紋是示意**：條紋約 6 px 一格，1440 px 時約 178 格，但第 2 塊實際有 280 個完整窗口（35,864 ÷ 128）。建議說明 `黑框是本例窗口` 後面加 `（條紋為示意，不是實際窗口數）`。
- **C9　10 章抽籤閃爍用 `Math.random()`**：停下來的 5 筆是 seed 0 的實際結果，但閃爍本身不是程式的抽法。建議在「第一段抽中：…」後加 `（閃爍只是示意，最後亮起的 5 筆是固定 seed 0 實際抽中的）`。
- **C10　14 章分數格白字對比偏低**：分數超過最高分約 54% 的 19 格用白字疊在中等粉紅上（約 2.5:1）。`color:${pct > 45 ? '#fff' : 'var(--ink)'}` 的 45 改 62。
- **C11　總覽表先出現空格符號**：00 的 tokens 欄已經出現底線框空格符號，說明要到 08 章才有。建議總覽說明 `兩筆報文在每一步的樣子。點欄位標題可以跳到那一章。` 後面加 `tokens 欄的 <span class="mono"><span class="sp" aria-hidden="true"></span></span> 是空格。`
- **C12　手機上「複製」被擠成直排**：`m2-frames.png` 中卡片標題右側的「複製」變成上下兩字。`.copy` 加 `white-space: nowrap; flex: none;`。
- **C13　13 章驗證圖用了 B 的顏色**：「best」空心圓與「best＝第200次」用青藍（報文 B 的顏色），容易聯想到 B。`.chart .best` 的 `stroke: var(--b)` 改 `var(--ink)`，標籤的 `class="fb"` 改 `class="lbl-strong"`。
- **C14　03 章可以補一張函式輸出卡片**：第一版這章也沒有 JSON 輸出；為符合「每一步都有像 function 的輸出」，可在 `gap-cases` 後加一張 `_split()` 卡片，只用現有證據：`{"name": "ambient_dyno_drive_basic_long#0", "len(frames)": 2991272, "gaps[71747]（A）": 10.416984558105469, "gaps[71755]（B）": 19.977807998657227}`（`capture.segments[0]`、`selected[0].gap`、`selected[1].gap`；索引 = 窗口 start 71,747 + 窗口內編號）。
- **C15　12 章說明的位置**：「上方實測是四段教學 batch 的 eval loss…」現在接在「報文 B 的 13 個 token」圖下面，「上方」容易被理解成指那張圖。文字不改，把 `#loss-formula` 移出 `#vis-loss`、放在說明之前，B 的圖放在說明之後即可。

## 3. 新版多出的呈現元素清單

沒有需要拿掉的元素；以下全部建議保留，有問題的已在第 2 節列出改法。

| 章 | 新增的呈現 | 判斷 | 理由 |
|---|---|---|---|
| 全頁 | 左側「兩筆報文目前的樣子」面板 | 保留 | 18 章的值都逐章讀出核對過；隨時看到 A、B 的變化，符合「追蹤兩筆真實報文」。手機版只在目錄抽屜裡看得到 |
| 全頁 | 頂端進度條「NN / 17」 | 保留 | 報告模式時與「n / 18」並存，見 C6 |
| 全頁 | 深淺色切換、目錄分組標題、手機目錄抽屜 | 保留 | 純呈現；分組名稱取自第一版總覽的四個階段 |
| 全頁 | 報告模式「播放動畫」鈕、P 鍵、換頁自動播放 | 保留 | 修 M4 後各章一致 |
| 全頁 | 函式輸出卡片與「複製」鈕、JSON 上色、程式行號與上色 | 保留 | 符合「像 function 一樣的輸出」；連字見 S3 |
| 00 | 四階段卡片可點到對應章 | 保留 | 文字同第一版 |
| 00 | 「兩筆報文在每一步的樣子」8 欄表＋播放 | 保留 | 最直接呈現前後變化，數字全對；修 M1、S1、S7 |
| 01 | 原始檔第 71,744～71,760 行片段，A、B 兩行亮起 | 保留 | 真實原始行；A、B 兩行與 evidence 逐字相同 |
| 01 | 欄位拆解（時間戳（秒）／介面／CAN ID／8 個 payload bytes）＋動畫 | 保留 | 欄位名與第一版導言「時間戳、介面、CAN ID 與 8 個 payload bytes」一致 |
| 02 | 字串→數值換算列（去掉括號 float()、int(·, 16)、ROAD 讀取器、讀入時、bytes.fromhex()）、bytes 下方十進位 | 保留 | 與 road.py 第 54–81 行逐項對得上；修 M1 |
| 03 | 同 ID 間隔時間軸（第 71,705～71,757 行、15 秒塊邊界「左邊第 1 塊，右邊第 2 塊」）＋掃描動畫 | 保留 | 邊界位置與塊號已驗算，是第一版「先前同ID報文位於本窗口與本15秒塊之前」的圖解；修 S2、C1 |
| 04 | 分組播放、點選結果前綴 `make_blocks()[i] →`、每塊提示「約第 X–Y 秒」 | 保留 | 秒數由塊號 × 15 推得；名稱見 C3；修 M1 |
| 05 | 第 2 塊窗口條紋、格內 CAN ID、切窗口動畫、`make_windows()` 卡片 | 保留 | `make_windows` 與 dataset.py 第 31 行一致；條紋見 C8、ID 說明見 C7 |
| 06 | 欄位格式換算列（:04x、各 :02x、四捨五入） | 保留 | 與 text.py 第 64–84 行一致；修 M2 |
| 07 | 4 段 × 32 條細線、段 0 前 10 行字串 | 保留 | 修 M1 |
| 08 | 拆分動畫、tokenizer 輸出卡片（input_ids／tokens／offset_mapping） | 保留 | 數值全對；標題見 C4；修 M1 |
| 09 | 依序對照動畫、Seq 卡片直接展開 | 保留 | 內容同第一版展開區 |
| 10 | 格內 CAN ID、圖例、抽籤閃爍＋翻牌 | 保留 | 修 M3；閃爍說明見 C9 |
| 11 | PAD 長條動畫、22 層推論流程動畫、「逐個看 13 個 token」、hidden 前 8 維色塊 | 保留 | 層數與 hidden 取自 model_config；修 M1；13 寫死見 C5 |
| 12 | 報文 B 的 p→NLL 圖＋動畫、梯度累積進度條 | 保留 | 只用第 11 章同一批數值，沒有新數字；見 C2、C15 |
| 13 | 「保存規則」折線圖＋動畫 | 保留 | 照表上的教學數字，圖上另標「數字是教學示意」；配色見 C13 |
| 14 | 分數格熱度色、128 個分數由高到低長條圖＋動畫、組別 g0～g7 | 保留 | 數值全對；外框修 S4；白字見 C10 |
| 15 | 門檻掃描動畫、TP／FP／TN／FN 中文說明 | 保留 | 例題與第一版相同，說明正確 |
| 16 | ROC 畫線動畫 | 保留 | 曲線、面積、紅點與第一版相同 |
| 17 | 「附錄」小標、v2 建置補充句、連結改指 v2 | 保留（要改） | 見 S5、S6 |
| 下載 | JSON 多 `near`、`segment_start_ts` | 保留 | 時間軸的資料來源，宜在 README 說明（S9） |

## 4. 核對過沒問題的

### 4.1 逐章內容比對

- **方法**：第一版 `../index.html` 與 v2 `index.html` 都用 headless Edge 1440 px 開啟，抓每章所有文字節點（含收合區塊、下拉選項、SVG 文字），正規化空白與空格符號後，檢查第一版的每個文字節點是否出現在 v2 同一章；`<pre>` 與程式碼區塊共 34 個逐一比對。
- **結果**：18 章的標題、tag、導言、說明、註解、3 段「報告時可以這樣說」、所有表格列（12 章設定表 6 列、13 章保存規則 4 列、15 章資料角色 4 列、16 章配對表 4 列、17 章名詞對照 10 列、17 章兩份清單 5／6 項）、互動與 34 個完整輸出區塊（Frames 128 筆、window_lines 128 行、第一段完整字串、Seq、兩筆的 IDs／msg、forward 255 個 token、128 筆分組分數、17 段原始程式、原始程式 SHA-256）在 v2 都找得到，內容相同。
- 第一版用 JS 插入的文字（template 第 54–59 行：03 章註解開頭、15 章表格兩格、08 章 BPE 說明、17 章名詞對照）都已直接寫進 `body.html`，位置與第一版相同。
- **原版有、新版缺**：只有下載 JSON 的 `report` 欄位（M5）、第一版 README／review 連結（S6）、noscript 的「同資料夾的」（S8）。

### 4.2 措辭或位置有調整、意思不變（可接受）

| 位置 | 第一版 | v2 |
|---|---|---|
| 08 註解 | 表中的 ␠ 是方便閱讀的空格標記，↵ 是換行 | 空格標記改成 CSS 畫的底線框，並補「（tokenizer 內部寫成 Ġ）」，說明正確 |
| 08／09／10 token 方塊、11 下拉選單 | 空格都顯示為 ␠ | 方塊用底線框；11 章下拉選單用 ␣（兩種符號並存，意思相同） |
| 09 字元對照 | 下方小字「上排小字是整段文字的位置，下排是報文標籤。」；每格下排寫「msg 0」 | 移到圖上方「字元對照表：上排小字是整段文字的位置，中間是字元，下排是報文標籤（msg）」；每格下排只寫「0」 |
| 09 Seq 輸出 | 收在「兩筆報文在 Seq 裡的完整 IDs 與 msg 對照」展開區 | 直接顯示兩張卡片「報文 A／B 在 Seq 裡的完整 IDs 與 msg 對照」 |
| 02 Frames 輸出 | 每筆一張面板（含報文標題）＋ JSON | 函式輸出卡片「read_log() 回傳的 Frames 中，報文 A 那一筆」，報文標題在上方換算圖 |
| 15 混淆矩陣 | TP 1／FP 0／TN 2／FN 1 標籤 | 四格大數字＋「TP 抓到的攻擊」等說明，數字相同 |
| 12 loss 公式 | 一行（換行被瀏覽器合併） | 兩行，文字相同 |
| JSON 與程式碼排版 | 每個數字一行；行號寫在文字裡 | 數字陣列一行並上色；行號另欄顯示；內容相同 |
| 頁面標題 | 從 CAN 報文到異常偵測｜ModernBERT 流程報告 | CAN → ModernBERT 流程報告（claude.ai 需要短標題，可接受） |
| A、B 配色 | A 青綠、B 橘 | A 琥珀、B 青藍 |
| 17 連結 | `README.md`、`review.md`（第一版） | `v2/README.md`、`review-v2.md`（見 S6） |
| noscript | 同資料夾的 evidence.json | evidence.json（見 S8） |

### 4.3 數字驗算（`verify_numbers.py`，72 項全部通過）

- A、B 原始行與行號 71,748／71,756、相距 8 筆、2,991,272 筆、1 個連續片段。
- 時間戳、CAN ID 14／354（0x00E／0x162）、payload、DLC 8；read_log 換算（float、int(·, 16)、bytes.fromhex）。
- 上一筆同 ID：第 71,721 行（1110000029.989712）／第 71,709 行（1110000029.985088），中間沒有其他同 ID 報文；Δt 10.416985／19.977808 ms，文字間隔 10／20；用 `evidence-extra.json` 的鄰近時間戳重算窗口前 13 列中的 11 列 gap，與 evidence 一致。
- 15 秒塊：84 塊（public 13、val 4、local 50、test 17，與 84 × 0.15／0.05／0.20 四捨五入一致），各組報文數 466,312／143,467／1,771,625／609,868（加總 2,991,272），窗口數 3,640／1,120／13,831／4,760（= 各塊 floor(長度 ÷ 128) 加總）；第 2 塊 frames[71,747:107,611] 共 35,864 筆；塊顏色與 evidence 逐塊相符；時間軸邊界在片段第 30 秒（第 71,747 行 29.999109 秒 < 30 ≤ 第 71,748 行 30.000129 秒）。
- 窗口：start 71,747、原檔第 71,748～71,875 行；128 列文字全部可由 can_id、data、gap 依 message_text 規則重算。
- 01 原始檔片段：第 71,748、71,756 行與 A、B 原始行逐字相同；第 71,748～71,760 行共 13 行的時間戳、ID、payload 與窗口前 13 列一致；`evidence-extra.json` 的 SHA-256 與 `evidence.json` 相同。
- 段長 431／449／442／441、補 18／0／7／8 個 PAD；shape [4, 449]、[4, 449, 768]、[255, 768]、[255, 50368]；22 層、hidden 768、詞表 50,368。
- tokens：A 11 個（第一段第 1～11 個）、B 13 個（第 109～121 個），每個 token 都等於 text[offset]；B 那行從 offset 254 開始；char_map 正確。
- 遮蓋：抽中 8、9、15、18、23；round(32 × 0.15) = 5；B 的 inp 全是 50284、labels 等於原 IDs；A 的 labels 全是 -100。
- forward：255 個被遮 token；loss 1.044890 = NLL 平均；每個 NLL = −ln p；B 第一個 token p 0.989412、NLL 0.010645、前三名 98.94%／0.71%／0.28%；B 的 p 範圍 0.712–0.998、NLL 範圍 0.0017–0.3392（左側面板與總覽表）；hidden 前 8 維兩位小數。
- 分數：A 0.811381（128 筆中第 53 高）、B 0.022540（第 121 高）、兩筆都是 group 0；top-5 為 #107、#83、#42、#45、#89，平均 3.853023；排序圖 y 軸上限 4.5 大於最大值 4.0025，沒有被截；12 章圖中 B 的 NLL 都小於 y 軸上限 1.2、p 都大於 0.28，點沒有被截。
- 門檻例題：0.60 → TP 1、FP 0、TN 2、FN 1，TPR 50%、FPR 0%；0.40 → TP 2、FP 1、TN 1、FN 0，TPR 100%、FPR 50%，ROC 紅點同步移到 (0.5, 1)；AUC 3／4 = 0.75。
- 左側面板 18 章的值在瀏覽器逐章讀出，全部與上述數字一致。

### 4.4 版面與互動

- 沒有 console error 或 warning（父 agent 的 `shoot2.py` 與本審查的腳本各跑一次）。
- 整頁水平溢出：320／390／600／820／1024／1280 px（`overflow.py`）與 1440 px 桌面、390 px 深色手機、820 px 平板都沒有。
- 互動：08 點 token 會更新 offset 與原文標示；09 切換 A／B、點 token 會更新字元框選與 msg；10 套用／還原遮蓋（5 格、[MASK] 50284、labels）；11 選第 13 個 token 會更新機率與 NLL；04 點第 10 塊顯示 local 與 frames 範圍；05 點第 20 格顯示原檔第 71,768 行；14 選第 3 組顯示 3、11、19、27；15 滑桿結果正確、16 的 ROC 紅點同步；報告模式 ← → Esc、深淺色切換、手機目錄抽屜都正常。
- 正常的動畫：01、03、05、06、09、10（按鈕）、11（流程亮燈與逐個看 token）、12、13、14、15、16，播完都回到原狀（06 狀態文字停在「完成：欄位用空格接成一行」，同第一版；11 逐個看停在第 13 個 token）。
- 深色模式（1440 px、390 px）顏色與對比正常。
- `artifact.html`：根元素加上 `is-artifact`，列印、下載、本機連結與「此本機報告不需連線…」都隱藏，18 章完整，沒有錯誤。
- 原版對照截圖（`orig-*.png`）與 v2 同章比較，沒有原版畫面上有、v2 沒有的資訊。

### 4.5 建置、檔案與標示

- 在記憶體裡重跑 `build_v2.py` 的組裝（不寫檔），結果與現有 `index.html`、`artifact.html` 逐字相同，所以審查的 src 就是畫面上的內容。
- 程式片段範圍與第一版相同（`SPANS` 18 段與 `build_report.py` 一致；頁面上顯示其中 17 段，`pad` 兩版都沒顯示），17 段內容比對一致。
- 第一版的 `index.html`、`report-template.html`、`evidence.json`、`README.md`、`review.md`、`review-agent.md` 修改時間都在 00:28～00:42，v2 工作沒有改動它們。
- 歷史模型標示都保留：00 章「閱讀數字前先分清來源」、11 與 14 章「歷史 checkpoint 實測」tag、14 章說明、17 章清單與「示範模型：…mb15-seg4/best，訓練commit 1ae7578」；12、13、15、16 章的教學示意 tag 都在，13 章新圖另標「數字是教學示意」。
- 第一版沿用的實驗摘要數字在快照文件都找得到：0.948、2.1%、28,909、9,831、8,334（`docs/status-2026-11-21.md` 第 37–46 行）、2,710 步（`docs/steps/2.2-14-screening.md` 第 160 行、`docs/steps/2.2-16-scr-data-seeds.md` 第 64 行）、1,000＋760 與 1,000＋2,090（`docs/figures/build_architecture_20261121.py` 第 109 行）；v2 與第一版逐字相同。

## 5. 審查範圍和限制

- 只用 headless Edge（Chromium）；沒有測 Safari、Firefox 與實體手機。列印只做列印媒體模擬與 Chromium 產生 PDF（v2 35 頁、第一版 21 頁），沒有實際印出，也沒有逐頁看 PDF（本機沒有 PDF 轉圖工具）。
- 動畫是否可見是用截圖比對變化像素量測；前景瀏覽器的 animation frame 更快，M1 的問題只會更明顯。
- 沒有讀 WSL 裡的原始 .log、沒有跑模型。原始檔片段的正確性靠 `evidence-extra.json` 與 `evidence.json` 互相核對，以及 `trace_extra.py` 產生時的 SHA-256 檢查；第 71,700～71,747 行中不在窗口內、也不是 A、B 上一筆的那些行，只核對了時間戳遞增與「中間沒有同 ID 報文」。
- M1、M2、M3、S1、S2、S3、S4 的改法已在測試頁注入驗證；M4、M5、S5～S9 與第 2.3 節沒有實測。套用後請重跑 `build_v2.py`、`shoot2.py`、`overflow.py`。
- 沒有重新評估文字內容本身的研究正確性（第一版已有 `../review-agent.md`），本審查只確認 v2 與第一版相同、數字與證據相符、呈現與版面是否正常。
- 審查用的腳本在 `C:\Users\tim\AppData\Local\Temp\claude\e4de8d65dda11b89\06dbb948-7730-4aad-86de-b10d1de2fc77\scratchpad\review2\`（`dump_text.py`、`compare_text.py`、`verify_numbers.py`、`qa_more.py`、`anim_frames.py`、`anim_frames_fix.py`、`mobile_zoom.py`、`conv_width.py`、`print_view.py`、`fix_check.py`、`rebuild_check.py`），截圖在 `C:\Users\tim\AppData\Local\Temp\claude\e4de8d65dda11b89\06dbb948-7730-4aad-86de-b10d1de2fc77\scratchpad\flow\review2-shots\`；兩者都是暫存資料夾，可能被清掉。

## 6. 套用結果（父 agent，2026-11-26）

上面的修正都已套用到 `v2/src/`、`v2/build_v2.py`、`v2/README.md`，重新執行 `build_v2.py` 產生 `index.html`、`artifact.html`。

| 項目 | 處理 |
|---|---|
| M1～M5 | 全部照建議改。M1 用審查者的 `anim_frames.py` 重測：00、02、04、07、08、11 的播放鈕都看得到逐步出現，播完回到原狀（例如 04 分組 40 ms 106,370 → 1,000 ms 0 個變化像素） |
| M4 | 報告模式翻到第 10 章會自動播放；按 P 重播，2.5 秒後 `aria-pressed` 為 true |
| S1～S9 | 全部照建議改（S2 手機圖表改成可左右滑動；S6 保留第一版 README 與審查的連結；S9 更新 README） |
| C1～C15 | 全部照建議改。C5 的「13」改用 `bt.length`；C14 在 03 章加 `_split() → Segment` 輸出卡片（只用 evidence 既有數值）；C15 把 loss 公式移到說明之前 |
| 另外 | artifact 版移除下載與列印的程式碼（`/*LOCAL-ONLY-START*/` 區塊由 `build_v2.py` 拿掉），本機 `index.html` 保留 |

重新檢查：`shoot2.py`（1440 px 淺色、390 px 深色、820 px）沒有 console 錯誤，互動結果與修正前相同；`overflow.py` 在 320／390／600／820／1024／1280 px 都沒有整頁水平溢出；`index.html` 與 `artifact.html` 都能載入 18 章、沒有錯誤，artifact 版的本機限定元素全部隱藏。
