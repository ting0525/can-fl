# 老師模型：訓練方法、結果、跟論文比較（投影片）

2026-11-27 由 Claude 製作，給指導教授報告用。

- 接在 Codex 做的 `../teacher-flow-presentation/output/CAN-ModernBERT-流程簡報.pptx` 後面講，前處理流程不重講。
- 輸出檔：`output/老師模型-訓練方法與論文對照.pptx`，共 30 頁。
- 頁面上只放短說明，完整講稿在每頁的備忘稿。

## 簡單版

`output/老師模型-簡單版.pptx`，12 頁，給沒有相關背景的人看。

- 內容：用了什麼（ROAD、ModernBERT、克漏字）、怎麼做（7 頁，每頁用比喻說明並標出參考的論文）、參考論文總表，最後一頁是成績。
- 大綱：`simple-outline.md`。
- 產生程式：`.build/build_simple.js`，跟完整版共用 `data.json` 和外觀。
- 裡面的真實報文例子取自流程報告的 `evidence.json`。

## 頁數

| 部分 | 頁 | 內容 |
|---|---|---|
| 開場 | 1–2 | 封面；三個問題的結論 |
| 一、訓練方法 × 論文 | 3–11 | 流程；16 個做法的來源（照論文 7、延伸 4、自己設計 4、新做法 1）；CAN-BERT 對照；其他遮蓋填空論文；為什麼用預訓練權重；遮蓋；超參數；訓練資料；沒有論文直接給的 4 個設定 |
| 二、正式設定的結果 | 12–16 | 設定；3 個種子；各類攻擊；誤報；指標跟攻擊佔比 |
| 三、跟 ROAD 論文比較 | 17–20 | 四把尺；Moriano 2026；Koltai 2026、Blevins 2021；文獻定位 |
| 四、可以的地方與下一步 | 21–22 | 已經可以／還不夠；下一步和想請教授確認的事 |
| 備用頁 | 23–30 | B1–B2 對照總表（原文出處）、B3 探索階段舊數字、B4 三篇評估規則、B5 完整指標、B6 核對方法、B7 名詞 |

## 照「只展示最終設定」的規則（11/22）

- 主頁（1–22）只放正式設定 scr-data 的數字。
- 調參過程的數字只放在備用頁 B3，並標明「探索階段、舊設定」。
- 跟論文比的頁（18、19）只放論文的數字和我們重現他們方法的結果。老師的分數寫「待重算」：舊老師的數字不放，正式設定要先在主機二對 29 段攻擊錄製整段打分，約 1.5 小時。

## 檔案

| 檔案 | 內容 |
|---|---|
| `refs.md` | 這次逐句核對的論文引句、出處、核對方法，還有要帶回筆電改的地方 |
| `.build/make_data.py` → `.build/data.json` | 投影片上所有數字，只從 snapshot 的 `results/`、`docs/` 和主機二 `train.json` 欄位讀出來，每一塊附來源 |
| `.build/build.js` | 用 pptxgenjs 3.12 產生投影片，數字都讀 `data.json` |
| `.build/render.ps1` | 用本機的 PowerPoint 把投影片輸出成 PNG 檢查；不會關掉使用者原本開著的 PowerPoint |
| `.build/quotecheck.py`、`quotecheck2.py`、`quotecheck.json`、`pdfcheck.py` | 下載論文原文頁面，確認引句和數值真的在原文裡 |

## 重建

```powershell
# 1. 數字（主機二的 train.json 欄位是 11/26 抓下來的；data.json 裡已經有，沒變就不用重跑）
python -I .build\make_data.py <snapshot 根目錄> <h2_runs.json> .build\data.json
# 2. 投影片（需要 pptxgenjs：npm install pptxgenjs@3.12.0，NODE_PATH 指到它的 node_modules）
$env:NODE_PATH = "<node_modules 的路徑>"
$env:PPTX_SKILL_DIR = "<pptx skill 的資料夾，裡面有 scripts/apply_theme.js>"
node .build\build.js
# 3. 檢查
powershell -File .build\render.ps1 -Pptx "output\老師模型-訓練方法與論文對照.pptx" -OutDir <暫存資料夾>
```

`build.js` 寫檔之後會做兩件事：
- 用 pptx skill 的 `apply_theme.js` 寫入配色；
- 把主題的東亞字型設成微軟正黑體。pptxgenjs 預設留空，中文會變成新細明體。

## 還沒做的

- 第 18、19 頁的老師分數：正式設定重算三篇論文的規則（要先列步驟表給使用者確認）。
- 第 1、6 項「已經可以」的基準比較、預訓練和拿掉間隔的對照：要用正式設定重跑才放。
- 報告（HTML 版）還沒做；規劃見 11/27 的對話。
