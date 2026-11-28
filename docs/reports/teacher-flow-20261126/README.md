# ModernBERT 訓練與異常評分流程報告

直接用 Edge、Chrome 或其他現代瀏覽器開啟 **index.html**。頁面不需伺服器、不需網路，所有證據資料與程式均已內嵌。

- 一般模式：沿左側目錄閱讀18個章節，點擊 token、字元對照、資料塊或報文窗口。
- 報告模式：按「開始報告」，用下方按鈕或左右方向鍵換章，Esc離開。單章內容較長時可向下捲動。
- 動畫：數值轉文字、遮蓋前後、梯度累積教學、8組遮蓋。動畫可重播；作業系統減少動態效果設定受到尊重。
- 完整輸出：展開各章的輸出與原始程式區塊，或按「下載完整實跑資料」。所有ids、offsets、msg、labels與128筆分數都保留。
- 列印：使用頁首「列印／存成 PDF」。未展開的細節不列印，避免完整陣列產生大量頁面；需列印某一份詳細輸出時先展開。

## 兩筆真實資料

原始錄製：`/home/tim/data/can-fl/raw/road/road/ambient/ambient_dyno_drive_basic_long.log`

```text
第71748行：(1110000030.000129) can0 00E#2065160208097564
第71756行：(1110000030.005066) can0 162#00080003EA11F4CE
```

兩筆來自同一個真實public資料塊的第一個128筆窗口，分別為窗口第0與8筆。原始完整錄製仍留在原位置，本報告只持有示範窗口的前處理輸出，不複製整個原始資料集。所有來源雜湊見 evidence.json 與HTML附錄。

## 數值的角色

1. 流程以2026-11-21快照的ROAD v2、ModernBERT seg4為主。
2. 前處理、tokenizer、對照、固定種子遮蓋與PAD均實際執行快照原始函式。
3. 推論用既有歷史v1模型`mb15-seg4`（commit `1ae7578`），在CPU FP32、eval/no-grad模式取得機率與NLL。它不是最新候選`scr-data`，也不是重播真實訓練步驟。原權重沒有改寫。
4. 為完整呈現同一窗口的轉換，本報告的推論教學batch為4段；正式訓練設定為16段、梯度累積4批。
5. 反向傳播／更新動畫、驗證loss表、門檻滑桿及四窗口ROC例題是教學示意；不冒充A/B報文的實驗結果。
6. 既有最新實驗摘要引用docs/status-2026-11-21.md；它不是這兩筆報文單獨推算出的整體表現。

## 檔案

| 檔案 | 用途 |
|---|---|
| index.html | 可離線開啟的完整報告 |
| report-template.html | 可編輯的HTML/CSS/JS模板 |
| evidence.json | 所有實跑的完整中間輸出與來源雜湊 |
| trace_report.py | 以原始資料與既有checkpoint重建證據，只做前處理與推論 |
| build_report.py | 將證據與程式片段嵌入HTML |
| qa_report.py | 證據一致性與瀏覽器互動／版面測試 |
| qa-results.json | 最近一次自動檢查結果 |
| review.md | 獨立agent審核與修正紀錄 |
| qa/ | 桌面／手機截圖與列印版面檢查用PDF |

## 重現

重建HTML（Windows PowerShell，需Python）：

```powershell
python "C:\Users\tim\Desktop\can-fl-20261121\docs\reports\teacher-flow-20261126\build_report.py"
```

重新取得推論證據（Windows PowerShell呼叫本機WSL，需原始資料及原有虛擬環境；會讀取歷史模型，不會訓練）：

```powershell
wsl -d Ubuntu-24.04 -- bash -lc 'CUDA_VISIBLE_DEVICES="" /home/tim/can-fl/.venv/bin/python /mnt/c/Users/tim/Desktop/can-fl-20261121/docs/reports/teacher-flow-20261126/trace_report.py'
```

瀏覽器檢查（需Python playwright套件與本機Edge）：

```powershell
python "C:\Users\tim\Desktop\can-fl-20261121\docs\reports\teacher-flow-20261126\qa_report.py"
```

原始研究程式、資料切分設計、模型權重與既有結果檔皆未修改。新增檔案都在此報告資料夾。
