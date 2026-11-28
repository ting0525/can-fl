# 獨立 agent 審查紀錄

審查日期：2026-11-26。審查對象：本資料夾的 `index.html`、`report-template.html`、`evidence.json`、`trace_report.py`、`build_report.py`、`README.md`，以及專案中的原始實作與狀態文件。

結論：在下列已核對範圍內，未發現影響流程說明或示範數值的實質錯誤。報告可作為逐步教學與口頭報告材料；歷史 checkpoint 的實測值與最新候選的實驗摘要，已有清楚區分。

## 親自核對與重算

- 唯讀核對 `road.py`、`dataset.py`、`text.py`、`mlm.py`、`run.py`、`screen.py`、`metrics.py`，並參照 `docs/status-2026-11-21.md` 與 `docs/steps/2.2-14-screening.md`。
- 直接讀取本機 WSL 原檔 `ambient_dyno_drive_basic_long.log`，核對第 71748、71756 行的兩筆完整報文，以及各自上一筆同 ID 報文的第 71721、71709 行。四筆資料均與 evidence 一致。
- 重新計算原始錄製、歷史 `mb15-seg4/best` 權重與 tokenizer 的 SHA-256，均與 evidence 一致。確認該錄製是 metadata 排序中的首個正常錄製；因此獨立處理此錄製時，v2 正常塊分配的初始亂數狀態與完整流程一致。
- 直接核對歷史模型設定：22 層、hidden size 768、詞表大小 50368。
- 從快照 AST 抽出原始 `char_msg_map()`、`token_msgs()`、`mask_messages()`、`pad()`，在 Windows 的 NumPy 環境獨立執行。四段的字元對照、token 報文對照、base 位移、seed=0 遮法、masked input、labels、PAD 與 attention 全部與 evidence 一致。
- 四段長度分別為 431、449、442、441 tokens；補齊後形狀 `[4, 449]` 與證據一致。
- 以保存的機率重新計算 `-ln(p)`，與每個被遮 token 的 NLL 一致；NLL 平均與保存的 loss 一致。
- 從 128 個保存的報文分數重新排序，最高 5 筆與其平均窗口分數一致。
- 重新計算 evidence 記錄的研究原始碼 SHA-256，與目前快照一致。
- 核對四窗口 ROC 教學例題：正常 0.2、0.6，攻擊 0.5、0.9；配對 3/4、ROC 面積 0.75，且嚴格 `score > threshold` 的操作點計算一致。

## 方法與表述核對

- 正常錄製使用 v2 的 15 秒塊；攻擊錄製整檔分配，注入版與偽裝版配對。
- 128 筆窗口不跨塊、不重疊；模型實驗顯式使用 4 段，每段 32 筆。32 筆未被誤稱為 ModernBERT 的硬體或架構上限。
- Tokenizer 輸入、字元 offset 與報文歸屬分開說明；特殊 token 與換行邊界的規則已交代。
- 訓練約遮 15% 報文，即每段 32 筆取 5 筆，並非固定遮 15% tokens；loss 為被遮 tokens 平均，非 top-5 loss。
- 梯度累積、更新預算、固定驗證遮法、最低驗證 loss 保存與無 loss-based early stopping，均與原碼一致。
- 評分採 8 組遮蓋，先求報文 token NLL 平均，再取窗口最高 5 筆平均。
- 正常 q99 校準、測試誤報與無門檻 AUROC 的角色分開呈現。
- 已標示前處理採 v2、推論用歷史 v1 模型、CPU FP32 eval/inference；沒有將這些數值稱為最新 `scr-data` 或真實訓練更新的結果。
- 反向傳播動畫、驗證表與四窗口 ROC 為教學示意，未冒充模型重訓結果。

## 已採納的兩項修正

1. 同 ID 間隔章加入提示：A/B 的 CAN ID 不同，必須各自向前找同 ID 報文，不能以兩者時間差作為 gap。
2. 資料角色表註明：checkpoint 驗證 300 窗是開發正常 1000 窗的子集，8334 正常校準窗則另外保留，避免被誤解為互斥的四份資料。

上述提示已核對更新後 HTML／模板中的實際插入文字。

## 視覺與互動證據

親自檢視 `qa/raw-viewport.png`、`qa/forward-viewport.png`、`qa/mobile-top.png`：兩筆報文完整可讀；桌面 tensor shape 與資料流程分組清楚；手機版標題、流程與操作按鈕正常換行，這三張截圖沒有可見內容截斷。

另閱讀父 agent 產出的 `qa-results.json`，其狀態為 pass，記錄 1440／1024／768／390／320 寬度無文件或主要內容溢出，並涵蓋 token、mapping、mask、group、threshold、AUC、JSON 下載、報告模式與三項動畫，未記錄 JavaScript error。這是父 agent 的瀏覽器執行證據，本審查者沒有另行重跑這套瀏覽器測試。

截圖中的 raw 章節側欄曾停在第 11 章亮顯，已回報父 agent 確認章節追蹤；單張截圖不足以判定自然捲動後的持續狀態。

## 審查邊界

- 未重新訓練模型，未重現歷史 optimizer 更新，也未重跑完整歷史訓練／測試實驗。
- 未獨立再次執行 22 層模型 forward 或 8 組完整推論；已檢查生成程式、模型與資料來源、保存結果的數學一致性。
- 沒有據此聲稱模型已在全新車輛或全新錄製上驗證，也沒有將同錄製時間塊留出當作錄製隔離測試。
- 三張畫面與父 agent 的瀏覽器 QA 不能等同所有瀏覽器、所有裝置、所有列印設定皆已驗證。
- 本 agent 只新增這份審查紀錄；未修改研究程式、原始資料、權重或實驗結果。
