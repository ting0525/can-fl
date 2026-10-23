# 實驗結果檔

從主機一的 `~/data/can-fl/outputs/` 複製過來，`scripts/sync_laptop.sh` 每次都會更新（D21）。說明和表格在 `docs/steps/` 各步的紀錄。

| 檔案 | 步驟 | 內容 |
|---|---|---|
| `s06-bench.json` | S6 | MOMENT 在 5060 Ti 上各精度、批次的速度和顯存 |
| `s07-probe.json` | S7 第一輪 | 只有五類、F0–F3，已被 `s07-results.json` 取代，留著當紀錄 |
| `s07-results.json` | S7 | 二分類、五類 × F0–F5 和 X1 的全部數字；`docs/reports/s07-results.html` 從這裡產生 |
| `s07b-results.json` | S7b | 老師的其他訓練方式 T0–T9：各分類頭、異常偵測、零樣本、自監督、LoRA、全參數微調、其他大小與 Chronos；`docs/reports/s07b-results.html` 從這裡產生 |
| `s08-results.json` | S8 | 集中式 LSTM 學生（不蒸餾）：本地資料 100%、10%、1% 的任務 A、B，X1，以及 CPU 推論時間 |
| `s11-results.json` | S11 | 知識包：老師（T2）在公開資料上的交叉驗證、軟標籤的分布（交叉擬合／看過）、測試集表現、知識包大小；主包和拿掉一種攻擊的 4 包 |
| `s12-results.json` | S12 | 集中式蒸餾：local／hard／kd（和 kd_seen）在 5 組本地資料上的二分類，以及 100%、1% Non-IID 的零日攻擊 |
| `s12b-results.json` | S12b | 擾動窗口：老師對擾動的判斷、aug_kd／aug_hard 學生的已知攻擊和零日結果、老師在沒看過的攻擊上的通道歸因 |
