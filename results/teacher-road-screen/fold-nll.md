# 2.2-14 錄製隔離（scr-fold-s0，nll）

門檻 (a) 校準錄製 ambient_dyno_drive_extended_long 開頭 2 分鐘的 q99＝6.257（1209 窗）
門檻 (b) 8 個訓練錄製的開發正常窗口 q99＝6.266（508 窗）
對照：開發正常窗口（同錄製）在 (a) 下的誤報率 1.38%

| 留出的錄製（開頭 2 分鐘） | 窗口 | (a) 誤報率 | (b) 誤報率 | 判讀（看 b） |
|---|---|---|---|---|
| ambient_dyno_drive_benign_anomaly | 846 | 0.71% | 0.71% | 沒有崩潰的跡象 |
| ambient_dyno_drive_extended_short | 1990 | 3.37% | 3.37% | 有退化 |
| ambient_highway_street_driving_long | 2239 | 1.25% | 1.21% | 沒有崩潰的跡象 |
