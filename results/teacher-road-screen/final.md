# 2.2-14 凍結後的測試集（nll；門檻＝校準集 8,334 窗的 q99；只有種子 0）

| 模型 | 測試 AUC | 不含 Accel | 偵測率 | 誤報率 | 台架誤報 | 上路誤報 |
|---|---|---|---|---|---|---|
| scr-data-s0 | 0.9467 | 0.9532 | 62.9% | 2.00% | 2.90% | 0.72% |
| v2-amb-seg4-s0 | 0.9082 | 0.9229 | 24.7% | 0.90% | 1.54% | 0.00% |

診斷點（門檻取測試正常窗口的分位，只拿來在相同誤報率下比較）：

| 模型 | 誤報 1% 時偵測率 | 誤報 0.1% 時偵測率 |
|---|---|---|
| scr-data-s0 | 49.1% | 18.5% |
| v2-amb-seg4-s0 | 25.3% | 6.2% |

測試正常窗口的誤報（校準門檻）按錄製：

| 錄製 | scr-data-s0 | v2-amb-seg4-s0 |
|---|---|---|
| ambient_dyno_drive_basic_long | 2/131 | 1/131 |
| ambient_dyno_drive_basic_short | 1/33 | 1/33 |
| ambient_dyno_drive_benign_anomaly | 10/34 | 3/34 |
| ambient_dyno_drive_extended_long | 1/46 | 0/46 |
| ambient_dyno_drive_extended_short | 0/40 | 0/40 |
| ambient_dyno_drive_radio_infotainment | 0/36 | 0/36 |
| ambient_dyno_drive_winter | 0/7 | 0/7 |
| ambient_dyno_exercise_all_bits | 3/194 | 4/194 |
| ambient_dyno_idle_radio_infotainment | 0/57 | 0/57 |
| ambient_dyno_reverse | 0/8 | 0/8 |
| ambient_highway_street_driving_diagnostics | 0/43 | 0/43 |
| ambient_highway_street_driving_long | 3/371 | 0/371 |

| 模型 | correlated_signal | max_engine_coolant_temp | max_speedometer | reverse_light_off | reverse_light_on | fuzzing | accelerator | masq_correlated_signal | masq_max_engine_coolant_temp | masq_max_speedometer | masq_reverse_light_off | masq_reverse_light_on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scr-data-s0 AUC | 0.987 | 0.687 | 0.975 | 0.996 | 0.989 | 1.000 | 0.898 | 0.809 | 0.719 | 0.994 | 0.997 | 0.997 |
| scr-data-s0 TPR | 0.87 | 0.00 | 0.43 | 0.96 | 0.83 | 1.00 | 0.11 | 0.03 | 0.05 | 0.95 | 0.98 | 0.98 |
| v2-amb-seg4-s0 AUC | 0.963 | 0.589 | 0.929 | 0.982 | 0.956 | 1.000 | 0.800 | 0.782 | 0.621 | 0.971 | 0.989 | 0.971 |
| v2-amb-seg4-s0 TPR | 0.11 | 0.00 | 0.08 | 0.60 | 0.19 | 1.00 | 0.08 | 0.01 | 0.05 | 0.36 | 0.80 | 0.46 |
