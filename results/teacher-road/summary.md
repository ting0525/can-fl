### 每種攻擊的測試 AUC（窗口平均）

| 攻擊 | 窗口數 | ModernBERT 預訓練，遮 15% | ModernBERT 預訓練，遮 30% | ModernBERT 預訓練，每 32 條一段讀 | ModernBERT 從零訓練，每 32 條一段讀 | ModernBERT 從零訓練（同超參數） | BERT-base 預訓練（4 段×32 條） | 監督式上限（用攻擊標籤） | 訊息數高斯 | 間隔 z | OCSVM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| correlated_signal | 250 | 0.8105 | 0.8078 | 0.8098 | 0.7605 | 0.7559 | 0.7334 | 0.9990 | 0.8764 | 0.8964 | 0.7431 |
| max_engine_coolant_temp | 43 | 0.5548 | 0.5546 | 0.5685 | 0.6065 | 0.6313 | 0.6217 | 0.7158 | 0.5909 | 0.9073 | 0.5774 |
| max_speedometer | 250 | 0.7816 | 0.7762 | 0.8370 | 0.8225 | 0.8037 | 0.7826 | 0.9993 | 0.9488 | 0.9449 | 0.9362 |
| reverse_light_off | 250 | 0.6258 | 0.6427 | 0.7511 | 0.6542 | 0.6480 | 0.6713 | 0.9998 | 0.9465 | 0.8875 | 0.9301 |
| reverse_light_on | 250 | 0.7135 | 0.7408 | 0.9239 | 0.8010 | 0.8299 | 0.8823 | 0.9734 | 0.9495 | 0.8494 | 0.9267 |
| fuzzing | 68 | 0.9914 | 0.9965 | 0.9950 | 0.9994 | 0.9988 | 0.9988 | 0.9710 | 0.9820 | 0.9987 | 0.9727 |
| accelerator | 250 | 0.6201 | 0.6268 | 0.8343 | 0.8383 | 0.8409 | 0.8206 | 0.9621 | 0.5004 | 0.5791 | 0.5034 |
| masq_correlated_signal | 250 | 0.6596 | 0.6513 | 0.6746 | 0.6824 | 0.7003 | 0.6895 | 0.9978 | 0.4965 | 0.7352 | 0.4942 |
| masq_max_engine_coolant_temp | 43 | 0.5545 | 0.5493 | 0.5903 | 0.5982 | 0.6161 | 0.6212 | 0.6972 | 0.5134 | 0.8799 | 0.5088 |
| masq_max_speedometer | 250 | 0.6985 | 0.7421 | 0.9277 | 0.9461 | 0.9485 | 0.9479 | 0.9891 | 0.5983 | 0.7011 | 0.5826 |
| masq_reverse_light_off | 250 | 0.4906 | 0.5192 | 0.8328 | 0.7962 | 0.8068 | 0.8635 | 0.9888 | 0.4898 | 0.4233 | 0.4753 |
| masq_reverse_light_on | 250 | 0.6133 | 0.6299 | 0.9828 | 0.9434 | 0.9702 | 0.9834 | 0.7849 | 0.4453 | 0.2832 | 0.4373 |

### 窗口分數取平均

| 模型 | AUC | DoS | Fuzzy | Gear | RPM | F1 | 誤報率 | 偵測率 |
|---|---|---|---|---|---|---|---|---|
| ModernBERT 預訓練，遮 15% | 0.6733 | — | — | — | — | 0.069 | 0.016 | 0.036 |
| ModernBERT 預訓練，遮 30% | 0.6861 | — | — | — | — | 0.062 | 0.015 | 0.032 |
| ModernBERT 預訓練，每 32 條一段讀 | 0.8365 | — | — | — | — | 0.230 | 0.006 | 0.130 |
| ModernBERT 從零訓練，每 32 條一段讀 | 0.8032 | — | — | — | — | 0.165 | 0.009 | 0.090 |
| ModernBERT 從零訓練（同超參數） | 0.8101 | — | — | — | — | 0.190 | 0.009 | 0.106 |
| BERT-base 預訓練（4 段×32 條） | 0.8174 | — | — | — | — | 0.201 | 0.008 | 0.112 |
| 監督式上限（用攻擊標籤） | 0.9569 | — | — | — | — | 0.780 | 0.014 | 0.643 |
| 基準：訊息數高斯 | 0.6977 | — | — | — | — | 0.030 | 0.018 | 0.015 |
| 基準：同 ID 間隔 z 分數 | 0.7154 | — | — | — | — | 0.194 | 0.019 | 0.108 |
| 基準：訊息數 OCSVM | 0.6739 | — | — | — | — | 0.278 | 0.027 | 0.163 |

### 窗口分數取前 5 條平均

| 模型 | AUC | DoS | Fuzzy | Gear | RPM | F1 | 誤報率 | 偵測率 |
|---|---|---|---|---|---|---|---|---|
| ModernBERT 預訓練，遮 15% | 0.7270 | — | — | — | — | 0.252 | 0.019 | 0.146 |
| ModernBERT 預訓練，遮 30% | 0.7377 | — | — | — | — | 0.240 | 0.018 | 0.137 |
| ModernBERT 預訓練，每 32 條一段讀 | 0.9047 | — | — | — | — | 0.488 | 0.013 | 0.325 |
| ModernBERT 從零訓練，每 32 條一段讀 | 0.8467 | — | — | — | — | 0.287 | 0.009 | 0.168 |
| ModernBERT 從零訓練（同超參數） | 0.8282 | — | — | — | — | 0.330 | 0.008 | 0.198 |
| BERT-base 預訓練（4 段×32 條） | 0.8116 | — | — | — | — | 0.239 | 0.009 | 0.136 |

### 窗口分數取最大值

| 模型 | AUC | DoS | Fuzzy | Gear | RPM | F1 | 誤報率 | 偵測率 |
|---|---|---|---|---|---|---|---|---|
| ModernBERT 預訓練，遮 15% | 0.6767 | — | — | — | — | 0.119 | 0.007 | 0.064 |
| ModernBERT 預訓練，遮 30% | 0.6905 | — | — | — | — | 0.151 | 0.015 | 0.082 |
| ModernBERT 預訓練，每 32 條一段讀 | 0.8119 | — | — | — | — | 0.130 | 0.008 | 0.070 |
| ModernBERT 從零訓練，每 32 條一段讀 | 0.7388 | — | — | — | — | 0.108 | 0.009 | 0.057 |
| ModernBERT 從零訓練（同超參數） | 0.7378 | — | — | — | — | 0.220 | 0.017 | 0.124 |
| BERT-base 預訓練（4 段×32 條） | 0.7008 | — | — | — | — | 0.150 | 0.019 | 0.082 |

### 驗證組 AUC（挑設定用）

| 模型 | 平均 | 前 5 條 | 最大值 |
|---|---|---|---|
| ModernBERT 預訓練，遮 15% | 0.6271 | 0.7453 | 0.6960 |
| ModernBERT 預訓練，遮 30% | 0.6488 | 0.7675 | 0.7192 |
| ModernBERT 預訓練，每 32 條一段讀 | 0.9075 | 0.9207 | 0.8436 |
| ModernBERT 從零訓練，每 32 條一段讀 | 0.9034 | 0.8936 | 0.7767 |
| ModernBERT 從零訓練（同超參數） | 0.9058 | 0.8554 | 0.7548 |
| BERT-base 預訓練（4 段×32 條） | 0.8901 | 0.8246 | 0.6952 |

### 訓練

| 模型 | 最低驗證損失 | 更新次數 | 分鐘 | 顯存峰值 GiB | 每窗口打分 ms |
|---|---|---|---|---|---|
| ModernBERT 預訓練，遮 15% | 0.8347 | 922／922 | 27.5 | 8.09 | 252 |
| ModernBERT 預訓練，遮 30% | 0.9066 | 922／922 | 28.2 | 8.64 | 252 |
| ModernBERT 預訓練，每 32 條一段讀 | 1.3959 | 922／922 | 19.8 | 7.81 | 223 |
| ModernBERT 從零訓練，每 32 條一段讀 | 1.5796 | 922／922 | 19.6 | 7.81 | 187 |
| ModernBERT 從零訓練（同超參數） | 1.6565 | 922／922 | 27.5 | 8.09 | 252 |
| BERT-base 預訓練（4 段×32 條） | 1.8991 | 922／922 | 11.8 | 5.09 | 97 |

挑中：mb30（驗證組 AUC 0.6488）

### 測試組誤報率按來源（mb15，平均分數）

| 片段 | 正常窗口數 | 誤報率 |
|---|---|---|
| ambient_dyno_drive_basic_long#0 | 107 | 0.009 |
| ambient_dyno_drive_basic_short#0 | 47 | 0.000 |
| ambient_dyno_drive_benign_anomaly#0 | 5 | 0.000 |
| ambient_dyno_drive_benign_anomaly#2 | 21 | 0.000 |
| ambient_dyno_drive_extended_long#0 | 45 | 0.000 |
| ambient_dyno_drive_extended_short#0 | 24 | 0.000 |
| ambient_dyno_drive_radio_infotainment#0 | 40 | 0.000 |
| ambient_dyno_exercise_all_bits#3 | 17 | 0.000 |
| ambient_dyno_exercise_all_bits#4 | 157 | 0.000 |
| ambient_dyno_idle_radio_infotainment#0 | 28 | 0.000 |
| ambient_dyno_idle_radio_infotainment#1 | 29 | 0.000 |
| ambient_highway_street_driving_diagnostics#0 | 42 | 0.024 |
| ambient_highway_street_driving_long#0 | 337 | 0.039 |
| ambient_highway_street_driving_long#11 | 31 | 0.032 |
| correlated_signal_attack_2#0 | 1 | 0.000 |
| fuzzing_attack_1#0 | 5 | 0.000 |
| max_engine_coolant_temp_attack#0 | 11 | 0.000 |
| max_speedometer_attack_1#0 | 25 | 0.000 |
| reverse_light_off_attack_3#0 | 14 | 0.000 |
| reverse_light_on_attack_2#0 | 14 | 0.000 |

### 測試組誤報率按來源（mb30，平均分數）

| 片段 | 正常窗口數 | 誤報率 |
|---|---|---|
| ambient_dyno_drive_basic_long#0 | 107 | 0.009 |
| ambient_dyno_drive_basic_short#0 | 47 | 0.000 |
| ambient_dyno_drive_benign_anomaly#0 | 5 | 0.000 |
| ambient_dyno_drive_benign_anomaly#2 | 21 | 0.000 |
| ambient_dyno_drive_extended_long#0 | 45 | 0.000 |
| ambient_dyno_drive_extended_short#0 | 24 | 0.000 |
| ambient_dyno_drive_radio_infotainment#0 | 40 | 0.000 |
| ambient_dyno_exercise_all_bits#3 | 17 | 0.000 |
| ambient_dyno_exercise_all_bits#4 | 157 | 0.000 |
| ambient_dyno_idle_radio_infotainment#0 | 28 | 0.000 |
| ambient_dyno_idle_radio_infotainment#1 | 29 | 0.000 |
| ambient_highway_street_driving_diagnostics#0 | 42 | 0.024 |
| ambient_highway_street_driving_long#0 | 337 | 0.036 |
| ambient_highway_street_driving_long#11 | 31 | 0.032 |
| correlated_signal_attack_2#0 | 1 | 0.000 |
| fuzzing_attack_1#0 | 5 | 0.000 |
| max_engine_coolant_temp_attack#0 | 11 | 0.000 |
| max_speedometer_attack_1#0 | 25 | 0.000 |
| reverse_light_off_attack_3#0 | 14 | 0.000 |
| reverse_light_on_attack_2#0 | 14 | 0.000 |
