# 2.2-14 開發集結果（scripts/teacher_road_screen_eval.py dev）

門檻＝各自開發正常窗口第 99 百分位；macro＝10 類攻擊平均（含 Accelerator）。

| 模型 | 變體 | macro TPR | macro AUROC | 不含 Accel TPR | 不含 Accel AUROC | coverage |
|---|---|---|---|---|---|---|
| v2-amb-seg4-s0 | nll | 0.402 | 0.9323 | 0.438 | 0.9469 | 1.000 |
| v2-amb-seg4-s0 | nll-nofill | 0.402 | 0.9323 | 0.438 | 0.9469 | 1.000 |
| v2-amb-seg4-s0 | conf | 0.008 | 0.6436 | 0.008 | 0.6552 | 1.000 |
| v2-amb-seg4-s0 | conf-nofill | 0.008 | 0.6436 | 0.008 | 0.6552 | 1.000 |
| v2-amb-seg4-s1 | nll | 0.523 | 0.9359 | 0.572 | 0.9505 | 1.000 |
| v2-amb-seg4-s1 | nll-nofill | 0.523 | 0.9359 | 0.572 | 0.9505 | 1.000 |
| v2-amb-seg4-s1 | conf | 0.010 | 0.6482 | 0.011 | 0.6558 | 1.000 |
| v2-amb-seg4-s1 | conf-nofill | 0.010 | 0.6482 | 0.011 | 0.6558 | 1.000 |
| v2-amb-seg4-s2 | nll | 0.565 | 0.9434 | 0.615 | 0.9541 | 1.000 |
| v2-amb-seg4-s2 | nll-nofill | 0.565 | 0.9434 | 0.615 | 0.9541 | 1.000 |
| v2-amb-seg4-s2 | conf | 0.019 | 0.6266 | 0.021 | 0.6367 | 1.000 |
| v2-amb-seg4-s2 | conf-nofill | 0.019 | 0.6266 | 0.021 | 0.6367 | 1.000 |
| scr-m30-s0 | nll | 0.405 | 0.9266 | 0.440 | 0.9366 | 1.000 |
| scr-m30-s0 | nll-nofill | 0.405 | 0.9266 | 0.440 | 0.9366 | 1.000 |
| scr-m30-s0 | conf | 0.024 | 0.6635 | 0.026 | 0.6685 | 1.000 |
| scr-m30-s0 | conf-nofill | 0.024 | 0.6635 | 0.026 | 0.6685 | 1.000 |
| scr-ep3-s0 | nll | 0.652 | 0.9668 | 0.707 | 0.9742 | 1.000 |
| scr-ep3-s0 | nll-nofill | 0.652 | 0.9668 | 0.707 | 0.9742 | 1.000 |
| scr-ep3-s0 | conf | 0.034 | 0.6915 | 0.038 | 0.7048 | 1.000 |
| scr-ep3-s0 | conf-nofill | 0.034 | 0.6915 | 0.038 | 0.7048 | 1.000 |
| scr-data-s0 | nll | 0.741 | 0.9720 | 0.793 | 0.9783 | 1.000 |
| scr-data-s0 | nll-nofill | 0.741 | 0.9720 | 0.793 | 0.9783 | 1.000 |
| scr-data-s0 | conf | 0.031 | 0.6884 | 0.035 | 0.7016 | 1.000 |
| scr-data-s0 | conf-nofill | 0.031 | 0.6884 | 0.035 | 0.7016 | 1.000 |

R1 採用的變體：**nll**（{"nll-nofill": {"d_macro_tpr": 0.0, "seeds_better": 0, "d_macro_auc": 4.166666668359298e-07, "adopt": false}, "conf": {"d_macro_tpr": -0.4845833333333333, "seeds_better": 0, "d_macro_auc": -0.2977529166666666, "adopt": false}, "conf-nofill": {"d_macro_tpr": -0.4845833333333333, "seeds_better": 0, "d_macro_auc": -0.2977529166666666, "adopt": false}}）
R2 基線 3 種子 macro TPR 雜訊帶：0.402–0.565；平均 AUROC 0.9372
R3 候選：{"scr-m30-s0": {"macro_tpr": 0.40499999999999997, "macro_auc": 0.9265825, "promising": false}, "scr-ep3-s0": {"macro_tpr": 0.6525, "macro_auc": 0.9668224999999999, "promising": true}, "scr-data-s0": {"macro_tpr": 0.7412500000000001, "macro_auc": 0.9720062500000001, "promising": true}}；凍結：**scr-data-s0**

一致性檢查（nll 重打分 vs 原 scores.npz）：{"v2-amb-seg4-s0": {"same_windows": true, "max_abs_diff": 1.9218167679468934e-07}, "v2-amb-seg4-s1": {"same_windows": true, "max_abs_diff": 1.90987731407688e-07}, "v2-amb-seg4-s2": {"same_windows": true, "max_abs_diff": 1.7223941117805452e-07}}

## 各類偵測率（nll）

| 模型 | accelerator | correlated_signal | fuzzing | masq_correlated_signal | masq_max_speedometer | masq_reverse_light_off | masq_reverse_light_on | max_speedometer | reverse_light_off | reverse_light_on |
|---|---|---|---|---|---|---|---|---|---|---|
| v2-amb-seg4-s0 | 0.09 | 0.17 | 1.00 | 0.03 | 0.65 | 0.69 | 0.60 | 0.39 | 0.38 | 0.04 |
| v2-amb-seg4-s1 | 0.07 | 0.14 | 1.00 | 0.01 | 0.85 | 0.84 | 0.70 | 0.64 | 0.80 | 0.17 |
| v2-amb-seg4-s2 | 0.11 | 0.17 | 1.00 | 0.01 | 0.97 | 0.93 | 0.74 | 0.70 | 0.75 | 0.26 |
| scr-m30-s0 | 0.09 | 0.12 | 1.00 | 0.01 | 0.70 | 0.81 | 0.55 | 0.39 | 0.33 | 0.05 |
| scr-ep3-s0 | 0.16 | 0.46 | 1.00 | 0.01 | 0.94 | 0.95 | 0.94 | 0.75 | 0.85 | 0.46 |
| scr-data-s0 | 0.28 | 0.75 | 1.00 | 0.01 | 0.99 | 0.99 | 1.00 | 0.86 | 0.99 | 0.55 |
