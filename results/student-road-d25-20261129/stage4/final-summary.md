# ROAD v2 Student 正式評估

## 固定 Teacher 參考

| Teacher | 偽裝五類 | 偽裝四類 | Pooled AUROC | 12 類 macro AUROC | FPR | TPR |
|---|---:|---:|---:|---:|---:|---:|
| scr-data-ep3-s0-20261127 | 0.9457 | 0.9814 | 0.9723 | 0.9510 | 0.0250 | 0.7689 |

依凍結清單評估 72 個 Student checkpoint。表列 seed 0、1、2 的平均與樣本標準差。所有組別使用相同的 ROAD v2 保留測試窗口。

## common

| 組別 | 偽裝五類 | 偽裝四類 | Pooled AUROC | 12 類 macro AUROC | FPR | TPR |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.2764 ± 0.0275 | 0.2718 ± 0.0342 | 0.2861 ± 0.0196 | 0.3113 ± 0.0110 | 0.0103 ± 0.0035 | 0.0005 ± 0.0005 |
| A-prime | 0.2614 ± 0.0066 | 0.2577 ± 0.0098 | 0.2710 ± 0.0030 | 0.2660 ± 0.0071 | 0.0080 ± 0.0026 | 0.0005 ± 0.0005 |
| B | 0.2706 ± 0.0143 | 0.2670 ± 0.0233 | 0.2792 ± 0.0201 | 0.2708 ± 0.0108 | 0.0123 ± 0.0015 | 0.0010 ± 0.0005 |
| C | 0.2850 ± 0.0246 | 0.2776 ± 0.0330 | 0.2937 ± 0.0309 | 0.2889 ± 0.0162 | 0.0103 ± 0.0025 | 0.0011 ± 0.0006 |
| A-prime-normal | 0.2593 ± 0.0263 | 0.2585 ± 0.0267 | 0.2874 ± 0.0135 | 0.3191 ± 0.0215 | 0.0100 ± 0.0010 | 0.0005 ± 0.0005 |
| E | 0.2837 ± 0.0223 | 0.2819 ± 0.0256 | 0.2871 ± 0.0185 | 0.2986 ± 0.0252 | 0.0123 ± 0.0047 | 0.0010 ± 0.0010 |

### 個別攻擊類別

| 類別 | A | A-prime | B | C | A-prime-normal | E |
|---|---:|---:|---:|---:|---:|---:|
| correlated_signal | 0.3178 | 0.3333 | 0.3122 | 0.3714 | 0.3211 | 0.3207 |
| max_engine_coolant_temp | 0.2949 | 0.2754 | 0.2782 | 0.3057 | 0.2686 | 0.2828 |
| max_speedometer | 0.2902 | 0.2696 | 0.2808 | 0.2609 | 0.3240 | 0.2641 |
| reverse_light_off | 0.2863 | 0.2428 | 0.2498 | 0.2580 | 0.2898 | 0.2639 |
| reverse_light_on | 0.2452 | 0.2348 | 0.2316 | 0.2220 | 0.2712 | 0.2225 |
| fuzzing | 0.5878 | 0.2246 | 0.1921 | 0.2311 | 0.7403 | 0.4357 |
| accelerator | 0.3309 | 0.3046 | 0.3517 | 0.3924 | 0.3172 | 0.3744 |
| masq_correlated_signal | 0.2660 | 0.2704 | 0.2892 | 0.3142 | 0.2599 | 0.2898 |
| masq_max_engine_coolant_temp | 0.2948 | 0.2763 | 0.2851 | 0.3144 | 0.2623 | 0.2912 |
| masq_max_speedometer | 0.2764 | 0.2650 | 0.2748 | 0.2746 | 0.2764 | 0.2786 |
| masq_reverse_light_off | 0.2909 | 0.2482 | 0.2589 | 0.2717 | 0.2602 | 0.3025 |
| masq_reverse_light_on | 0.2541 | 0.2473 | 0.2450 | 0.2501 | 0.2376 | 0.2566 |

### 配對差值

| 比較 | 偽裝五類 AUROC 差（百分點） |
|---|---:|
| public_all | -1.50 ± 2.18 |
| teacher_on_mixed | +0.92 ± 1.01 |
| public_attacks_ssl | +0.22 ± 2.41 |
| public_attacks_distilled | -1.31 ± 2.42 |
| teacher_on_normal | +2.45 ± 4.86 |
| teacher_vs_labels | -1.44 ± 1.63 |

### 留一類結果

| 留出家族 | 組別 | 攻擊 | 完整包 AUC | 留類包 AUC | 差（百分點） |
|---|---|---|---:|---:|---:|
| correlated_signal | A-prime | correlated_signal | 0.3333 | 0.3433 | +0.99 |
| correlated_signal | A-prime | masq_correlated_signal | 0.2704 | 0.2404 | -3.00 |
| correlated_signal | B | correlated_signal | 0.3122 | 0.2732 | -3.90 |
| correlated_signal | B | masq_correlated_signal | 0.2892 | 0.2433 | -4.58 |
| correlated_signal | C | correlated_signal | 0.3714 | 0.3187 | -5.27 |
| correlated_signal | C | masq_correlated_signal | 0.3142 | 0.2435 | -7.07 |
| max_speedometer | A-prime | max_speedometer | 0.2696 | 0.2765 | +0.69 |
| max_speedometer | A-prime | masq_max_speedometer | 0.2650 | 0.2556 | -0.95 |
| max_speedometer | B | max_speedometer | 0.2808 | 0.2738 | -0.70 |
| max_speedometer | B | masq_max_speedometer | 0.2748 | 0.2799 | +0.50 |
| max_speedometer | C | max_speedometer | 0.2609 | 0.2345 | -2.64 |
| max_speedometer | C | masq_max_speedometer | 0.2746 | 0.2489 | -2.57 |
| reverse_light_off | A-prime | reverse_light_off | 0.2428 | 0.2389 | -0.39 |
| reverse_light_off | A-prime | masq_reverse_light_off | 0.2482 | 0.2199 | -2.83 |
| reverse_light_off | B | reverse_light_off | 0.2498 | 0.2452 | -0.46 |
| reverse_light_off | B | masq_reverse_light_off | 0.2589 | 0.2623 | +0.34 |
| reverse_light_off | C | reverse_light_off | 0.2580 | 0.2262 | -3.17 |
| reverse_light_off | C | masq_reverse_light_off | 0.2717 | 0.2324 | -3.93 |
| reverse_light_on | A-prime | reverse_light_on | 0.2348 | 0.2429 | +0.81 |
| reverse_light_on | A-prime | masq_reverse_light_on | 0.2473 | 0.2425 | -0.48 |
| reverse_light_on | B | reverse_light_on | 0.2316 | 0.2051 | -2.65 |
| reverse_light_on | B | masq_reverse_light_on | 0.2450 | 0.2202 | -2.48 |
| reverse_light_on | C | reverse_light_on | 0.2220 | 0.2245 | +0.25 |
| reverse_light_on | C | masq_reverse_light_on | 0.2501 | 0.2304 | -1.97 |
| fuzzing | A-prime | fuzzing | 0.2246 | 0.5801 | +35.55 |
| fuzzing | B | fuzzing | 0.1921 | 0.3097 | +11.75 |
| fuzzing | C | fuzzing | 0.2311 | 0.6120 | +38.09 |
| accelerator | A-prime | accelerator | 0.3046 | 0.2953 | -0.94 |
| accelerator | B | accelerator | 0.3517 | 0.3471 | -0.46 |
| accelerator | C | accelerator | 0.3924 | 0.3238 | -6.86 |

## deployment

| 組別 | 偽裝五類 | 偽裝四類 | Pooled AUROC | 12 類 macro AUROC | FPR | TPR |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.2764 ± 0.0275 | 0.2718 ± 0.0342 | 0.2861 ± 0.0196 | 0.3113 ± 0.0110 | 0.0103 ± 0.0035 | 0.0005 ± 0.0005 |
| A-prime | 0.2614 ± 0.0066 | 0.2577 ± 0.0098 | 0.2710 ± 0.0030 | 0.2660 ± 0.0071 | 0.0080 ± 0.0026 | 0.0005 ± 0.0005 |
| B | 0.9505 ± 0.0278 | 0.9882 ± 0.0091 | 0.9814 ± 0.0096 | 0.9594 ± 0.0185 | 0.0200 ± 0.0060 | 0.8860 ± 0.0666 |
| C | 0.9054 ± 0.0347 | 0.9859 ± 0.0108 | 0.9748 ± 0.0046 | 0.9250 ± 0.0327 | 0.0227 ± 0.0081 | 0.9000 ± 0.0476 |
| A-prime-normal | 0.2593 ± 0.0263 | 0.2585 ± 0.0267 | 0.2874 ± 0.0135 | 0.3191 ± 0.0215 | 0.0100 ± 0.0010 | 0.0005 ± 0.0005 |
| E | 0.5002 ± 0.0255 | 0.4919 ± 0.0322 | 0.5149 ± 0.0056 | 0.5406 ± 0.0063 | 0.0117 ± 0.0045 | 0.0033 ± 0.0010 |

### 個別攻擊類別

| 類別 | A | A-prime | B | C | A-prime-normal | E |
|---|---:|---:|---:|---:|---:|---:|
| correlated_signal | 0.3178 | 0.3333 | 0.9976 | 1.0000 | 0.3211 | 0.3558 |
| max_engine_coolant_temp | 0.2949 | 0.2754 | 0.8131 | 0.5927 | 0.2686 | 0.5502 |
| max_speedometer | 0.2902 | 0.2696 | 0.9987 | 1.0000 | 0.3240 | 0.6446 |
| reverse_light_off | 0.2863 | 0.2428 | 0.9906 | 0.9934 | 0.2898 | 0.4857 |
| reverse_light_on | 0.2452 | 0.2348 | 0.9843 | 0.9954 | 0.2712 | 0.5464 |
| fuzzing | 0.5878 | 0.2246 | 1.0000 | 1.0000 | 0.7403 | 0.8472 |
| accelerator | 0.3309 | 0.3046 | 0.9764 | 0.9916 | 0.3172 | 0.5566 |
| masq_correlated_signal | 0.2660 | 0.2704 | 0.9975 | 1.0000 | 0.2599 | 0.3231 |
| masq_max_engine_coolant_temp | 0.2948 | 0.2763 | 0.7998 | 0.5830 | 0.2623 | 0.5334 |
| masq_max_speedometer | 0.2764 | 0.2650 | 0.9989 | 0.9999 | 0.2764 | 0.6214 |
| masq_reverse_light_off | 0.2909 | 0.2482 | 0.9878 | 0.9919 | 0.2602 | 0.4670 |
| masq_reverse_light_on | 0.2541 | 0.2473 | 0.9685 | 0.9520 | 0.2376 | 0.5561 |

### 配對差值

| 比較 | 偽裝五類 AUROC 差（百分點） |
|---|---:|
| public_all | -1.50 ± 2.18 |
| teacher_on_mixed | +68.91 ± 3.27 |
| public_attacks_ssl | +0.22 ± 2.41 |
| public_attacks_distilled | +45.03 ± 5.30 |
| teacher_on_normal | +24.09 ± 1.35 |
| teacher_vs_labels | +4.51 ± 6.14 |

### 留一類結果

| 留出家族 | 組別 | 攻擊 | 完整包 AUC | 留類包 AUC | 差（百分點） |
|---|---|---|---:|---:|---:|
| correlated_signal | A-prime | correlated_signal | 0.3333 | 0.3433 | +0.99 |
| correlated_signal | A-prime | masq_correlated_signal | 0.2704 | 0.2404 | -3.00 |
| correlated_signal | B | correlated_signal | 0.9976 | 0.8085 | -18.90 |
| correlated_signal | B | masq_correlated_signal | 0.9975 | 0.7373 | -26.01 |
| correlated_signal | C | correlated_signal | 1.0000 | 0.8661 | -13.39 |
| correlated_signal | C | masq_correlated_signal | 1.0000 | 0.8257 | -17.43 |
| max_speedometer | A-prime | max_speedometer | 0.2696 | 0.2765 | +0.69 |
| max_speedometer | A-prime | masq_max_speedometer | 0.2650 | 0.2556 | -0.95 |
| max_speedometer | B | max_speedometer | 0.9987 | 0.9959 | -0.28 |
| max_speedometer | B | masq_max_speedometer | 0.9989 | 0.9955 | -0.34 |
| max_speedometer | C | max_speedometer | 1.0000 | 0.9990 | -0.10 |
| max_speedometer | C | masq_max_speedometer | 0.9999 | 0.9980 | -0.19 |
| reverse_light_off | A-prime | reverse_light_off | 0.2428 | 0.2389 | -0.39 |
| reverse_light_off | A-prime | masq_reverse_light_off | 0.2482 | 0.2199 | -2.83 |
| reverse_light_off | B | reverse_light_off | 0.9906 | 0.8566 | -13.39 |
| reverse_light_off | B | masq_reverse_light_off | 0.9878 | 0.7864 | -20.14 |
| reverse_light_off | C | reverse_light_off | 0.9934 | 0.9246 | -6.88 |
| reverse_light_off | C | masq_reverse_light_off | 0.9919 | 0.8867 | -10.52 |
| reverse_light_on | A-prime | reverse_light_on | 0.2348 | 0.2429 | +0.81 |
| reverse_light_on | A-prime | masq_reverse_light_on | 0.2473 | 0.2425 | -0.48 |
| reverse_light_on | B | reverse_light_on | 0.9843 | 0.9853 | +0.10 |
| reverse_light_on | B | masq_reverse_light_on | 0.9685 | 0.9336 | -3.49 |
| reverse_light_on | C | reverse_light_on | 0.9954 | 0.9977 | +0.23 |
| reverse_light_on | C | masq_reverse_light_on | 0.9520 | 0.9783 | +2.63 |
| fuzzing | A-prime | fuzzing | 0.2246 | 0.5801 | +35.55 |
| fuzzing | B | fuzzing | 1.0000 | 0.9872 | -1.28 |
| fuzzing | C | fuzzing | 1.0000 | 0.9961 | -0.39 |
| accelerator | A-prime | accelerator | 0.3046 | 0.2953 | -0.94 |
| accelerator | B | accelerator | 0.9764 | 0.8083 | -16.81 |
| accelerator | C | accelerator | 0.9916 | 0.8615 | -13.01 |

## Teacher 排序一致性

| 組別 | 全體 | 正常 | 攻擊 |
|---|---:|---:|---:|
| B | 0.6392 | 0.2377 | 0.0596 |
| E | 0.0846 | 0.2651 | 0.0849 |

## 選定 checkpoint

| Run | optimizer 更新步數 |
|---|---:|
| all-A-s0 | 468 |
| all-A-prime-s0 | 156 |
| all-B-s0 | 156 |
| all-C-s0 | 156 |
| all-A-prime-normal-s0 | 936 |
| all-E-s0 | 312 |
| correlated_signal-A-prime-s0 | 156 |
| correlated_signal-B-s0 | 156 |
| correlated_signal-C-s0 | 936 |
| max_speedometer-A-prime-s0 | 156 |
| max_speedometer-B-s0 | 156 |
| max_speedometer-C-s0 | 156 |
| reverse_light_off-A-prime-s0 | 936 |
| reverse_light_off-B-s0 | 156 |
| reverse_light_off-C-s0 | 936 |
| reverse_light_on-A-prime-s0 | 468 |
| reverse_light_on-B-s0 | 156 |
| reverse_light_on-C-s0 | 936 |
| fuzzing-A-prime-s0 | 468 |
| fuzzing-B-s0 | 156 |
| fuzzing-C-s0 | 936 |
| accelerator-A-prime-s0 | 936 |
| accelerator-B-s0 | 156 |
| accelerator-C-s0 | 468 |
| all-A-s1 | 156 |
| all-A-prime-s1 | 156 |
| all-B-s1 | 312 |
| all-C-s1 | 936 |
| all-A-prime-normal-s1 | 156 |
| all-E-s1 | 312 |
| correlated_signal-A-prime-s1 | 936 |
| correlated_signal-B-s1 | 312 |
| correlated_signal-C-s1 | 468 |
| max_speedometer-A-prime-s1 | 936 |
| max_speedometer-B-s1 | 156 |
| max_speedometer-C-s1 | 312 |
| reverse_light_off-A-prime-s1 | 312 |
| reverse_light_off-B-s1 | 312 |
| reverse_light_off-C-s1 | 312 |
| reverse_light_on-A-prime-s1 | 156 |
| reverse_light_on-B-s1 | 312 |
| reverse_light_on-C-s1 | 468 |
| fuzzing-A-prime-s1 | 312 |
| fuzzing-B-s1 | 156 |
| fuzzing-C-s1 | 312 |
| accelerator-A-prime-s1 | 156 |
| accelerator-B-s1 | 156 |
| accelerator-C-s1 | 156 |
| all-A-s2 | 468 |
| all-A-prime-s2 | 936 |
| all-B-s2 | 156 |
| all-C-s2 | 312 |
| all-A-prime-normal-s2 | 312 |
| all-E-s2 | 312 |
| correlated_signal-A-prime-s2 | 936 |
| correlated_signal-B-s2 | 312 |
| correlated_signal-C-s2 | 936 |
| max_speedometer-A-prime-s2 | 936 |
| max_speedometer-B-s2 | 312 |
| max_speedometer-C-s2 | 468 |
| reverse_light_off-A-prime-s2 | 936 |
| reverse_light_off-B-s2 | 156 |
| reverse_light_off-C-s2 | 156 |
| reverse_light_on-A-prime-s2 | 936 |
| reverse_light_on-B-s2 | 312 |
| reverse_light_on-C-s2 | 936 |
| fuzzing-A-prime-s2 | 468 |
| fuzzing-B-s2 | 156 |
| fuzzing-C-s2 | 312 |
| accelerator-A-prime-s2 | 936 |
| accelerator-B-s2 | 156 |
| accelerator-C-s2 | 936 |
