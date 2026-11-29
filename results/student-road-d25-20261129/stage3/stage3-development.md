# ROAD Student 開發集結果

各組依部署分數的開發集 macro AUROC 選 checkpoint，同分取較早步數。留類組的選模分數排除該家族。共同打分使用同一選定 checkpoint。

| Run | 156 | 312 | 468 | 936 | 選定步數 | 共同打分 macro AUROC | 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| accelerator-A-prime-s0 | 0.358913 | 0.343681 | 0.348397 | 0.370389 | 936 | 0.370389 | 35.3 |
| accelerator-A-prime-s1 | 0.356250 | 0.352280 | 0.332263 | 0.342908 | 156 | 0.356250 | 22.1 |
| accelerator-A-prime-s2 | 0.360817 | 0.348279 | 0.389051 | 0.402680 | 936 | 0.402680 | 36.3 |
| accelerator-B-s0 | 0.998627 | 0.998042 | 0.995837 | 0.986951 | 156 | 0.359613 | 26.7 |
| accelerator-B-s1 | 0.997460 | 0.997203 | 0.987972 | 0.954390 | 156 | 0.360858 | 33.8 |
| accelerator-B-s2 | 0.998206 | 0.996571 | 0.989828 | 0.990136 | 156 | 0.373033 | 20.5 |
| accelerator-C-s0 | 0.995699 | 0.995756 | 0.997276 | 0.991486 | 468 | 0.390196 | 38.4 |
| accelerator-C-s1 | 0.990818 | 0.972049 | 0.962914 | 0.974518 | 156 | 0.385610 | 16.3 |
| accelerator-C-s2 | 0.999160 | 0.998606 | 0.998121 | 0.999308 | 936 | 0.372767 | 9.3 |
| all-A-prime-normal-s0 | 0.382571 | 0.406704 | 0.421009 | 0.446304 | 936 | 0.446304 | 9.3 |
| all-A-prime-normal-s1 | 0.408036 | 0.397972 | 0.396857 | 0.407118 | 156 | 0.408036 | 19.3 |
| all-A-prime-normal-s2 | 0.414243 | 0.437551 | 0.426346 | 0.421290 | 312 | 0.437551 | 12.8 |
| all-A-prime-s0 | 0.366521 | 0.350119 | 0.359024 | 0.363010 | 156 | 0.366521 | 32.3 |
| all-A-prime-s1 | 0.372302 | 0.363645 | 0.341840 | 0.363489 | 156 | 0.372302 | 13.0 |
| all-A-prime-s2 | 0.363357 | 0.353859 | 0.377947 | 0.392539 | 936 | 0.392539 | 18.1 |
| all-A-s0 | 0.376810 | 0.387285 | 0.427209 | 0.419249 | 468 | 0.427209 | 9.4 |
| all-A-s1 | 0.412507 | 0.392502 | 0.401421 | 0.408304 | 156 | 0.412507 | 6.4 |
| all-A-s2 | 0.425003 | 0.420140 | 0.458082 | 0.426762 | 468 | 0.458082 | 5.4 |
| all-B-s0 | 0.995926 | 0.992918 | 0.990241 | 0.981272 | 156 | 0.375626 | 35.5 |
| all-B-s1 | 0.995996 | 0.997297 | 0.996561 | 0.991295 | 312 | 0.379126 | 30.4 |
| all-B-s2 | 0.999865 | 0.999321 | 0.994088 | 0.987963 | 156 | 0.401500 | 21.4 |
| all-C-s0 | 0.999460 | 0.999064 | 0.999225 | 0.996553 | 156 | 0.409376 | 27.2 |
| all-C-s1 | 0.986147 | 0.995271 | 0.993811 | 0.995431 | 936 | 0.411923 | 20.7 |
| all-C-s2 | 0.998249 | 0.999359 | 0.998379 | 0.998916 | 312 | 0.397439 | 20.3 |
| all-E-s0 | 0.562831 | 0.571075 | 0.527616 | 0.550116 | 312 | 0.400428 | 10.8 |
| all-E-s1 | 0.535432 | 0.567468 | 0.540020 | 0.542904 | 312 | 0.420922 | 30.4 |
| all-E-s2 | 0.607094 | 0.625831 | 0.525178 | 0.522975 | 312 | 0.436993 | 20.9 |
| correlated_signal-A-prime-s0 | 0.363802 | 0.341499 | 0.356095 | 0.332452 | 156 | 0.363802 | 40.1 |
| correlated_signal-A-prime-s1 | 0.363696 | 0.363541 | 0.346916 | 0.422401 | 936 | 0.422401 | 38.9 |
| correlated_signal-A-prime-s2 | 0.360717 | 0.331359 | 0.386391 | 0.395763 | 936 | 0.395763 | 22.8 |
| correlated_signal-B-s0 | 0.994467 | 0.991520 | 0.988014 | 0.974311 | 156 | 0.349410 | 42.2 |
| correlated_signal-B-s1 | 0.996556 | 0.996723 | 0.994580 | 0.982563 | 312 | 0.344652 | 42.1 |
| correlated_signal-B-s2 | 0.989925 | 0.997977 | 0.993353 | 0.991864 | 312 | 0.368302 | 30.0 |
| correlated_signal-C-s0 | 0.994839 | 0.994298 | 0.997914 | 0.999308 | 936 | 0.371640 | 43.2 |
| correlated_signal-C-s1 | 0.988866 | 0.977142 | 0.995694 | 0.993269 | 468 | 0.379097 | 41.7 |
| correlated_signal-C-s2 | 0.998900 | 0.999822 | 0.999756 | 0.999864 | 936 | 0.376795 | 28.8 |
| fuzzing-A-prime-s0 | 0.380900 | 0.375686 | 0.390362 | 0.388576 | 468 | 0.390362 | 18.8 |
| fuzzing-A-prime-s1 | 0.370682 | 0.382711 | 0.352326 | 0.361410 | 312 | 0.382711 | 36.0 |
| fuzzing-A-prime-s2 | 0.384408 | 0.368882 | 0.416972 | 0.404844 | 468 | 0.416972 | 31.4 |
| fuzzing-B-s0 | 0.999935 | 0.999689 | 0.995426 | 0.981315 | 156 | 0.428066 | 37.6 |
| fuzzing-B-s1 | 0.996919 | 0.995386 | 0.984114 | 0.975582 | 156 | 0.356883 | 35.5 |
| fuzzing-B-s2 | 0.999639 | 0.999535 | 0.998182 | 0.995649 | 156 | 0.436153 | 27.1 |
| fuzzing-C-s0 | 0.997894 | 0.998300 | 0.998410 | 0.998851 | 936 | 0.428294 | 31.9 |
| fuzzing-C-s1 | 0.991379 | 0.995701 | 0.988962 | 0.988863 | 312 | 0.403324 | 38.4 |
| fuzzing-C-s2 | 0.998160 | 0.998863 | 0.998593 | 0.995899 | 312 | 0.394458 | 21.2 |
| max_speedometer-A-prime-s0 | 0.341319 | 0.320522 | 0.316461 | 0.337656 | 156 | 0.341319 | 24.3 |
| max_speedometer-A-prime-s1 | 0.337831 | 0.329331 | 0.297136 | 0.367194 | 936 | 0.367194 | 26.2 |
| max_speedometer-A-prime-s2 | 0.327290 | 0.320298 | 0.366653 | 0.416509 | 936 | 0.416509 | 34.8 |
| max_speedometer-B-s0 | 0.991428 | 0.988023 | 0.979191 | 0.969152 | 156 | 0.352381 | 22.2 |
| max_speedometer-B-s1 | 0.993583 | 0.992464 | 0.984741 | 0.975203 | 156 | 0.359169 | 33.1 |
| max_speedometer-B-s2 | 0.995381 | 0.998008 | 0.992952 | 0.983019 | 312 | 0.376102 | 40.3 |
| max_speedometer-C-s0 | 0.993177 | 0.991934 | 0.992677 | 0.991845 | 156 | 0.366453 | 22.4 |
| max_speedometer-C-s1 | 0.982427 | 0.993305 | 0.990239 | 0.981130 | 312 | 0.323920 | 34.0 |
| max_speedometer-C-s2 | 0.998561 | 0.998955 | 0.999730 | 0.998402 | 468 | 0.327628 | 40.5 |
| reverse_light_off-A-prime-s0 | 0.384634 | 0.375181 | 0.388320 | 0.388516 | 936 | 0.388516 | 26.4 |
| reverse_light_off-A-prime-s1 | 0.358228 | 0.390322 | 0.358934 | 0.384609 | 312 | 0.390322 | 18.7 |
| reverse_light_off-A-prime-s2 | 0.383030 | 0.356170 | 0.398543 | 0.421473 | 936 | 0.421473 | 36.3 |
| reverse_light_off-B-s0 | 0.993120 | 0.989647 | 0.992630 | 0.976775 | 156 | 0.392175 | 21.9 |
| reverse_light_off-B-s1 | 0.996797 | 0.998383 | 0.996967 | 0.986495 | 312 | 0.411603 | 38.3 |
| reverse_light_off-B-s2 | 0.998156 | 0.995022 | 0.988264 | 0.976417 | 156 | 0.411633 | 27.7 |
| reverse_light_off-C-s0 | 0.998914 | 0.999837 | 0.999925 | 0.999963 | 936 | 0.435508 | 26.6 |
| reverse_light_off-C-s1 | 0.991939 | 0.995239 | 0.993386 | 0.992414 | 312 | 0.384189 | 40.4 |
| reverse_light_off-C-s2 | 0.999889 | 0.999698 | 0.999644 | 0.999855 | 156 | 0.425014 | 32.1 |
| reverse_light_on-A-prime-s0 | 0.369630 | 0.365528 | 0.384508 | 0.379455 | 468 | 0.384508 | 32.4 |
| reverse_light_on-A-prime-s1 | 0.386748 | 0.379044 | 0.377239 | 0.372742 | 156 | 0.386748 | 20.6 |
| reverse_light_on-A-prime-s2 | 0.384637 | 0.381895 | 0.414309 | 0.458245 | 936 | 0.458245 | 39.3 |
| reverse_light_on-B-s0 | 0.995445 | 0.992755 | 0.992872 | 0.988445 | 156 | 0.379698 | 24.9 |
| reverse_light_on-B-s1 | 0.996719 | 0.997355 | 0.992908 | 0.988575 | 312 | 0.383935 | 34.8 |
| reverse_light_on-B-s2 | 0.993369 | 0.998730 | 0.996212 | 0.980691 | 312 | 0.424702 | 21.2 |
| reverse_light_on-C-s0 | 0.999848 | 0.999937 | 0.999945 | 0.999977 | 936 | 0.440154 | 19.7 |
| reverse_light_on-C-s1 | 0.999125 | 0.999764 | 0.999848 | 0.999591 | 468 | 0.430886 | 41.5 |
| reverse_light_on-C-s2 | 0.987350 | 0.994789 | 0.996622 | 0.998334 | 936 | 0.439809 | 38.0 |

## 選定 checkpoint 的逐類結果

### accelerator-A-prime-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.565728`。
- final 更新步數 936，`local_mlm=3.516329`、`public_mlm=3.587147`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.392725 | 0.392725 |
| max_speedometer | 80 | 0.571538 | 0.571538 |
| reverse_light_off | 80 | 0.214650 | 0.214650 |
| reverse_light_on | 80 | 0.323675 | 0.323675 |
| fuzzing | 40 | 0.515575 | 0.515575 |
| masq_correlated_signal | 80 | 0.407375 | 0.407375 |
| masq_max_speedometer | 80 | 0.436812 | 0.436812 |
| masq_reverse_light_off | 80 | 0.216250 | 0.216250 |
| masq_reverse_light_on | 80 | 0.254900 | 0.254900 |

### accelerator-A-prime-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.477523`。
- final 更新步數 936，`local_mlm=3.463106`、`public_mlm=3.373291`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.371844 | 0.371844 |
| max_speedometer | 80 | 0.457363 | 0.457363 |
| reverse_light_off | 80 | 0.332250 | 0.332250 |
| reverse_light_on | 80 | 0.294075 | 0.294075 |
| fuzzing | 40 | 0.296600 | 0.296600 |
| masq_correlated_signal | 80 | 0.358325 | 0.358325 |
| masq_max_speedometer | 80 | 0.414237 | 0.414237 |
| masq_reverse_light_off | 80 | 0.378675 | 0.378675 |
| masq_reverse_light_on | 80 | 0.302881 | 0.302881 |

### accelerator-A-prime-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417621`。
- final 更新步數 936，`local_mlm=3.513178`、`public_mlm=3.483518`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.429225 | 0.429225 |
| max_speedometer | 80 | 0.580775 | 0.580775 |
| reverse_light_off | 80 | 0.339400 | 0.339400 |
| reverse_light_on | 80 | 0.305919 | 0.305919 |
| fuzzing | 40 | 0.462650 | 0.462650 |
| masq_correlated_signal | 80 | 0.416050 | 0.416050 |
| masq_max_speedometer | 80 | 0.480925 | 0.480925 |
| masq_reverse_light_off | 80 | 0.351600 | 0.351600 |
| masq_reverse_light_on | 80 | 0.257575 | 0.257575 |

### accelerator-B-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.752155／0.162677／0.049978。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.565728`、`teacher_mse=1.151158`。
- final 更新步數 936，`local_mlm=3.532206`、`public_mlm=3.608856`、`teacher_mse=0.014583`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.429663 |
| max_speedometer | 80 | 1.000000 | 0.480588 |
| reverse_light_off | 80 | 0.999762 | 0.290087 |
| reverse_light_on | 80 | 0.994812 | 0.319387 |
| fuzzing | 40 | 1.000000 | 0.161900 |
| masq_correlated_signal | 80 | 1.000000 | 0.454850 |
| masq_max_speedometer | 80 | 1.000000 | 0.443862 |
| masq_reverse_light_off | 80 | 0.999725 | 0.336931 |
| masq_reverse_light_on | 80 | 0.993344 | 0.319250 |

### accelerator-B-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.737308／0.142939／-0.079223。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.477523`、`teacher_mse=0.555600`。
- final 更新步數 936，`local_mlm=3.484782`、`public_mlm=3.392782`、`teacher_mse=0.017431`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.999912 | 0.371563 |
| max_speedometer | 80 | 0.999537 | 0.451138 |
| reverse_light_off | 80 | 0.997713 | 0.318763 |
| reverse_light_on | 80 | 0.993975 | 0.361262 |
| fuzzing | 40 | 1.000000 | 0.224275 |
| masq_correlated_signal | 80 | 0.999875 | 0.358488 |
| masq_max_speedometer | 80 | 0.999125 | 0.409700 |
| masq_reverse_light_off | 80 | 0.996275 | 0.377425 |
| masq_reverse_light_on | 80 | 0.990725 | 0.375113 |

### accelerator-B-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.767934／0.171855／0.246910。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417621`、`teacher_mse=0.941025`。
- final 更新步數 936，`local_mlm=3.535521`、`public_mlm=3.497205`、`teacher_mse=0.020770`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.999337 | 0.370937 |
| max_speedometer | 80 | 0.999125 | 0.513600 |
| reverse_light_off | 80 | 0.999350 | 0.296187 |
| reverse_light_on | 80 | 0.994775 | 0.361075 |
| fuzzing | 40 | 1.000000 | 0.237275 |
| masq_correlated_signal | 80 | 0.999263 | 0.404425 |
| masq_max_speedometer | 80 | 0.999637 | 0.453887 |
| masq_reverse_light_off | 80 | 0.999750 | 0.361575 |
| masq_reverse_light_on | 80 | 0.992613 | 0.358337 |

### accelerator-C-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.565728`、`label_bce=0.820940`。
- final 更新步數 936，`local_mlm=3.523645`、`public_mlm=3.595567`、`label_bce=0.001020`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.447600 |
| max_speedometer | 80 | 1.000000 | 0.591387 |
| reverse_light_off | 80 | 0.998450 | 0.217700 |
| reverse_light_on | 80 | 0.999637 | 0.349237 |
| fuzzing | 40 | 1.000000 | 0.307650 |
| masq_correlated_signal | 80 | 1.000000 | 0.461087 |
| masq_max_speedometer | 80 | 1.000000 | 0.545637 |
| masq_reverse_light_off | 80 | 0.991075 | 0.255713 |
| masq_reverse_light_on | 80 | 0.986325 | 0.335750 |

### accelerator-C-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.477523`、`label_bce=0.703334`。
- final 更新步數 936，`local_mlm=3.467489`、`public_mlm=3.380672`、`label_bce=0.000150`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.414200 |
| max_speedometer | 80 | 0.997038 | 0.483750 |
| reverse_light_off | 80 | 0.998175 | 0.316500 |
| reverse_light_on | 80 | 0.975600 | 0.345863 |
| fuzzing | 40 | 0.999925 | 0.298925 |
| masq_correlated_signal | 80 | 0.999988 | 0.401725 |
| masq_max_speedometer | 80 | 0.995950 | 0.449163 |
| masq_reverse_light_off | 80 | 0.999687 | 0.391375 |
| masq_reverse_light_on | 80 | 0.951000 | 0.368988 |

### accelerator-C-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417621`、`label_bce=0.694707`。
- final 更新步數 936，`local_mlm=3.518772`、`public_mlm=3.484737`、`label_bce=0.000100`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.349538 |
| max_speedometer | 80 | 1.000000 | 0.564031 |
| reverse_light_off | 80 | 0.995888 | 0.322225 |
| reverse_light_on | 80 | 0.999762 | 0.267481 |
| fuzzing | 40 | 1.000000 | 0.482450 |
| masq_correlated_signal | 80 | 1.000000 | 0.338813 |
| masq_max_speedometer | 80 | 1.000000 | 0.460713 |
| masq_reverse_light_off | 80 | 0.998150 | 0.346550 |
| masq_reverse_light_on | 80 | 0.999975 | 0.223100 |

### all-A-prime-normal-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.557375`。
- final 更新步數 936，`local_mlm=3.510627`、`public_mlm=3.489287`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.382862 | 0.382862 |
| max_speedometer | 80 | 0.656513 | 0.656513 |
| reverse_light_off | 80 | 0.362425 | 0.362425 |
| reverse_light_on | 80 | 0.390550 | 0.390550 |
| fuzzing | 40 | 0.873250 | 0.873250 |
| accelerator | 80 | 0.449300 | 0.449300 |
| masq_correlated_signal | 80 | 0.376325 | 0.376325 |
| masq_max_speedometer | 80 | 0.439462 | 0.439462 |
| masq_reverse_light_off | 80 | 0.287737 | 0.287737 |
| masq_reverse_light_on | 80 | 0.244613 | 0.244613 |

### all-A-prime-normal-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.477087`。
- final 更新步數 936，`local_mlm=3.449639`、`public_mlm=3.500616`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.394150 | 0.394150 |
| max_speedometer | 80 | 0.498600 | 0.498600 |
| reverse_light_off | 80 | 0.355963 | 0.355963 |
| reverse_light_on | 80 | 0.315337 | 0.315337 |
| fuzzing | 40 | 0.520575 | 0.520575 |
| accelerator | 80 | 0.427287 | 0.427287 |
| masq_correlated_signal | 80 | 0.385144 | 0.385144 |
| masq_max_speedometer | 80 | 0.456912 | 0.456912 |
| masq_reverse_light_off | 80 | 0.412737 | 0.412737 |
| masq_reverse_light_on | 80 | 0.313650 | 0.313650 |

### all-A-prime-normal-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.414857`。
- final 更新步數 936，`local_mlm=3.504582`、`public_mlm=3.474595`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.368550 | 0.368550 |
| max_speedometer | 80 | 0.533450 | 0.533450 |
| reverse_light_off | 80 | 0.320675 | 0.320675 |
| reverse_light_on | 80 | 0.354825 | 0.354825 |
| fuzzing | 40 | 0.859475 | 0.859475 |
| accelerator | 80 | 0.428725 | 0.428725 |
| masq_correlated_signal | 80 | 0.368088 | 0.368088 |
| masq_max_speedometer | 80 | 0.463400 | 0.463400 |
| masq_reverse_light_off | 80 | 0.353000 | 0.353000 |
| masq_reverse_light_on | 80 | 0.325325 | 0.325325 |

### all-A-prime-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.562405`。
- final 更新步數 936，`local_mlm=3.512210`、`public_mlm=3.645337`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.389962 | 0.389962 |
| max_speedometer | 80 | 0.483513 | 0.483513 |
| reverse_light_off | 80 | 0.256675 | 0.256675 |
| reverse_light_on | 80 | 0.345187 | 0.345187 |
| fuzzing | 40 | 0.243475 | 0.243475 |
| accelerator | 80 | 0.434937 | 0.434937 |
| masq_correlated_signal | 80 | 0.413287 | 0.413287 |
| masq_max_speedometer | 80 | 0.445900 | 0.445900 |
| masq_reverse_light_off | 80 | 0.300675 | 0.300675 |
| masq_reverse_light_on | 80 | 0.351600 | 0.351600 |

### all-A-prime-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.476819`。
- final 更新步數 936，`local_mlm=3.464272`、`public_mlm=3.376256`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.382163 | 0.382163 |
| max_speedometer | 80 | 0.468725 | 0.468725 |
| reverse_light_off | 80 | 0.339625 | 0.339625 |
| reverse_light_on | 80 | 0.307988 | 0.307988 |
| fuzzing | 40 | 0.310425 | 0.310425 |
| accelerator | 80 | 0.414175 | 0.414175 |
| masq_correlated_signal | 80 | 0.370787 | 0.370787 |
| masq_max_speedometer | 80 | 0.423975 | 0.423975 |
| masq_reverse_light_off | 80 | 0.389163 | 0.389163 |
| masq_reverse_light_on | 80 | 0.316000 | 0.316000 |

### all-A-prime-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.419781`。
- final 更新步數 936，`local_mlm=3.514189`、`public_mlm=3.518348`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.424325 | 0.424325 |
| max_speedometer | 80 | 0.598706 | 0.598706 |
| reverse_light_off | 80 | 0.291812 | 0.291812 |
| reverse_light_on | 80 | 0.305375 | 0.305375 |
| fuzzing | 40 | 0.401225 | 0.401225 |
| accelerator | 80 | 0.431850 | 0.431850 |
| masq_correlated_signal | 80 | 0.408275 | 0.408275 |
| masq_max_speedometer | 80 | 0.495581 | 0.495581 |
| masq_reverse_light_off | 80 | 0.306412 | 0.306412 |
| masq_reverse_light_on | 80 | 0.261825 | 0.261825 |

### all-A-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`。
- final 更新步數 936，`local_mlm=3.529963`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.449462 | 0.449462 |
| max_speedometer | 80 | 0.579500 | 0.579500 |
| reverse_light_off | 80 | 0.273450 | 0.273450 |
| reverse_light_on | 80 | 0.310875 | 0.310875 |
| fuzzing | 40 | 0.675125 | 0.675125 |
| accelerator | 80 | 0.425425 | 0.425425 |
| masq_correlated_signal | 80 | 0.464712 | 0.464712 |
| masq_max_speedometer | 80 | 0.519919 | 0.519919 |
| masq_reverse_light_off | 80 | 0.306275 | 0.306275 |
| masq_reverse_light_on | 80 | 0.267350 | 0.267350 |

### all-A-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`。
- final 更新步數 936，`local_mlm=3.477382`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.384113 | 0.384113 |
| max_speedometer | 80 | 0.476488 | 0.476488 |
| reverse_light_off | 80 | 0.391650 | 0.391650 |
| reverse_light_on | 80 | 0.349425 | 0.349425 |
| fuzzing | 40 | 0.463500 | 0.463500 |
| accelerator | 80 | 0.434912 | 0.434912 |
| masq_correlated_signal | 80 | 0.380500 | 0.380500 |
| masq_max_speedometer | 80 | 0.428450 | 0.428450 |
| masq_reverse_light_off | 80 | 0.457725 | 0.457725 |
| masq_reverse_light_on | 80 | 0.358312 | 0.358312 |

### all-A-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`。
- final 更新步數 936，`local_mlm=3.528272`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.367700 | 0.367700 |
| max_speedometer | 80 | 0.588550 | 0.588550 |
| reverse_light_off | 80 | 0.346350 | 0.346350 |
| reverse_light_on | 80 | 0.340963 | 0.340963 |
| fuzzing | 40 | 0.919400 | 0.919400 |
| accelerator | 80 | 0.428250 | 0.428250 |
| masq_correlated_signal | 80 | 0.367688 | 0.367688 |
| masq_max_speedometer | 80 | 0.524894 | 0.524894 |
| masq_reverse_light_off | 80 | 0.381037 | 0.381037 |
| masq_reverse_light_on | 80 | 0.315987 | 0.315987 |

### all-B-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.761857／0.156662／0.151222。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.562405`、`teacher_mse=2.070795`。
- final 更新步數 936，`local_mlm=3.536777`、`public_mlm=3.662727`、`teacher_mse=0.027135`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.425950 |
| max_speedometer | 80 | 0.999775 | 0.486262 |
| reverse_light_off | 80 | 0.997738 | 0.313725 |
| reverse_light_on | 80 | 0.995687 | 0.334994 |
| fuzzing | 40 | 1.000000 | 0.179375 |
| accelerator | 80 | 0.972513 | 0.457075 |
| masq_correlated_signal | 80 | 1.000000 | 0.449200 |
| masq_max_speedometer | 80 | 0.999413 | 0.431387 |
| masq_reverse_light_off | 80 | 0.997950 | 0.356075 |
| masq_reverse_light_on | 80 | 0.996188 | 0.322213 |

### all-B-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.741696／0.074302／0.055535。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.476819`、`teacher_mse=1.018709`。
- final 更新步數 936，`local_mlm=3.480517`、`public_mlm=3.386442`、`teacher_mse=0.019611`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.434213 |
| max_speedometer | 80 | 1.000000 | 0.515725 |
| reverse_light_off | 80 | 0.994600 | 0.314437 |
| reverse_light_on | 80 | 0.996275 | 0.297388 |
| fuzzing | 40 | 1.000000 | 0.281988 |
| accelerator | 80 | 0.992525 | 0.442075 |
| masq_correlated_signal | 80 | 1.000000 | 0.408413 |
| masq_max_speedometer | 80 | 0.999838 | 0.468913 |
| masq_reverse_light_off | 80 | 0.996513 | 0.348662 |
| masq_reverse_light_on | 80 | 0.993225 | 0.279450 |

### all-B-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.805020／0.201757／0.486175。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.419781`、`teacher_mse=0.967864`。
- final 更新步數 936，`local_mlm=3.536427`、`public_mlm=3.531168`、`teacher_mse=0.016883`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.999950 | 0.402938 |
| max_speedometer | 80 | 1.000000 | 0.552887 |
| reverse_light_off | 80 | 0.999925 | 0.306850 |
| reverse_light_on | 80 | 0.999713 | 0.367588 |
| fuzzing | 40 | 1.000000 | 0.265800 |
| accelerator | 80 | 0.999413 | 0.470450 |
| masq_correlated_signal | 80 | 0.999675 | 0.434875 |
| masq_max_speedometer | 80 | 0.999975 | 0.485337 |
| masq_reverse_light_off | 80 | 1.000000 | 0.366163 |
| masq_reverse_light_on | 80 | 1.000000 | 0.362113 |

### all-C-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.562405`、`label_bce=0.813644`。
- final 更新步數 936，`local_mlm=3.528088`、`public_mlm=3.646706`、`label_bce=0.000137`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.449288 |
| max_speedometer | 80 | 1.000000 | 0.488262 |
| reverse_light_off | 80 | 1.000000 | 0.316225 |
| reverse_light_on | 80 | 1.000000 | 0.365212 |
| fuzzing | 40 | 1.000000 | 0.281275 |
| accelerator | 80 | 0.997025 | 0.519238 |
| masq_correlated_signal | 80 | 1.000000 | 0.471988 |
| masq_max_speedometer | 80 | 1.000000 | 0.449275 |
| masq_reverse_light_off | 80 | 0.999962 | 0.366950 |
| masq_reverse_light_on | 80 | 0.997613 | 0.386044 |

### all-C-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.476819`、`label_bce=0.694633`。
- final 更新步數 936，`local_mlm=3.471768`、`public_mlm=3.388952`、`label_bce=0.000141`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.474038 |
| max_speedometer | 80 | 0.999988 | 0.550350 |
| reverse_light_off | 80 | 0.998700 | 0.359025 |
| reverse_light_on | 80 | 0.989925 | 0.247250 |
| fuzzing | 40 | 0.999850 | 0.422575 |
| accelerator | 80 | 0.999475 | 0.525225 |
| masq_correlated_signal | 80 | 1.000000 | 0.419563 |
| masq_max_speedometer | 80 | 0.999800 | 0.502400 |
| masq_reverse_light_off | 80 | 0.999162 | 0.393625 |
| masq_reverse_light_on | 80 | 0.967413 | 0.225175 |

### all-C-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.419781`、`label_bce=0.695488`。
- final 更新步數 936，`local_mlm=3.519624`、`public_mlm=3.514989`、`label_bce=0.000130`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.409087 |
| max_speedometer | 80 | 1.000000 | 0.537687 |
| reverse_light_off | 80 | 0.996938 | 0.318512 |
| reverse_light_on | 80 | 0.999800 | 0.314412 |
| fuzzing | 40 | 1.000000 | 0.359350 |
| accelerator | 80 | 0.999112 | 0.452200 |
| masq_correlated_signal | 80 | 1.000000 | 0.421844 |
| masq_max_speedometer | 80 | 1.000000 | 0.495437 |
| masq_reverse_light_off | 80 | 0.997738 | 0.359725 |
| masq_reverse_light_on | 80 | 1.000000 | 0.306138 |

### all-E-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.203170／0.324165／0.003356。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.557375`、`teacher_mse=1.242812`。
- final 更新步數 936，`local_mlm=3.552019`、`public_mlm=3.533632`、`teacher_mse=0.076289`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.547288 | 0.454450 |
| max_speedometer | 80 | 0.399900 | 0.478600 |
| reverse_light_off | 80 | 0.536188 | 0.258588 |
| reverse_light_on | 80 | 0.726688 | 0.324887 |
| fuzzing | 40 | 0.743350 | 0.376750 |
| accelerator | 80 | 0.578612 | 0.460987 |
| masq_correlated_signal | 80 | 0.535525 | 0.502244 |
| masq_max_speedometer | 80 | 0.376038 | 0.462675 |
| masq_reverse_light_off | 80 | 0.527238 | 0.344162 |
| masq_reverse_light_on | 80 | 0.739925 | 0.340938 |

### all-E-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.157458／0.264204／-0.154263。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.477087`、`teacher_mse=0.735665`。
- final 更新步數 936，`local_mlm=3.490981`、`public_mlm=3.526810`、`teacher_mse=0.125628`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.646450 | 0.437462 |
| max_speedometer | 80 | 0.532362 | 0.497875 |
| reverse_light_off | 80 | 0.401537 | 0.317312 |
| reverse_light_on | 80 | 0.684225 | 0.275162 |
| fuzzing | 40 | 0.586550 | 0.594125 |
| accelerator | 80 | 0.599850 | 0.510088 |
| masq_correlated_signal | 80 | 0.659275 | 0.429712 |
| masq_max_speedometer | 80 | 0.512575 | 0.466294 |
| masq_reverse_light_off | 80 | 0.429963 | 0.387288 |
| masq_reverse_light_on | 80 | 0.621888 | 0.293900 |

### all-E-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.264865／0.294117／0.025517。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.414857`、`teacher_mse=0.899196`。
- final 更新步數 936，`local_mlm=3.553830`、`public_mlm=3.513462`、`teacher_mse=0.092703`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.532288 | 0.457250 |
| max_speedometer | 80 | 0.778863 | 0.420337 |
| reverse_light_off | 80 | 0.464187 | 0.417025 |
| reverse_light_on | 80 | 0.687187 | 0.248113 |
| fuzzing | 40 | 0.867000 | 0.860750 |
| accelerator | 80 | 0.687750 | 0.360162 |
| masq_correlated_signal | 80 | 0.514188 | 0.464338 |
| masq_max_speedometer | 80 | 0.724537 | 0.384663 |
| masq_reverse_light_off | 80 | 0.405375 | 0.506125 |
| masq_reverse_light_on | 80 | 0.596938 | 0.251163 |

### correlated_signal-A-prime-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.561744`。
- final 更新步數 936，`local_mlm=3.517958`、`public_mlm=3.566719`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| max_speedometer | 80 | 0.482050 | 0.482050 |
| reverse_light_off | 80 | 0.274238 | 0.274238 |
| reverse_light_on | 80 | 0.334763 | 0.334763 |
| fuzzing | 40 | 0.286000 | 0.286000 |
| accelerator | 80 | 0.433038 | 0.433038 |
| masq_max_speedometer | 80 | 0.440613 | 0.440613 |
| masq_reverse_light_off | 80 | 0.321400 | 0.321400 |
| masq_reverse_light_on | 80 | 0.338313 | 0.338313 |

### correlated_signal-A-prime-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.476081`。
- final 更新步數 936，`local_mlm=3.462308`、`public_mlm=3.384864`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| max_speedometer | 80 | 0.613006 | 0.613006 |
| reverse_light_off | 80 | 0.400750 | 0.400750 |
| reverse_light_on | 80 | 0.295675 | 0.295675 |
| fuzzing | 40 | 0.433800 | 0.433800 |
| accelerator | 80 | 0.474787 | 0.474787 |
| masq_max_speedometer | 80 | 0.525000 | 0.525000 |
| masq_reverse_light_off | 80 | 0.380700 | 0.380700 |
| masq_reverse_light_on | 80 | 0.255487 | 0.255487 |

### correlated_signal-A-prime-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.418418`。
- final 更新步數 936，`local_mlm=3.515558`、`public_mlm=3.537800`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| max_speedometer | 80 | 0.585750 | 0.585750 |
| reverse_light_off | 80 | 0.339125 | 0.339125 |
| reverse_light_on | 80 | 0.302700 | 0.302700 |
| fuzzing | 40 | 0.425325 | 0.425325 |
| accelerator | 80 | 0.432625 | 0.432625 |
| masq_max_speedometer | 80 | 0.479287 | 0.479287 |
| masq_reverse_light_off | 80 | 0.345250 | 0.345250 |
| masq_reverse_light_on | 80 | 0.256037 | 0.256037 |

### correlated_signal-B-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.745896／0.153384／0.341241。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.561744`、`teacher_mse=1.268468`。
- final 更新步數 936，`local_mlm=3.535514`、`public_mlm=3.595260`、`teacher_mse=0.017869`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| max_speedometer | 80 | 0.999988 | 0.474325 |
| reverse_light_off | 80 | 0.999725 | 0.278187 |
| reverse_light_on | 80 | 0.997263 | 0.321012 |
| fuzzing | 40 | 1.000000 | 0.192450 |
| accelerator | 80 | 0.961825 | 0.456694 |
| masq_max_speedometer | 80 | 0.999925 | 0.434450 |
| masq_reverse_light_off | 80 | 0.999250 | 0.325950 |
| masq_reverse_light_on | 80 | 0.997762 | 0.312213 |

### correlated_signal-B-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.739489／0.132761／0.261108。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.476081`、`teacher_mse=0.839551`。
- final 更新步數 936，`local_mlm=3.480499`、`public_mlm=3.403371`、`teacher_mse=0.016490`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| max_speedometer | 80 | 0.999850 | 0.524537 |
| reverse_light_off | 80 | 0.999250 | 0.271050 |
| reverse_light_on | 80 | 0.991663 | 0.285338 |
| fuzzing | 40 | 1.000000 | 0.219625 |
| accelerator | 80 | 0.992150 | 0.410200 |
| masq_max_speedometer | 80 | 0.999925 | 0.475287 |
| masq_reverse_light_off | 80 | 0.999563 | 0.307013 |
| masq_reverse_light_on | 80 | 0.991387 | 0.264163 |

### correlated_signal-B-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.776738／0.252323／0.358466。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.418418`、`teacher_mse=0.850581`。
- final 更新步數 936，`local_mlm=3.535208`、`public_mlm=3.556118`、`teacher_mse=0.018076`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| max_speedometer | 80 | 0.999975 | 0.502075 |
| reverse_light_off | 80 | 0.999413 | 0.303812 |
| reverse_light_on | 80 | 0.993712 | 0.313475 |
| fuzzing | 40 | 1.000000 | 0.327025 |
| accelerator | 80 | 0.996400 | 0.424588 |
| masq_max_speedometer | 80 | 1.000000 | 0.428325 |
| masq_reverse_light_off | 80 | 0.999563 | 0.352438 |
| masq_reverse_light_on | 80 | 0.994750 | 0.294675 |

### correlated_signal-C-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.561744`、`label_bce=0.818814`。
- final 更新步數 936，`local_mlm=3.526091`、`public_mlm=3.580523`、`label_bce=0.000210`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| max_speedometer | 80 | 1.000000 | 0.557850 |
| reverse_light_off | 80 | 1.000000 | 0.211000 |
| reverse_light_on | 80 | 0.999950 | 0.307781 |
| fuzzing | 40 | 0.999025 | 0.448800 |
| accelerator | 80 | 0.997950 | 0.464238 |
| masq_max_speedometer | 80 | 1.000000 | 0.483875 |
| masq_reverse_light_off | 80 | 1.000000 | 0.235487 |
| masq_reverse_light_on | 80 | 0.997537 | 0.264087 |

### correlated_signal-C-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.476081`、`label_bce=0.681377`。
- final 更新步數 936，`local_mlm=3.472363`、`public_mlm=3.396439`、`label_bce=0.000179`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| max_speedometer | 80 | 1.000000 | 0.523275 |
| reverse_light_off | 80 | 0.999613 | 0.323213 |
| reverse_light_on | 80 | 0.992788 | 0.304525 |
| fuzzing | 40 | 0.999000 | 0.296850 |
| accelerator | 80 | 0.998875 | 0.478013 |
| masq_max_speedometer | 80 | 0.999950 | 0.471350 |
| masq_reverse_light_off | 80 | 0.998912 | 0.357612 |
| masq_reverse_light_on | 80 | 0.976413 | 0.277938 |

### correlated_signal-C-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.418418`、`label_bce=0.689836`。
- final 更新步數 936，`local_mlm=3.520162`、`public_mlm=3.539644`、`label_bce=0.000142`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| max_speedometer | 80 | 1.000000 | 0.561213 |
| reverse_light_off | 80 | 0.999788 | 0.290787 |
| reverse_light_on | 80 | 0.999750 | 0.297425 |
| fuzzing | 40 | 1.000000 | 0.452150 |
| accelerator | 80 | 0.999500 | 0.420913 |
| masq_max_speedometer | 80 | 1.000000 | 0.439738 |
| masq_reverse_light_off | 80 | 0.999925 | 0.302438 |
| masq_reverse_light_on | 80 | 0.999950 | 0.249700 |

### fuzzing-A-prime-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.563655`。
- final 更新步數 936，`local_mlm=3.511431`、`public_mlm=3.631950`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.436387 | 0.436387 |
| max_speedometer | 80 | 0.592838 | 0.592838 |
| reverse_light_off | 80 | 0.209563 | 0.209563 |
| reverse_light_on | 80 | 0.329813 | 0.329813 |
| accelerator | 80 | 0.459987 | 0.459987 |
| masq_correlated_signal | 80 | 0.437937 | 0.437937 |
| masq_max_speedometer | 80 | 0.515837 | 0.515837 |
| masq_reverse_light_off | 80 | 0.239875 | 0.239875 |
| masq_reverse_light_on | 80 | 0.291025 | 0.291025 |

### fuzzing-A-prime-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.479530`。
- final 更新步數 936，`local_mlm=3.461044`、`public_mlm=3.412786`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.398050 | 0.398050 |
| max_speedometer | 80 | 0.548863 | 0.548863 |
| reverse_light_off | 80 | 0.283037 | 0.283037 |
| reverse_light_on | 80 | 0.312825 | 0.312825 |
| accelerator | 80 | 0.430250 | 0.430250 |
| masq_correlated_signal | 80 | 0.365737 | 0.365737 |
| masq_max_speedometer | 80 | 0.489463 | 0.489463 |
| masq_reverse_light_off | 80 | 0.325738 | 0.325738 |
| masq_reverse_light_on | 80 | 0.290438 | 0.290438 |

### fuzzing-A-prime-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417685`。
- final 更新步數 936，`local_mlm=3.514573`、`public_mlm=3.518404`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.450675 | 0.450675 |
| max_speedometer | 80 | 0.624138 | 0.624138 |
| reverse_light_off | 80 | 0.318575 | 0.318575 |
| reverse_light_on | 80 | 0.337213 | 0.337213 |
| accelerator | 80 | 0.411100 | 0.411100 |
| masq_correlated_signal | 80 | 0.444119 | 0.444119 |
| masq_max_speedometer | 80 | 0.544037 | 0.544037 |
| masq_reverse_light_off | 80 | 0.324238 | 0.324238 |
| masq_reverse_light_on | 80 | 0.298650 | 0.298650 |

### fuzzing-B-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.763256／0.169388／0.129592。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.563655`、`teacher_mse=1.535915`。
- final 更新步數 936，`local_mlm=3.543076`、`public_mlm=3.655532`、`teacher_mse=0.019524`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.443769 |
| max_speedometer | 80 | 1.000000 | 0.498188 |
| reverse_light_off | 80 | 0.999988 | 0.352212 |
| reverse_light_on | 80 | 0.999938 | 0.368125 |
| accelerator | 80 | 0.999725 | 0.478538 |
| masq_correlated_signal | 80 | 1.000000 | 0.474600 |
| masq_max_speedometer | 80 | 1.000000 | 0.461075 |
| masq_reverse_light_off | 80 | 0.999888 | 0.404875 |
| masq_reverse_light_on | 80 | 0.999875 | 0.371213 |

### fuzzing-B-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.744772／0.186816／-0.113954。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.479530`、`teacher_mse=0.939184`。
- final 更新步數 936，`local_mlm=3.477570`、`public_mlm=3.430058`、`teacher_mse=0.036833`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.303887 |
| max_speedometer | 80 | 0.999862 | 0.449987 |
| reverse_light_off | 80 | 0.999988 | 0.290975 |
| reverse_light_on | 80 | 0.998050 | 0.338388 |
| accelerator | 80 | 0.979938 | 0.412813 |
| masq_correlated_signal | 80 | 1.000000 | 0.310400 |
| masq_max_speedometer | 80 | 0.998900 | 0.399338 |
| masq_reverse_light_off | 80 | 1.000000 | 0.351287 |
| masq_reverse_light_on | 80 | 0.995537 | 0.354875 |

### fuzzing-B-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.773956／0.175757／0.241427。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417685`、`teacher_mse=1.094004`。
- final 更新步數 936，`local_mlm=3.539307`、`public_mlm=3.537211`、`teacher_mse=0.026571`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.433700 |
| max_speedometer | 80 | 0.999975 | 0.483287 |
| reverse_light_off | 80 | 0.999950 | 0.336275 |
| reverse_light_on | 80 | 0.999575 | 0.419000 |
| accelerator | 80 | 0.997550 | 0.522575 |
| masq_correlated_signal | 80 | 1.000000 | 0.476169 |
| masq_max_speedometer | 80 | 0.999975 | 0.428106 |
| masq_reverse_light_off | 80 | 0.999737 | 0.401550 |
| masq_reverse_light_on | 80 | 0.999988 | 0.424712 |

### fuzzing-C-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.563655`、`label_bce=0.819669`。
- final 更新步數 936，`local_mlm=3.521444`、`public_mlm=3.637735`、`label_bce=0.000189`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.502750 |
| max_speedometer | 80 | 1.000000 | 0.621363 |
| reverse_light_off | 80 | 1.000000 | 0.279000 |
| reverse_light_on | 80 | 0.999950 | 0.302275 |
| accelerator | 80 | 0.997487 | 0.521787 |
| masq_correlated_signal | 80 | 1.000000 | 0.514850 |
| masq_max_speedometer | 80 | 1.000000 | 0.561800 |
| masq_reverse_light_off | 80 | 1.000000 | 0.300250 |
| masq_reverse_light_on | 80 | 0.992225 | 0.250575 |

### fuzzing-C-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.479530`、`label_bce=0.685151`。
- final 更新步數 936，`local_mlm=3.470439`、`public_mlm=3.426994`、`label_bce=0.000175`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.999975 | 0.470200 |
| max_speedometer | 80 | 0.998150 | 0.590050 |
| reverse_light_off | 80 | 0.999925 | 0.282938 |
| reverse_light_on | 80 | 0.996088 | 0.298225 |
| accelerator | 80 | 0.999300 | 0.439050 |
| masq_correlated_signal | 80 | 0.999962 | 0.390100 |
| masq_max_speedometer | 80 | 0.995162 | 0.537613 |
| masq_reverse_light_off | 80 | 0.999988 | 0.344100 |
| masq_reverse_light_on | 80 | 0.972762 | 0.277637 |

### fuzzing-C-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417685`、`label_bce=0.698104`。
- final 更新步數 936，`local_mlm=3.518415`、`public_mlm=3.515874`、`label_bce=0.000251`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.397650 |
| max_speedometer | 80 | 0.997050 | 0.536000 |
| reverse_light_off | 80 | 0.999750 | 0.337650 |
| reverse_light_on | 80 | 0.999325 | 0.290825 |
| accelerator | 80 | 0.999812 | 0.430412 |
| masq_correlated_signal | 80 | 1.000000 | 0.400763 |
| masq_max_speedometer | 80 | 0.993912 | 0.490337 |
| masq_reverse_light_off | 80 | 0.999912 | 0.385713 |
| masq_reverse_light_on | 80 | 1.000000 | 0.280775 |

### max_speedometer-A-prime-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.565138`。
- final 更新步數 936，`local_mlm=3.516421`、`public_mlm=3.626204`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.400200 | 0.400200 |
| reverse_light_off | 80 | 0.242388 | 0.242388 |
| reverse_light_on | 80 | 0.346013 | 0.346013 |
| fuzzing | 40 | 0.236825 | 0.236825 |
| accelerator | 80 | 0.438738 | 0.438738 |
| masq_correlated_signal | 80 | 0.429525 | 0.429525 |
| masq_reverse_light_off | 80 | 0.285975 | 0.285975 |
| masq_reverse_light_on | 80 | 0.350888 | 0.350888 |

### max_speedometer-A-prime-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.479649`。
- final 更新步數 936，`local_mlm=3.466661`、`public_mlm=3.388027`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.364375 | 0.364375 |
| reverse_light_off | 80 | 0.433600 | 0.433600 |
| reverse_light_on | 80 | 0.315538 | 0.315538 |
| fuzzing | 40 | 0.356100 | 0.356100 |
| accelerator | 80 | 0.466300 | 0.466300 |
| masq_correlated_signal | 80 | 0.337600 | 0.337600 |
| masq_reverse_light_off | 80 | 0.400700 | 0.400700 |
| masq_reverse_light_on | 80 | 0.263338 | 0.263338 |

### max_speedometer-A-prime-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417981`。
- final 更新步數 936，`local_mlm=3.513785`、`public_mlm=3.499017`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.448594 | 0.448594 |
| reverse_light_off | 80 | 0.430725 | 0.430725 |
| reverse_light_on | 80 | 0.308737 | 0.308737 |
| fuzzing | 40 | 0.586400 | 0.586400 |
| accelerator | 80 | 0.432700 | 0.432700 |
| masq_correlated_signal | 80 | 0.428287 | 0.428287 |
| masq_reverse_light_off | 80 | 0.443387 | 0.443387 |
| masq_reverse_light_on | 80 | 0.253238 | 0.253238 |

### max_speedometer-B-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.732627／0.182081／0.133173。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.565138`、`teacher_mse=1.034679`。
- final 更新步數 936，`local_mlm=3.535459`、`public_mlm=3.648401`、`teacher_mse=0.017801`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.444350 |
| reverse_light_off | 80 | 0.997800 | 0.276825 |
| reverse_light_on | 80 | 0.983163 | 0.337175 |
| fuzzing | 40 | 1.000000 | 0.167150 |
| accelerator | 80 | 0.970087 | 0.471637 |
| masq_correlated_signal | 80 | 1.000000 | 0.465587 |
| masq_reverse_light_off | 80 | 0.996450 | 0.320088 |
| masq_reverse_light_on | 80 | 0.983925 | 0.336238 |

### max_speedometer-B-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.734184／0.177022／0.139906。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.479649`、`teacher_mse=0.997700`。
- final 更新步數 936，`local_mlm=3.482439`、`public_mlm=3.398880`、`teacher_mse=0.018506`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.998925 | 0.402562 |
| reverse_light_off | 80 | 0.998313 | 0.349975 |
| reverse_light_on | 80 | 0.987250 | 0.333137 |
| fuzzing | 40 | 1.000000 | 0.237975 |
| accelerator | 80 | 0.986237 | 0.412681 |
| masq_correlated_signal | 80 | 0.998775 | 0.394106 |
| masq_reverse_light_off | 80 | 0.997637 | 0.397562 |
| masq_reverse_light_on | 80 | 0.981525 | 0.345350 |

### max_speedometer-B-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.787645／0.329783／0.283329。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417981`、`teacher_mse=1.229734`。
- final 更新步數 936，`local_mlm=3.537322`、`public_mlm=3.515422`、`teacher_mse=0.014119`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.998025 | 0.392850 |
| reverse_light_off | 80 | 0.999375 | 0.344763 |
| reverse_light_on | 80 | 0.994975 | 0.306825 |
| fuzzing | 40 | 1.000000 | 0.419225 |
| accelerator | 80 | 0.997725 | 0.460413 |
| masq_correlated_signal | 80 | 0.998287 | 0.399037 |
| masq_reverse_light_off | 80 | 0.999925 | 0.397813 |
| masq_reverse_light_on | 80 | 0.995750 | 0.287888 |

### max_speedometer-C-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.565138`、`label_bce=0.817703`。
- final 更新步數 936，`local_mlm=3.527001`、`public_mlm=3.634150`、`label_bce=0.000189`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.420800 |
| reverse_light_off | 80 | 0.991475 | 0.276512 |
| reverse_light_on | 80 | 0.998287 | 0.339512 |
| fuzzing | 40 | 0.996525 | 0.255750 |
| accelerator | 80 | 0.995663 | 0.492488 |
| masq_correlated_signal | 80 | 1.000000 | 0.445063 |
| masq_reverse_light_off | 80 | 0.978387 | 0.330025 |
| masq_reverse_light_on | 80 | 0.985075 | 0.371475 |

### max_speedometer-C-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.479649`、`label_bce=0.681521`。
- final 更新步數 936，`local_mlm=3.472708`、`public_mlm=3.398444`、`label_bce=0.000182`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.999962 | 0.404288 |
| reverse_light_off | 80 | 0.997912 | 0.272000 |
| reverse_light_on | 80 | 0.986012 | 0.291463 |
| fuzzing | 40 | 0.999950 | 0.263925 |
| accelerator | 80 | 0.989875 | 0.416306 |
| masq_correlated_signal | 80 | 0.999962 | 0.340450 |
| masq_reverse_light_off | 80 | 0.998800 | 0.319975 |
| masq_reverse_light_on | 80 | 0.973962 | 0.282956 |

### max_speedometer-C-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417981`、`label_bce=0.694388`。
- final 更新步數 936，`local_mlm=3.519546`、`public_mlm=3.499171`、`label_bce=0.000161`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.371862 |
| reverse_light_off | 80 | 0.999700 | 0.291838 |
| reverse_light_on | 80 | 0.999850 | 0.299438 |
| fuzzing | 40 | 1.000000 | 0.294050 |
| accelerator | 80 | 0.998988 | 0.413600 |
| masq_correlated_signal | 80 | 1.000000 | 0.375513 |
| masq_reverse_light_off | 80 | 0.999300 | 0.307025 |
| masq_reverse_light_on | 80 | 1.000000 | 0.267700 |

### reverse_light_off-A-prime-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.562987`。
- final 更新步數 936，`local_mlm=3.513804`、`public_mlm=3.603945`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.398625 | 0.398625 |
| max_speedometer | 80 | 0.581425 | 0.581425 |
| reverse_light_on | 80 | 0.291063 | 0.291063 |
| fuzzing | 40 | 0.333450 | 0.333450 |
| accelerator | 80 | 0.420650 | 0.420650 |
| masq_correlated_signal | 80 | 0.405587 | 0.405587 |
| masq_max_speedometer | 80 | 0.448838 | 0.448838 |
| masq_reverse_light_on | 80 | 0.228488 | 0.228488 |

### reverse_light_off-A-prime-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.474955`。
- final 更新步數 936，`local_mlm=3.461104`、`public_mlm=3.404238`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.392863 | 0.392863 |
| max_speedometer | 80 | 0.558150 | 0.558150 |
| reverse_light_on | 80 | 0.307762 | 0.307762 |
| fuzzing | 40 | 0.287400 | 0.287400 |
| accelerator | 80 | 0.431812 | 0.431812 |
| masq_correlated_signal | 80 | 0.351450 | 0.351450 |
| masq_max_speedometer | 80 | 0.502537 | 0.502537 |
| masq_reverse_light_on | 80 | 0.290600 | 0.290600 |

### reverse_light_off-A-prime-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.418044`。
- final 更新步數 936，`local_mlm=3.508981`、`public_mlm=3.529514`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.435688 | 0.435688 |
| max_speedometer | 80 | 0.598650 | 0.598650 |
| reverse_light_on | 80 | 0.312362 | 0.312362 |
| fuzzing | 40 | 0.420700 | 0.420700 |
| accelerator | 80 | 0.435900 | 0.435900 |
| masq_correlated_signal | 80 | 0.416888 | 0.416888 |
| masq_max_speedometer | 80 | 0.495212 | 0.495212 |
| masq_reverse_light_on | 80 | 0.256387 | 0.256387 |

### reverse_light_off-B-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.731416／0.173576／0.119850。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.562987`、`teacher_mse=1.420344`。
- final 更新步數 936，`local_mlm=3.532896`、`public_mlm=3.625979`、`teacher_mse=0.011470`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.428337 |
| max_speedometer | 80 | 1.000000 | 0.481662 |
| reverse_light_on | 80 | 0.997962 | 0.316875 |
| fuzzing | 40 | 1.000000 | 0.230400 |
| accelerator | 80 | 0.948838 | 0.468675 |
| masq_correlated_signal | 80 | 1.000000 | 0.454087 |
| masq_max_speedometer | 80 | 1.000000 | 0.437325 |
| masq_reverse_light_on | 80 | 0.998162 | 0.320037 |

### reverse_light_off-B-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.747359／0.195111／0.166443。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.474955`、`teacher_mse=0.803271`。
- final 更新步數 936，`local_mlm=3.473469`、`public_mlm=3.412931`、`teacher_mse=0.018691`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.424638 |
| max_speedometer | 80 | 1.000000 | 0.592100 |
| reverse_light_on | 80 | 0.997200 | 0.282913 |
| fuzzing | 40 | 1.000000 | 0.329175 |
| accelerator | 80 | 0.994925 | 0.458188 |
| masq_correlated_signal | 80 | 1.000000 | 0.390288 |
| masq_max_speedometer | 80 | 1.000000 | 0.544650 |
| masq_reverse_light_on | 80 | 0.994938 | 0.270875 |

### reverse_light_off-B-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.756578／0.199008／0.323269。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.418044`、`teacher_mse=1.021427`。
- final 更新步數 936，`local_mlm=3.533285`、`public_mlm=3.545079`、`teacher_mse=0.010388`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.999650 | 0.402550 |
| max_speedometer | 80 | 1.000000 | 0.506587 |
| reverse_light_on | 80 | 0.993587 | 0.365737 |
| fuzzing | 40 | 1.000000 | 0.312075 |
| accelerator | 80 | 0.999000 | 0.462112 |
| masq_correlated_signal | 80 | 0.999212 | 0.440200 |
| masq_max_speedometer | 80 | 1.000000 | 0.445113 |
| masq_reverse_light_on | 80 | 0.993800 | 0.358687 |

### reverse_light_off-C-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.562987`、`label_bce=0.815536`。
- final 更新步數 936，`local_mlm=3.521639`、`public_mlm=3.613810`、`label_bce=0.000162`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.425362 |
| max_speedometer | 80 | 1.000000 | 0.617600 |
| reverse_light_on | 80 | 0.999988 | 0.282975 |
| fuzzing | 40 | 1.000000 | 0.475000 |
| accelerator | 80 | 0.999788 | 0.464350 |
| masq_correlated_signal | 80 | 1.000000 | 0.445312 |
| masq_max_speedometer | 80 | 1.000000 | 0.534525 |
| masq_reverse_light_on | 80 | 0.999925 | 0.238937 |

### reverse_light_off-C-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.474955`、`label_bce=0.689840`。
- final 更新步數 936，`local_mlm=3.465718`、`public_mlm=3.408790`、`label_bce=0.000309`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.999962 | 0.411662 |
| max_speedometer | 80 | 0.999175 | 0.541500 |
| reverse_light_on | 80 | 0.990587 | 0.283750 |
| fuzzing | 40 | 1.000000 | 0.277950 |
| accelerator | 80 | 0.999387 | 0.436287 |
| masq_correlated_signal | 80 | 0.999925 | 0.352938 |
| masq_max_speedometer | 80 | 0.998387 | 0.500125 |
| masq_reverse_light_on | 80 | 0.974487 | 0.269300 |

### reverse_light_off-C-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.418044`、`label_bce=0.692081`。
- final 更新步數 936，`local_mlm=3.512671`、`public_mlm=3.528910`、`label_bce=0.022571`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.429488 |
| max_speedometer | 80 | 0.999975 | 0.498175 |
| reverse_light_on | 80 | 0.999912 | 0.377937 |
| fuzzing | 40 | 1.000000 | 0.345725 |
| accelerator | 80 | 0.999950 | 0.466350 |
| masq_correlated_signal | 80 | 1.000000 | 0.464562 |
| masq_max_speedometer | 80 | 0.999762 | 0.443638 |
| masq_reverse_light_on | 80 | 0.999513 | 0.374238 |

### reverse_light_on-A-prime-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.568640`。
- final 更新步數 936，`local_mlm=3.516883`、`public_mlm=3.594235`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.408625 | 0.408625 |
| max_speedometer | 80 | 0.582912 | 0.582912 |
| reverse_light_off | 80 | 0.241363 | 0.241363 |
| fuzzing | 40 | 0.241625 | 0.241625 |
| accelerator | 80 | 0.431038 | 0.431038 |
| masq_correlated_signal | 80 | 0.417337 | 0.417337 |
| masq_max_speedometer | 80 | 0.499113 | 0.499113 |
| masq_reverse_light_off | 80 | 0.254050 | 0.254050 |

### reverse_light_on-A-prime-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.476095`。
- final 更新步數 936，`local_mlm=3.459249`、`public_mlm=3.417233`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.357888 | 0.357888 |
| max_speedometer | 80 | 0.482787 | 0.482787 |
| reverse_light_off | 80 | 0.355687 | 0.355687 |
| fuzzing | 40 | 0.325850 | 0.325850 |
| accelerator | 80 | 0.400788 | 0.400788 |
| masq_correlated_signal | 80 | 0.343550 | 0.343550 |
| masq_max_speedometer | 80 | 0.430613 | 0.430613 |
| masq_reverse_light_off | 80 | 0.396825 | 0.396825 |

### reverse_light_on-A-prime-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417375`。
- final 更新步數 936，`local_mlm=3.512440`、`public_mlm=3.498878`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.455213 | 0.455213 |
| max_speedometer | 80 | 0.604812 | 0.604812 |
| reverse_light_off | 80 | 0.363662 | 0.363662 |
| fuzzing | 40 | 0.479850 | 0.479850 |
| accelerator | 80 | 0.443600 | 0.443600 |
| masq_correlated_signal | 80 | 0.431988 | 0.431988 |
| masq_max_speedometer | 80 | 0.506400 | 0.506400 |
| masq_reverse_light_off | 80 | 0.380437 | 0.380437 |

### reverse_light_on-B-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.741498／0.185092／0.174798。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.568640`、`teacher_mse=1.706204`。
- final 更新步數 936，`local_mlm=3.535673`、`public_mlm=3.613220`、`teacher_mse=0.019691`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.403938 |
| max_speedometer | 80 | 0.999800 | 0.478312 |
| reverse_light_off | 80 | 0.995575 | 0.298275 |
| fuzzing | 40 | 1.000000 | 0.190125 |
| accelerator | 80 | 0.974150 | 0.452663 |
| masq_correlated_signal | 80 | 1.000000 | 0.428463 |
| masq_max_speedometer | 80 | 0.999475 | 0.440563 |
| masq_reverse_light_off | 80 | 0.994563 | 0.345250 |

### reverse_light_on-B-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.741536／0.174860／0.147384。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.476095`、`teacher_mse=0.874117`。
- final 更新步數 936，`local_mlm=3.482298`、`public_mlm=3.429606`、`teacher_mse=0.022065`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.420400 |
| max_speedometer | 80 | 0.999888 | 0.495638 |
| reverse_light_off | 80 | 0.998012 | 0.281625 |
| fuzzing | 40 | 1.000000 | 0.247175 |
| accelerator | 80 | 0.983300 | 0.465800 |
| masq_correlated_signal | 80 | 1.000000 | 0.392062 |
| masq_max_speedometer | 80 | 0.999825 | 0.450638 |
| masq_reverse_light_off | 80 | 0.997812 | 0.318144 |

### reverse_light_on-B-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

Teacher Spearman（全體／正常／攻擊）0.779471／0.280804／0.317429。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417375`、`teacher_mse=0.986826`。
- final 更新步數 936，`local_mlm=3.536572`、`public_mlm=3.512775`、`teacher_mse=0.020282`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 0.999825 | 0.420775 |
| max_speedometer | 80 | 1.000000 | 0.579406 |
| reverse_light_off | 80 | 0.997513 | 0.302225 |
| fuzzing | 40 | 1.000000 | 0.362475 |
| accelerator | 80 | 0.994038 | 0.441319 |
| masq_correlated_signal | 80 | 0.999650 | 0.432650 |
| masq_max_speedometer | 80 | 1.000000 | 0.518275 |
| masq_reverse_light_off | 80 | 0.998812 | 0.340487 |

### reverse_light_on-C-s0

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.566471`、`public_mlm=5.568640`、`label_bce=0.816497`。
- final 更新步數 936，`local_mlm=3.524045`、`public_mlm=3.604111`、`label_bce=0.000200`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.466100 |
| max_speedometer | 80 | 1.000000 | 0.617350 |
| reverse_light_off | 80 | 0.999988 | 0.267388 |
| fuzzing | 40 | 1.000000 | 0.379650 |
| accelerator | 80 | 0.999950 | 0.454194 |
| masq_correlated_signal | 80 | 1.000000 | 0.491575 |
| masq_max_speedometer | 80 | 1.000000 | 0.549700 |
| masq_reverse_light_off | 80 | 0.999875 | 0.295275 |

### reverse_light_on-C-s1

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.478245`、`public_mlm=5.476095`、`label_bce=0.687481`。
- final 更新步數 936，`local_mlm=3.469829`、`public_mlm=3.426442`、`label_bce=0.000206`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.509687 |
| max_speedometer | 80 | 0.999900 | 0.573325 |
| reverse_light_off | 80 | 0.999988 | 0.291775 |
| fuzzing | 40 | 0.999950 | 0.316800 |
| accelerator | 80 | 0.999287 | 0.469375 |
| masq_correlated_signal | 80 | 1.000000 | 0.458987 |
| masq_max_speedometer | 80 | 0.999663 | 0.509238 |
| masq_reverse_light_off | 80 | 1.000000 | 0.317900 |

### reverse_light_on-C-s2

程式 commit `03ab26ef8286e045fb713dbdec3f3a74c17b2e3c`。

- initial 更新步數 1，`local_mlm=5.413907`、`public_mlm=5.417375`、`label_bce=0.690961`。
- final 更新步數 936，`local_mlm=3.522300`、`public_mlm=3.498275`、`label_bce=0.000157`。

| 攻擊類別 | 窗口數 | 部署 AUROC | 共同 AUROC |
|---|---:|---:|---:|
| correlated_signal | 80 | 1.000000 | 0.385163 |
| max_speedometer | 80 | 1.000000 | 0.589375 |
| reverse_light_off | 80 | 0.995463 | 0.367600 |
| fuzzing | 40 | 1.000000 | 0.494225 |
| accelerator | 80 | 0.999625 | 0.430737 |
| masq_correlated_signal | 80 | 1.000000 | 0.379812 |
| masq_max_speedometer | 80 | 0.999912 | 0.490475 |
| masq_reverse_light_off | 80 | 0.991675 | 0.381088 |

