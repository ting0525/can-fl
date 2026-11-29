# ROAD Student 開發集結果

各組依部署分數的開發集 macro AUROC 選 checkpoint，同分取較早步數。留類組的選模分數排除該家族。共同打分使用同一選定 checkpoint。

| Run | 156 | 312 | 468 | 936 | 選定步數 | 共同打分 macro AUROC | 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all-A-prime-normal-s0 | 0.382571 | 0.406704 | 0.421009 | 0.446304 | 936 | 0.446304 | 9.3 |
| all-A-prime-s0 | 0.366521 | 0.350119 | 0.359024 | 0.363010 | 156 | 0.366521 | 32.3 |
| all-A-s0 | 0.376810 | 0.387285 | 0.427209 | 0.419249 | 468 | 0.427209 | 9.4 |
| all-B-s0 | 0.995926 | 0.992918 | 0.990241 | 0.981272 | 156 | 0.375626 | 35.5 |
| all-C-s0 | 0.999460 | 0.999064 | 0.999225 | 0.996553 | 156 | 0.409376 | 27.2 |
| all-E-s0 | 0.562831 | 0.571075 | 0.527616 | 0.550116 | 312 | 0.400428 | 10.8 |

## 選定 checkpoint 的逐類結果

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

