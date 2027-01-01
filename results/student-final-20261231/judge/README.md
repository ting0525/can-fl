# 學生模型期末考：照 2.3-22 判定，跟原本的登記並列

標準檔的提交編號：`d5da84a8390e3cf5902913d640de115660f678a6`。判定用 `q_align`；`percentile` 只並列。
考這次的時候：**學生模型的做法已經改過一次，老師模型還沒重開過**。
判定比的三組：老師模型教＝`S1+dense`；真實標籤教＝`C`；只練填空＝`S1`。
區間＝5 個配對差的平均 ± 2.776 × 標準差 ÷ √5。

- 照原本的登記（2.2-28），原本的四關：**沒有全過**（沒過的：第三關甲）。
- 照修訂後的登記（2.3-22），修訂後的四項：**全過**。
- 上面這兩件事，都要寫進摘要或主要結論。
- 結論：**研究用的訓練方法定案**。選定為後續聯邦學習研究的固定訓練方法。
- 論文的說法：在 ROAD 和本研究涵蓋的攻擊類型下，學生模型通過考前修訂的四項相對性能標準，選定為後續聯邦學習研究的固定訓練方法；攻擊開始前的絕對誤報另外報告，本研究沒有據此確認實際應用的適用性。

| 項目 | 實測 | 照原本的登記（2.2-28） | 修訂後的用途 |
| --- | --- | --- | --- |
| 第一關 | 10 類 AUROC 差 -0.00408 [-0.00793, -0.00022] | 過 | 主判 |
| 第二關 | 10 類 AUROC 差 +0.05934 [+0.05409, +0.06459]；誤報 1% 時的偵測率差 +51.367 [+39.922, +62.813] 個百分點 | 過 | 主判 |
| 第三關甲 | 五次共 169 窗，2.56%；超過每檔上限的：沒有 | 沒過（合計上限 165 窗，另有每檔上限） | 只報 |
| 第三關乙 | 原本門檻的偵測率差 +53.889 [+46.983, +60.794] 個百分點 | 過 | 主判 |
| 第四關 | 原本門檻的誤報率差 -9.841 [-21.075, +1.393] 個百分點，只看平均 | 過 | 主判 |
| 整體 | 見上面五列 | 原本的四關：沒有全過 | 修訂後的四項：全過 |

第四關只比「跟真實標籤教的差多少」，真實標籤教的在模擬考誤報是 28.1%，所以第四關過了也不代表誤報低。

## 第三關甲：攻擊開始前的誤報（只報，不進判定）

`S1+dense` 用原本門檻，五次加起來 169 窗，2.56%；老師模型自己在同一批窗是 1.97%。上限是原本登記的，只當參考線。

| 檔 | 正常窗 | 種子 0 | 種子 1 | 種子 2 | 種子 3 | 種子 4 | 五次加起來 | 誤報率 | 老師模型自己 | 原本的上限 | 超過了嗎 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `correlated_signal_attack_3_masquerade` | 61 | 0 | 3 | 0 | 0 | 0 | 3 | 0.98% | 0.00% | 15 | 否 |
| `max_engine_coolant_temp_attack_masquerade` | 354 | 0 | 1 | 2 | 0 | 0 | 3 | 0.17% | 2.26% | 129 | 否 |
| `max_speedometer_attack_2_masquerade` | 280 | 5 | 4 | 4 | 11 | 1 | 25 | 1.79% | 0.36% | 75 | 否 |
| `reverse_light_off_attack_1_masquerade` | 291 | 14 | 9 | 14 | 15 | 10 | 62 | 4.26% | 1.72% | 97 | 否 |
| `reverse_light_on_attack_1_masquerade` | 335 | 16 | 6 | 18 | 16 | 20 | 76 | 4.54% | 3.58% | 144 | 否 |
| 合計 | 1321 | 35 | 23 | 38 | 42 | 31 | 169 | 2.56% | 1.97% | 165 | 是 |

## 要照實寫進論文的三件事

1. 2.3-19 事前規則選出來的是 `main-dense`（分數加特徵）。改用 `S1+dense` 是看過模擬考以後，為了簡單（少一份約 64 MiB 的特徵、少一項訓練）做的選擇。
2. `S1+dense` 在模擬考沒有過原本的誤報上限：種子 0～4 是 3.10%（234 窗，上限 188），10 次是 2.75%；2.3-19 的五種檔案組合都超過。第三關甲是在知道這件事以後才改成只報不判的。
3. 原本 2.5% 的來歷：老師模型自己在考卷那批窗的誤報 1.97% 加 0.5 個百分點取整，不是從使用需求推出來的數字。

## 省掉特徵的代價：`S1+dense` 減 `main-dense`（只報不判）

同種子配對；AUROC 以外都是百分點。

| 合併方法 | 指標 | 種子 0 | 種子 1 | 種子 2 | 種子 3 | 種子 4 | 平均 [區間] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `q_align` | AUROC（10 類平均） | -0.0056 | -0.0043 | +0.0004 | +0.0020 | -0.0002 | -0.0015 [-0.0055, +0.0025] |
| `q_align` | AUROC（合起來） | -0.0066 | -0.0055 | +0.0004 | +0.0025 | -0.0003 | -0.0019 [-0.0068, +0.0030] |
| `q_align` | 誤報 1% 的偵測率（10 類平均） | -1.93 | -1.78 | +1.36 | +0.67 | -5.64 | -1.46 [-4.88, +1.96] |
| `q_align` | 誤報 1% 的偵測率（合起來） | -2.20 | -2.40 | +1.30 | +0.90 | -6.94 | -1.87 [-5.97, +2.24] |
| `q_align` | 原本門檻的偵測率（10 類平均） | -0.48 | -2.44 | +2.01 | +1.00 | -1.65 | -0.31 [-2.59, +1.96] |
| `q_align` | 原本門檻的偵測率（合起來） | -0.60 | -3.14 | +2.10 | +1.30 | -2.40 | -0.55 [-3.36, +2.26] |
| `q_align` | 原本門檻的誤報率 | +1.59 | -0.15 | +1.89 | +2.12 | +1.21 | +1.33 [+0.22, +2.45] |
| `percentile` | AUROC（10 類平均） | -0.0057 | -0.0044 | +0.0005 | +0.0016 | -0.0002 | -0.0016 [-0.0056, +0.0024] |
| `percentile` | AUROC（合起來） | -0.0067 | -0.0056 | +0.0006 | +0.0021 | -0.0003 | -0.0020 [-0.0069, +0.0029] |
| `percentile` | 誤報 1% 的偵測率（10 類平均） | -3.19 | -1.46 | +1.40 | +0.31 | -6.37 | -1.86 [-5.67, +1.95] |
| `percentile` | 誤報 1% 的偵測率（合起來） | -3.54 | -2.05 | +1.35 | +0.45 | -7.68 | -2.30 [-6.75, +2.16] |
| `percentile` | 原本門檻的偵測率（10 類平均） | -0.52 | -2.21 | +2.09 | +1.08 | -1.48 | -0.21 [-2.42, +2.00] |
| `percentile` | 原本門檻的偵測率（合起來） | -0.60 | -2.89 | +2.20 | +1.40 | -2.25 | -0.43 [-3.18, +2.32] |
| `percentile` | 原本門檻的誤報率 | +1.67 | +0.00 | +1.82 | +2.50 | +1.29 | +1.45 [+0.31, +2.60] |

即使 `S1+dense` 沒過而 `main-dense` 過，結論仍然是「主版本沒過」。不能把兩個版本過的項目拼起來，也不能改用另一個存檔的結果。

## `main`：只報，不影響判定

把 `main` 放到 `S1+dense` 的位置：

| 關 | 比什麼 | 數字 |
| --- | --- | --- |
| 第一關 | 減 `C`，10 類 AUROC | -0.00039 [-0.00432, +0.00355] |
| 第二關 | 減 `S1`，10 類 AUROC；誤報 1% 時的偵測率（百分點） | +0.06303 [+0.05512, +0.07094]；+51.813 [+41.669, +61.958] |
| 第三關甲 | 原本門檻，五次加起來的誤報窗數 | 共 498；`correlated_signal_attack_3_masquerade` 6、`max_engine_coolant_temp_attack_masquerade` 48、`max_speedometer_attack_2_masquerade` 51、`reverse_light_off_attack_1_masquerade` 131、`reverse_light_on_attack_1_masquerade` 262 |
| 第三關乙 | 減 `S1`，原本門檻的偵測率（百分點） | +56.108 [+48.557, +63.658] |
| 第四關 | 減 `C`，原本門檻的誤報率（百分點） | -4.860 [-17.841, +8.121]；`main` 7.54%、`C` 12.40% |

`main` 減 `S1+dense`（同種子配對；AUROC 以外都是百分點）：

| 合併方法 | AUROC（10 類平均） | AUROC（合起來） | 誤報 1% 的偵測率（10 類平均） | 誤報 1% 的偵測率（合起來） | 原本門檻的偵測率（10 類平均） | 原本門檻的偵測率（合起來） | 原本門檻的誤報率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `q_align` | +0.0037 [+0.0003, +0.0071] | +0.0049 [+0.0011, +0.0088] | +0.45 [-3.71, +4.60] | +0.75 [-3.71, +5.21] | +2.22 [+0.27, +4.17] | +2.74 [+0.45, +5.04] | +4.98 [+2.24, +7.72] |
| `percentile` | +0.0025 [+0.0005, +0.0046] | +0.0038 [+0.0013, +0.0063] | +0.33 [-5.05, +5.71] | +0.68 [-5.00, +6.36] | +2.21 [+0.16, +4.26] | +2.74 [+0.36, +5.13] | +5.31 [+2.70, +7.93] |

## `S1+score`：只報，不影響判定

把 `S1+score` 放到 `S1+dense` 的位置：

| 關 | 比什麼 | 數字 |
| --- | --- | --- |
| 第一關 | 減 `C`，10 類 AUROC | -0.01180 [-0.02520, +0.00160] |
| 第二關 | 減 `S1`，10 類 AUROC；誤報 1% 時的偵測率（百分點） | +0.05161 [+0.03695, +0.06628]；+42.864 [+32.452, +53.275] |
| 第三關甲 | 原本門檻，五次加起來的誤報窗數 | 共 881；`correlated_signal_attack_3_masquerade` 35、`max_engine_coolant_temp_attack_masquerade` 43、`max_speedometer_attack_2_masquerade` 209、`reverse_light_off_attack_1_masquerade` 63、`reverse_light_on_attack_1_masquerade` 531 |
| 第三關乙 | 減 `S1`，原本門檻的偵測率（百分點） | +53.704 [+45.897, +61.510] |
| 第四關 | 減 `C`，原本門檻的誤報率（百分點） | +0.939 [-7.611, +9.488]；`S1+score` 13.34%、`C` 12.40% |

`S1+score` 減 `S1+dense`（同種子配對；AUROC 以外都是百分點）：

| 合併方法 | AUROC（10 類平均） | AUROC（合起來） | 誤報 1% 的偵測率（10 類平均） | 誤報 1% 的偵測率（合起來） | 原本門檻的偵測率（10 類平均） | 原本門檻的偵測率（合起來） | 原本門檻的誤報率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `q_align` | -0.0077 [-0.0197, +0.0042] | -0.0085 [-0.0220, +0.0051] | -8.50 [-14.90, -2.11] | -9.45 [-16.46, -2.44] | -0.19 [-5.01, +4.64] | -0.05 [-5.65, +5.55] | +10.78 [-0.49, +22.05] |
| `percentile` | -0.0171 [-0.0434, +0.0091] | -0.0176 [-0.0449, +0.0097] | -40.55 [-98.15, +17.06] | -40.64 [-96.76, +15.48] | -0.38 [-5.02, +4.26] | -0.29 [-5.66, +5.08] | +9.96 [-1.17, +21.10] |

## `main-dense`：只報，不影響判定

把 `main-dense` 放到 `S1+dense` 的位置：

| 關 | 比什麼 | 數字 |
| --- | --- | --- |
| 第一關 | 減 `C`，10 類 AUROC | -0.00255 [-0.00557, +0.00047] |
| 第二關 | 減 `S1`，10 類 AUROC；誤報 1% 時的偵測率（百分點） | +0.06087 [+0.05293, +0.06880]；+52.831 [+42.736, +62.926] |
| 第三關甲 | 原本門檻，五次加起來的誤報窗數 | 共 81；`correlated_signal_attack_3_masquerade` 0、`max_engine_coolant_temp_attack_masquerade` 7、`max_speedometer_attack_2_masquerade` 8、`reverse_light_off_attack_1_masquerade` 40、`reverse_light_on_attack_1_masquerade` 26 |
| 第三關乙 | 減 `S1`，原本門檻的偵測率（百分點） | +54.203 [+47.072, +61.334] |
| 第四關 | 減 `C`，原本門檻的誤報率（百分點） | -11.173 [-22.267, -0.080]；`main-dense` 1.23%、`C` 12.40% |

`main-dense` 減 `S1+dense`（同種子配對；AUROC 以外都是百分點）：

| 合併方法 | AUROC（10 類平均） | AUROC（合起來） | 誤報 1% 的偵測率（10 類平均） | 誤報 1% 的偵測率（合起來） | 原本門檻的偵測率（10 類平均） | 原本門檻的偵測率（合起來） | 原本門檻的誤報率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `q_align` | +0.0015 [-0.0025, +0.0055] | +0.0019 [-0.0030, +0.0068] | +1.46 [-1.96, +4.88] | +1.87 [-2.24, +5.97] | +0.31 [-1.96, +2.59] | +0.55 [-2.26, +3.36] | -1.33 [-2.45, -0.22] |
| `percentile` | +0.0016 [-0.0024, +0.0056] | +0.0020 [-0.0029, +0.0069] | +1.86 [-1.95, +5.67] | +2.30 [-2.16, +6.75] | +0.21 [-2.00, +2.42] | +0.43 [-2.32, +3.18] | -1.45 [-2.60, -0.31] |

## `S1+dense@last`：只報，不影響判定

把 `S1+dense@last` 放到 `S1+dense` 的位置：對照用的是最後一步的 `C@last`、`S1@last`，不是挑中的存檔。

| 關 | 比什麼 | 數字 |
| --- | --- | --- |
| 第一關 | 減 `C@last`，10 類 AUROC | -0.00896 [-0.01558, -0.00234] |
| 第二關 | 減 `S1@last`，10 類 AUROC；誤報 1% 時的偵測率（百分點） | +0.05549 [+0.04901, +0.06197]；+47.267 [+39.527, +55.008] |
| 第三關甲 | 原本門檻，五次加起來的誤報窗數 | 共 101；`correlated_signal_attack_3_masquerade` 1、`max_engine_coolant_temp_attack_masquerade` 1、`max_speedometer_attack_2_masquerade` 7、`reverse_light_off_attack_1_masquerade` 44、`reverse_light_on_attack_1_masquerade` 48 |
| 第三關乙 | 減 `S1@last`，原本門檻的偵測率（百分點） | +48.947 [+42.653, +55.240] |
| 第四關 | 減 `C@last`，原本門檻的誤報率（百分點） | -7.479 [-17.913, +2.955]；`S1+dense@last` 1.53%、`C@last` 9.01% |

`S1+dense@last` 減 `S1+dense`（同種子配對；AUROC 以外都是百分點）：

| 合併方法 | AUROC（10 類平均） | AUROC（合起來） | 誤報 1% 的偵測率（10 類平均） | 誤報 1% 的偵測率（合起來） | 原本門檻的偵測率（10 類平均） | 原本門檻的偵測率（合起來） | 原本門檻的誤報率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `q_align` | -0.0042 [-0.0083, -0.0001] | -0.0049 [-0.0098, -0.0000] | -4.28 [-6.94, -1.63] | -4.87 [-8.20, -1.54] | -4.93 [-6.48, -3.37] | -5.67 [-7.65, -3.68] | -1.03 [-2.16, +0.10] |
| `percentile` | -0.0042 [-0.0083, +0.0000] | -0.0048 [-0.0098, +0.0001] | -3.83 [-7.01, -0.64] | -4.38 [-8.29, -0.47] | -4.88 [-6.38, -3.39] | -5.60 [-7.50, -3.70] | -1.07 [-2.20, +0.05] |

## `main-dense@last`：只報，不影響判定

把 `main-dense@last` 放到 `S1+dense` 的位置：對照用的是最後一步的 `C@last`、`S1@last`，不是挑中的存檔。

| 關 | 比什麼 | 數字 |
| --- | --- | --- |
| 第一關 | 減 `C@last`，10 類 AUROC | -0.00945 [-0.01369, -0.00520] |
| 第二關 | 減 `S1@last`，10 類 AUROC；誤報 1% 時的偵測率（百分點） | +0.05501 [+0.04591, +0.06410]；+46.292 [+34.807, +57.776] |
| 第三關甲 | 原本門檻，五次加起來的誤報窗數 | 共 80；`correlated_signal_attack_3_masquerade` 2、`max_engine_coolant_temp_attack_masquerade` 4、`max_speedometer_attack_2_masquerade` 8、`reverse_light_off_attack_1_masquerade` 47、`reverse_light_on_attack_1_masquerade` 19 |
| 第三關乙 | 減 `S1@last`，原本門檻的偵測率（百分點） | +47.595 [+38.150, +57.039] |
| 第四關 | 減 `C@last`，原本門檻的誤報率（百分點） | -7.797 [-18.513, +2.919]；`main-dense@last` 1.21%、`C@last` 9.01% |

`main-dense@last` 減 `S1+dense`（同種子配對；AUROC 以外都是百分點）：

| 合併方法 | AUROC（10 類平均） | AUROC（合起來） | 誤報 1% 的偵測率（10 類平均） | 誤報 1% 的偵測率（合起來） | 原本門檻的偵測率（10 類平均） | 原本門檻的偵測率（合起來） | 原本門檻的誤報率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `q_align` | -0.0047 [-0.0123, +0.0029] | -0.0055 [-0.0147, +0.0037] | -5.26 [-9.80, -0.72] | -6.16 [-11.67, -0.65] | -6.28 [-10.61, -1.95] | -7.33 [-12.54, -2.11] | -1.35 [-2.21, -0.49] |
| `percentile` | -0.0047 [-0.0124, +0.0030] | -0.0055 [-0.0148, +0.0038] | -4.91 [-9.68, -0.14] | -5.77 [-11.53, -0.00] | -6.06 [-10.53, -1.60] | -7.06 [-12.46, -1.66] | -1.33 [-2.24, -0.42] |

## 每個應考模型挑中的步數

挑到第 10,557 步的有 0 個：那時還沒開始教分數，論文要揭露，不能換。只練填空的（`S1`）本來就只練到這一步，不算在內。

| 模型 | 組 | 種子 | 藏起來的類別 | 步數 | 註記 |
| --- | --- | --- | --- | --- | --- |
| `student-fm-guided-20261129/C1b/C-M-s0` | `C` | 0 | 沒有 | 10941 |  |
| `student-fm-guided-20261129/C1b/C-M-s1` | `C` | 1 | 沒有 | 12349 |  |
| `student-fm-guided-20261129/C1b/C-M-s2` | `C` | 2 | 沒有 | 11581 |  |
| `student-fm-guided-20261129/C1b/S1-M-s0` | `S1` | 0 | 沒有 | 10557 |  |
| `student-fm-guided-20261129/C1b/S1-M-s1` | `S1` | 1 | 沒有 | 10557 |  |
| `student-fm-guided-20261129/C1b/S1-M-s2` | `S1` | 2 | 沒有 | 10548 |  |
| `student-rerun-20261219/seen/s-dense-s0` | `main-dense` | 0 | 沒有 | 11709 |  |
| `student-rerun-20261219/seen/s-dense-s1` | `main-dense` | 1 | 沒有 | 12093 |  |
| `student-rerun-20261219/seen/s-dense-s2` | `main-dense` | 2 | 沒有 | 11965 |  |
| `student-fm-guided-20261129/C1b/S1+score-M-s0` | `S1+score` | 0 | 沒有 | 11709 |  |
| `student-fm-guided-20261129/C1b/S1+score-M-s1` | `S1+score` | 1 | 沒有 | 11965 |  |
| `student-fm-guided-20261129/C1b/S1+score-M-s2` | `S1+score` | 2 | 沒有 | 11581 |  |
| `student-fm-guided-20261129/C1b/main-M-s0` | `main` | 0 | 沒有 | 12221 |  |
| `student-fm-guided-20261129/C1b/main-M-s1` | `main` | 1 | 沒有 | 11965 |  |
| `student-fm-guided-20261129/C1b/main-M-s2` | `main` | 2 | 沒有 | 11837 |  |
| `student-dense-20261229/runs/S1+dense-M-s0` | `S1+dense` | 0 | 沒有 | 11709 |  |
| `student-dense-20261229/runs/S1+dense-M-s1` | `S1+dense` | 1 | 沒有 | 11709 |  |
| `student-dense-20261229/runs/S1+dense-M-s2` | `S1+dense` | 2 | 沒有 | 11197 |  |
| `student-dense-20261229/runs/S1+dense-M-s3` | `S1+dense` | 3 | 沒有 | 11709 |  |
| `student-dense-20261229/runs/S1+dense-M-s4` | `S1+dense` | 4 | 沒有 | 11837 |  |
| `student-dense-20261229/runs/main-dense-M-s3` | `main-dense` | 3 | 沒有 | 12093 |  |
| `student-dense-20261229/runs/main-dense-M-s4` | `main-dense` | 4 | 沒有 | 11581 |  |
| `student-final-20261231/runs/T-S1+dense-M-s0` | `T-S1+dense` | 0 | 沒有 | 12605 |  |
| `student-final-20261231/runs/T-S1+dense-M-s1` | `T-S1+dense` | 1 | 沒有 | 11197 |  |
| `student-final-20261231/runs/T-S1+dense-M-s2` | `T-S1+dense` | 2 | 沒有 | 11325 |  |
| `student-final-20261231/runs/T-S1+dense-M-s3` | `T-S1+dense` | 3 | 沒有 | 12093 |  |
| `student-final-20261231/runs/T-S1+dense-M-s4` | `T-S1+dense` | 4 | 沒有 | 12605 |  |
| `student-final-20261231/runs/T-S1+dense-held-correlated_signal-M-s0` | `T-S1+dense` | 0 | correlated_signal | 11453 |  |
| `student-final-20261231/runs/T-S1+dense-held-max_speedometer-M-s0` | `T-S1+dense` | 0 | max_speedometer | 12477 |  |
| `student-final-20261231/runs/T-S1+dense-held-reverse_light_off-M-s0` | `T-S1+dense` | 0 | reverse_light_off | 11965 |  |
| `student-final-20261231/runs/T-S1+dense-held-reverse_light_on-M-s0` | `T-S1+dense` | 0 | reverse_light_on | 12093 |  |
| `student-final-20261231/runs/T-S1+dense-held-fuzzing-M-s0` | `T-S1+dense` | 0 | fuzzing | 11581 |  |
| `student-final-20261231/runs/T-S1+dense-held-accelerator-M-s0` | `T-S1+dense` | 0 | accelerator | 12093 |  |
| `student-final-20261231/runs/T-S1+dense-held-correlated_signal-M-s1` | `T-S1+dense` | 1 | correlated_signal | 11581 |  |
| `student-final-20261231/runs/T-S1+dense-held-max_speedometer-M-s1` | `T-S1+dense` | 1 | max_speedometer | 11709 |  |
| `student-final-20261231/runs/T-S1+dense-held-reverse_light_off-M-s1` | `T-S1+dense` | 1 | reverse_light_off | 12605 |  |
| `student-final-20261231/runs/T-S1+dense-held-reverse_light_on-M-s1` | `T-S1+dense` | 1 | reverse_light_on | 10941 |  |
| `student-final-20261231/runs/T-S1+dense-held-fuzzing-M-s1` | `T-S1+dense` | 1 | fuzzing | 11581 |  |
| `student-final-20261231/runs/T-S1+dense-held-accelerator-M-s1` | `T-S1+dense` | 1 | accelerator | 12221 |  |
| `student-final-20261231/runs/T-S1+dense-held-correlated_signal-M-s2` | `T-S1+dense` | 2 | correlated_signal | 11837 |  |
| `student-final-20261231/runs/T-S1+dense-held-max_speedometer-M-s2` | `T-S1+dense` | 2 | max_speedometer | 11837 |  |
| `student-final-20261231/runs/T-S1+dense-held-reverse_light_off-M-s2` | `T-S1+dense` | 2 | reverse_light_off | 12605 |  |
| `student-final-20261231/runs/T-S1+dense-held-reverse_light_on-M-s2` | `T-S1+dense` | 2 | reverse_light_on | 12093 |  |
| `student-final-20261231/runs/T-S1+dense-held-fuzzing-M-s2` | `T-S1+dense` | 2 | fuzzing | 12349 |  |
| `student-final-20261231/runs/T-S1+dense-held-accelerator-M-s2` | `T-S1+dense` | 2 | accelerator | 11581 |  |
| `student-final-20261231/runs/T-S1+dense-held-correlated_signal-M-s3` | `T-S1+dense` | 3 | correlated_signal | 11965 |  |
| `student-final-20261231/runs/T-S1+dense-held-max_speedometer-M-s3` | `T-S1+dense` | 3 | max_speedometer | 12349 |  |
| `student-final-20261231/runs/T-S1+dense-held-reverse_light_off-M-s3` | `T-S1+dense` | 3 | reverse_light_off | 12093 |  |
| `student-final-20261231/runs/T-S1+dense-held-reverse_light_on-M-s3` | `T-S1+dense` | 3 | reverse_light_on | 12093 |  |
| `student-final-20261231/runs/T-S1+dense-held-fuzzing-M-s3` | `T-S1+dense` | 3 | fuzzing | 12477 |  |
| `student-final-20261231/runs/T-S1+dense-held-accelerator-M-s3` | `T-S1+dense` | 3 | accelerator | 12477 |  |
| `student-final-20261231/runs/T-S1+dense-held-correlated_signal-M-s4` | `T-S1+dense` | 4 | correlated_signal | 11197 |  |
| `student-final-20261231/runs/T-S1+dense-held-max_speedometer-M-s4` | `T-S1+dense` | 4 | max_speedometer | 11069 |  |
| `student-final-20261231/runs/T-S1+dense-held-reverse_light_off-M-s4` | `T-S1+dense` | 4 | reverse_light_off | 11069 |  |
| `student-final-20261231/runs/T-S1+dense-held-reverse_light_on-M-s4` | `T-S1+dense` | 4 | reverse_light_on | 11325 |  |
| `student-final-20261231/runs/T-S1+dense-held-fuzzing-M-s4` | `T-S1+dense` | 4 | fuzzing | 11325 |  |
| `student-final-20261231/runs/T-S1+dense-held-accelerator-M-s4` | `T-S1+dense` | 4 | accelerator | 10685 |  |
| `student-final-20261231/runs/S1+dense-held-correlated_signal-M-s0` | `S1+dense` | 0 | correlated_signal | 12221 |  |
| `student-final-20261231/runs/S1+dense-held-max_speedometer-M-s0` | `S1+dense` | 0 | max_speedometer | 12605 |  |
| `student-final-20261231/runs/S1+dense-held-reverse_light_off-M-s0` | `S1+dense` | 0 | reverse_light_off | 12477 |  |
| `student-final-20261231/runs/S1+dense-held-reverse_light_on-M-s0` | `S1+dense` | 0 | reverse_light_on | 12477 |  |
| `student-final-20261231/runs/S1+dense-held-fuzzing-M-s0` | `S1+dense` | 0 | fuzzing | 11709 |  |
| `student-final-20261231/runs/S1+dense-held-accelerator-M-s0` | `S1+dense` | 0 | accelerator | 11325 |  |
| `student-final-20261231/runs/S1+dense-held-correlated_signal-M-s1` | `S1+dense` | 1 | correlated_signal | 12605 |  |
| `student-final-20261231/runs/S1+dense-held-max_speedometer-M-s1` | `S1+dense` | 1 | max_speedometer | 11837 |  |
| `student-final-20261231/runs/S1+dense-held-reverse_light_off-M-s1` | `S1+dense` | 1 | reverse_light_off | 12605 |  |
| `student-final-20261231/runs/S1+dense-held-reverse_light_on-M-s1` | `S1+dense` | 1 | reverse_light_on | 11837 |  |
| `student-final-20261231/runs/S1+dense-held-fuzzing-M-s1` | `S1+dense` | 1 | fuzzing | 12093 |  |
| `student-final-20261231/runs/S1+dense-held-accelerator-M-s1` | `S1+dense` | 1 | accelerator | 10941 |  |
| `student-final-20261231/runs/S1+dense-held-correlated_signal-M-s2` | `S1+dense` | 2 | correlated_signal | 11709 |  |
| `student-final-20261231/runs/S1+dense-held-max_speedometer-M-s2` | `S1+dense` | 2 | max_speedometer | 11709 |  |
| `student-final-20261231/runs/S1+dense-held-reverse_light_off-M-s2` | `S1+dense` | 2 | reverse_light_off | 11325 |  |
| `student-final-20261231/runs/S1+dense-held-reverse_light_on-M-s2` | `S1+dense` | 2 | reverse_light_on | 11581 |  |
| `student-final-20261231/runs/S1+dense-held-fuzzing-M-s2` | `S1+dense` | 2 | fuzzing | 12221 |  |
| `student-final-20261231/runs/S1+dense-held-accelerator-M-s2` | `S1+dense` | 2 | accelerator | 11069 |  |
| `student-final-20261231/runs/S1+dense-held-correlated_signal-M-s3` | `S1+dense` | 3 | correlated_signal | 12349 |  |
| `student-final-20261231/runs/S1+dense-held-max_speedometer-M-s3` | `S1+dense` | 3 | max_speedometer | 12605 |  |
| `student-final-20261231/runs/S1+dense-held-reverse_light_off-M-s3` | `S1+dense` | 3 | reverse_light_off | 12605 |  |
| `student-final-20261231/runs/S1+dense-held-reverse_light_on-M-s3` | `S1+dense` | 3 | reverse_light_on | 12221 |  |
| `student-final-20261231/runs/S1+dense-held-fuzzing-M-s3` | `S1+dense` | 3 | fuzzing | 12221 |  |
| `student-final-20261231/runs/S1+dense-held-accelerator-M-s3` | `S1+dense` | 3 | accelerator | 11197 |  |
| `student-final-20261231/runs/S1+dense-held-correlated_signal-M-s4` | `S1+dense` | 4 | correlated_signal | 12093 |  |
| `student-final-20261231/runs/S1+dense-held-max_speedometer-M-s4` | `S1+dense` | 4 | max_speedometer | 12349 |  |
| `student-final-20261231/runs/S1+dense-held-reverse_light_off-M-s4` | `S1+dense` | 4 | reverse_light_off | 11453 |  |
| `student-final-20261231/runs/S1+dense-held-reverse_light_on-M-s4` | `S1+dense` | 4 | reverse_light_on | 11581 |  |
| `student-final-20261231/runs/S1+dense-held-fuzzing-M-s4` | `S1+dense` | 4 | fuzzing | 11581 |  |
| `student-final-20261231/runs/S1+dense-held-accelerator-M-s4` | `S1+dense` | 4 | accelerator | 11069 |  |
| `student-rerun-20261219/loo/s-correlated_signal-dense-s0` | `main-dense` | 0 | correlated_signal | 11709 |  |
| `student-rerun-20261219/loo/s-max_speedometer-dense-s0` | `main-dense` | 0 | max_speedometer | 12605 |  |
| `student-rerun-20261219/loo/s-reverse_light_off-dense-s0` | `main-dense` | 0 | reverse_light_off | 11581 |  |
| `student-rerun-20261219/loo/s-reverse_light_on-dense-s0` | `main-dense` | 0 | reverse_light_on | 11837 |  |
| `student-rerun-20261219/loo/s-fuzzing-dense-s0` | `main-dense` | 0 | fuzzing | 11325 |  |
| `student-rerun-20261219/loo/s-accelerator-dense-s0` | `main-dense` | 0 | accelerator | 10813 |  |
| `student-rerun-20261219/loo/s-correlated_signal-dense-s1` | `main-dense` | 1 | correlated_signal | 10941 |  |
| `student-rerun-20261219/loo/s-max_speedometer-dense-s1` | `main-dense` | 1 | max_speedometer | 12221 |  |
| `student-rerun-20261219/loo/s-reverse_light_off-dense-s1` | `main-dense` | 1 | reverse_light_off | 11709 |  |
| `student-rerun-20261219/loo/s-reverse_light_on-dense-s1` | `main-dense` | 1 | reverse_light_on | 11965 |  |
| `student-rerun-20261219/loo/s-fuzzing-dense-s1` | `main-dense` | 1 | fuzzing | 10813 |  |
| `student-rerun-20261219/loo/s-accelerator-dense-s1` | `main-dense` | 1 | accelerator | 10685 |  |
| `student-rerun-20261219/loo/s-correlated_signal-dense-s2` | `main-dense` | 2 | correlated_signal | 11709 |  |
| `student-rerun-20261219/loo/s-max_speedometer-dense-s2` | `main-dense` | 2 | max_speedometer | 12221 |  |
| `student-rerun-20261219/loo/s-reverse_light_off-dense-s2` | `main-dense` | 2 | reverse_light_off | 12349 |  |
| `student-rerun-20261219/loo/s-reverse_light_on-dense-s2` | `main-dense` | 2 | reverse_light_on | 11837 |  |
| `student-rerun-20261219/loo/s-fuzzing-dense-s2` | `main-dense` | 2 | fuzzing | 12605 |  |
| `student-rerun-20261219/loo/s-accelerator-dense-s2` | `main-dense` | 2 | accelerator | 11069 |  |
| `student-retest-20261228/runs/main-M-s3` | `main` | 3 | 沒有 | 12349 |  |
| `student-retest-20261228/runs/C-M-s3` | `C` | 3 | 沒有 | 10813 |  |
| `student-retest-20261228/runs/S1-M-s3` | `S1` | 3 | 沒有 | 10557 |  |
| `student-retest-20261228/runs/S1+score-M-s3` | `S1+score` | 3 | 沒有 | 12349 |  |
| `student-retest-20261228/runs/main-M-s4` | `main` | 4 | 沒有 | 12093 |  |
| `student-retest-20261228/runs/C-M-s4` | `C` | 4 | 沒有 | 11197 |  |
| `student-retest-20261228/runs/S1-M-s4` | `S1` | 4 | 沒有 | 10548 |  |
| `student-retest-20261228/runs/S1+score-M-s4` | `S1+score` | 4 | 沒有 | 10813 |  |
| `student-retest-20261228/runs/tables-S1+score-M-s0` | `tables-S1+score` | 0 | 沒有 | 12221 |  |
| `student-retest-20261228/runs/tables-S1+score-M-s1` | `tables-S1+score` | 1 | 沒有 | 11965 |  |
| `student-retest-20261228/runs/tables-S1+score-M-s2` | `tables-S1+score` | 2 | 沒有 | 11453 |  |
| `student-retest-20261228/runs/tables-S1+score-M-s3` | `tables-S1+score` | 3 | 沒有 | 11197 |  |
| `student-retest-20261228/runs/tables-S1+score-M-s4` | `tables-S1+score` | 4 | 沒有 | 12349 |  |
| `student-retest-20261228/runs/correlated_signal-tables-S1+score-M-s0` | `tables-S1+score` | 0 | correlated_signal | 11325 |  |
| `student-retest-20261228/runs/max_speedometer-tables-S1+score-M-s0` | `tables-S1+score` | 0 | max_speedometer | 11581 |  |
| `student-retest-20261228/runs/reverse_light_off-tables-S1+score-M-s0` | `tables-S1+score` | 0 | reverse_light_off | 12477 |  |
| `student-retest-20261228/runs/reverse_light_on-tables-S1+score-M-s0` | `tables-S1+score` | 0 | reverse_light_on | 12349 |  |
| `student-retest-20261228/runs/fuzzing-tables-S1+score-M-s0` | `tables-S1+score` | 0 | fuzzing | 12349 |  |
| `student-retest-20261228/runs/accelerator-tables-S1+score-M-s0` | `tables-S1+score` | 0 | accelerator | 10941 |  |
| `student-retest-20261228/runs/correlated_signal-tables-S1+score-M-s1` | `tables-S1+score` | 1 | correlated_signal | 11581 |  |
| `student-retest-20261228/runs/max_speedometer-tables-S1+score-M-s1` | `tables-S1+score` | 1 | max_speedometer | 11837 |  |
| `student-retest-20261228/runs/reverse_light_off-tables-S1+score-M-s1` | `tables-S1+score` | 1 | reverse_light_off | 12605 |  |
| `student-retest-20261228/runs/reverse_light_on-tables-S1+score-M-s1` | `tables-S1+score` | 1 | reverse_light_on | 11581 |  |
| `student-retest-20261228/runs/fuzzing-tables-S1+score-M-s1` | `tables-S1+score` | 1 | fuzzing | 12093 |  |
| `student-retest-20261228/runs/accelerator-tables-S1+score-M-s1` | `tables-S1+score` | 1 | accelerator | 11325 |  |
| `student-retest-20261228/runs/correlated_signal-tables-S1+score-M-s2` | `tables-S1+score` | 2 | correlated_signal | 11965 |  |
| `student-retest-20261228/runs/max_speedometer-tables-S1+score-M-s2` | `tables-S1+score` | 2 | max_speedometer | 11965 |  |
| `student-retest-20261228/runs/reverse_light_off-tables-S1+score-M-s2` | `tables-S1+score` | 2 | reverse_light_off | 12093 |  |
| `student-retest-20261228/runs/reverse_light_on-tables-S1+score-M-s2` | `tables-S1+score` | 2 | reverse_light_on | 11197 |  |
| `student-retest-20261228/runs/fuzzing-tables-S1+score-M-s2` | `tables-S1+score` | 2 | fuzzing | 12605 |  |
| `student-retest-20261228/runs/accelerator-tables-S1+score-M-s2` | `tables-S1+score` | 2 | accelerator | 10941 |  |
| `student-retest-20261228/runs/correlated_signal-tables-S1+score-M-s3` | `tables-S1+score` | 3 | correlated_signal | 11069 |  |
| `student-retest-20261228/runs/max_speedometer-tables-S1+score-M-s3` | `tables-S1+score` | 3 | max_speedometer | 11069 |  |
| `student-retest-20261228/runs/reverse_light_off-tables-S1+score-M-s3` | `tables-S1+score` | 3 | reverse_light_off | 11581 |  |
| `student-retest-20261228/runs/reverse_light_on-tables-S1+score-M-s3` | `tables-S1+score` | 3 | reverse_light_on | 11453 |  |
| `student-retest-20261228/runs/fuzzing-tables-S1+score-M-s3` | `tables-S1+score` | 3 | fuzzing | 12477 |  |
| `student-retest-20261228/runs/accelerator-tables-S1+score-M-s3` | `tables-S1+score` | 3 | accelerator | 10941 |  |
| `student-retest-20261228/runs/correlated_signal-tables-S1+score-M-s4` | `tables-S1+score` | 4 | correlated_signal | 11197 |  |
| `student-retest-20261228/runs/max_speedometer-tables-S1+score-M-s4` | `tables-S1+score` | 4 | max_speedometer | 11325 |  |
| `student-retest-20261228/runs/reverse_light_off-tables-S1+score-M-s4` | `tables-S1+score` | 4 | reverse_light_off | 11965 |  |
| `student-retest-20261228/runs/reverse_light_on-tables-S1+score-M-s4` | `tables-S1+score` | 4 | reverse_light_on | 11581 |  |
| `student-retest-20261228/runs/fuzzing-tables-S1+score-M-s4` | `tables-S1+score` | 4 | fuzzing | 11581 |  |
| `student-retest-20261228/runs/accelerator-tables-S1+score-M-s4` | `tables-S1+score` | 4 | accelerator | 10813 |  |
| `student-fm-guided-20261129/C2-loo/correlated_signal-S1+score-M-s0` | `S1+score` | 0 | correlated_signal | 11837 |  |
| `student-fm-guided-20261129/C2-loo/correlated_signal-S1+score-M-s1` | `S1+score` | 1 | correlated_signal | 12349 |  |
| `student-fm-guided-20261129/C2-loo/correlated_signal-S1+score-M-s2` | `S1+score` | 2 | correlated_signal | 12605 |  |
| `student-fm-guided-20261129/C2-loo/correlated_signal-S1+score-M-s3` | `S1+score` | 3 | correlated_signal | 12221 |  |
| `student-fm-guided-20261129/C2-loo/correlated_signal-S1+score-M-s4` | `S1+score` | 4 | correlated_signal | 10941 |  |
| `student-fm-guided-20261129/C2-loo/max_speedometer-S1+score-M-s0` | `S1+score` | 0 | max_speedometer | 11965 |  |
| `student-fm-guided-20261129/C2-loo/max_speedometer-S1+score-M-s1` | `S1+score` | 1 | max_speedometer | 12093 |  |
| `student-fm-guided-20261129/C2-loo/max_speedometer-S1+score-M-s2` | `S1+score` | 2 | max_speedometer | 12605 |  |
| `student-fm-guided-20261129/C2-loo/max_speedometer-S1+score-M-s3` | `S1+score` | 3 | max_speedometer | 10941 |  |
| `student-fm-guided-20261129/C2-loo/max_speedometer-S1+score-M-s4` | `S1+score` | 4 | max_speedometer | 11069 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_off-S1+score-M-s0` | `S1+score` | 0 | reverse_light_off | 11709 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_off-S1+score-M-s1` | `S1+score` | 1 | reverse_light_off | 12349 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_off-S1+score-M-s2` | `S1+score` | 2 | reverse_light_off | 12605 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_off-S1+score-M-s3` | `S1+score` | 3 | reverse_light_off | 11069 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_off-S1+score-M-s4` | `S1+score` | 4 | reverse_light_off | 12477 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_on-S1+score-M-s0` | `S1+score` | 0 | reverse_light_on | 11837 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_on-S1+score-M-s1` | `S1+score` | 1 | reverse_light_on | 12349 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_on-S1+score-M-s2` | `S1+score` | 2 | reverse_light_on | 12349 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_on-S1+score-M-s3` | `S1+score` | 3 | reverse_light_on | 10813 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_on-S1+score-M-s4` | `S1+score` | 4 | reverse_light_on | 10941 |  |
| `student-fm-guided-20261129/C2-loo/fuzzing-S1+score-M-s0` | `S1+score` | 0 | fuzzing | 11965 |  |
| `student-fm-guided-20261129/C2-loo/fuzzing-S1+score-M-s1` | `S1+score` | 1 | fuzzing | 12477 |  |
| `student-fm-guided-20261129/C2-loo/fuzzing-S1+score-M-s2` | `S1+score` | 2 | fuzzing | 12605 |  |
| `student-fm-guided-20261129/C2-loo/fuzzing-S1+score-M-s3` | `S1+score` | 3 | fuzzing | 11325 |  |
| `student-fm-guided-20261129/C2-loo/fuzzing-S1+score-M-s4` | `S1+score` | 4 | fuzzing | 11709 |  |
| `student-fm-guided-20261129/C2-loo/accelerator-S1+score-M-s0` | `S1+score` | 0 | accelerator | 10685 |  |
| `student-fm-guided-20261129/C2-loo/accelerator-S1+score-M-s1` | `S1+score` | 1 | accelerator | 12477 |  |
| `student-fm-guided-20261129/C2-loo/accelerator-S1+score-M-s2` | `S1+score` | 2 | accelerator | 10813 |  |
| `student-fm-guided-20261129/C2-loo/accelerator-S1+score-M-s3` | `S1+score` | 3 | accelerator | 11837 |  |
| `student-fm-guided-20261129/C2-loo/accelerator-S1+score-M-s4` | `S1+score` | 4 | accelerator | 10941 |  |
| `student-fm-guided-20261129/C2-loo/correlated_signal-main-M-s0` | `main` | 0 | correlated_signal | 11837 |  |
| `student-fm-guided-20261129/C2-loo/correlated_signal-main-M-s1` | `main` | 1 | correlated_signal | 12477 |  |
| `student-fm-guided-20261129/C2-loo/correlated_signal-main-M-s2` | `main` | 2 | correlated_signal | 11965 |  |
| `student-fm-guided-20261129/C2-loo/correlated_signal-main-M-s3` | `main` | 3 | correlated_signal | 11581 |  |
| `student-fm-guided-20261129/C2-loo/correlated_signal-main-M-s4` | `main` | 4 | correlated_signal | 11453 |  |
| `student-fm-guided-20261129/C2-loo/max_speedometer-main-M-s0` | `main` | 0 | max_speedometer | 10685 |  |
| `student-fm-guided-20261129/C2-loo/max_speedometer-main-M-s1` | `main` | 1 | max_speedometer | 12477 |  |
| `student-fm-guided-20261129/C2-loo/max_speedometer-main-M-s2` | `main` | 2 | max_speedometer | 11709 |  |
| `student-fm-guided-20261129/C2-loo/max_speedometer-main-M-s3` | `main` | 3 | max_speedometer | 11069 |  |
| `student-fm-guided-20261129/C2-loo/max_speedometer-main-M-s4` | `main` | 4 | max_speedometer | 11069 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_off-main-M-s0` | `main` | 0 | reverse_light_off | 12349 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_off-main-M-s1` | `main` | 1 | reverse_light_off | 11709 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_off-main-M-s2` | `main` | 2 | reverse_light_off | 11709 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_off-main-M-s3` | `main` | 3 | reverse_light_off | 12221 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_off-main-M-s4` | `main` | 4 | reverse_light_off | 12349 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_on-main-M-s0` | `main` | 0 | reverse_light_on | 12477 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_on-main-M-s1` | `main` | 1 | reverse_light_on | 11197 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_on-main-M-s2` | `main` | 2 | reverse_light_on | 12477 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_on-main-M-s3` | `main` | 3 | reverse_light_on | 12093 |  |
| `student-fm-guided-20261129/C2-loo/reverse_light_on-main-M-s4` | `main` | 4 | reverse_light_on | 11581 |  |
| `student-fm-guided-20261129/C2-loo/fuzzing-main-M-s0` | `main` | 0 | fuzzing | 12093 |  |
| `student-fm-guided-20261129/C2-loo/fuzzing-main-M-s1` | `main` | 1 | fuzzing | 10941 |  |
| `student-fm-guided-20261129/C2-loo/fuzzing-main-M-s2` | `main` | 2 | fuzzing | 12605 |  |
| `student-fm-guided-20261129/C2-loo/fuzzing-main-M-s3` | `main` | 3 | fuzzing | 12221 |  |
| `student-fm-guided-20261129/C2-loo/fuzzing-main-M-s4` | `main` | 4 | fuzzing | 12477 |  |
| `student-fm-guided-20261129/C2-loo/accelerator-main-M-s0` | `main` | 0 | accelerator | 11197 |  |
| `student-fm-guided-20261129/C2-loo/accelerator-main-M-s1` | `main` | 1 | accelerator | 11837 |  |
| `student-fm-guided-20261129/C2-loo/accelerator-main-M-s2` | `main` | 2 | accelerator | 10813 |  |
| `student-fm-guided-20261129/C2-loo/accelerator-main-M-s3` | `main` | 3 | accelerator | 10685 |  |
| `student-fm-guided-20261129/C2-loo/accelerator-main-M-s4` | `main` | 4 | accelerator | 12221 |  |

## 分數一模一樣的模型

這次考試全部的分數檔（挑中的、最後一步的、沿用 12/19 的、兩張表自己的）一起查過。

這些模型到第 10,557 步為止只練填空，同種子、同架構的訓練完全一樣，所以都挑到這一步的時候分數會相同。重跑訓練有很小的浮點誤差，可能只有幾段相同。判定用每個模型自己的分數照實算。

三個條件都成立才算：種子相同；挑中的都是第 10,557 步；都不教特徵，而且分數頭的形式相同。其他的模型分數相同就停，不給判定。

這次沒有這種情況。

## 沿用 12/19 分數的 15 個模型

照 2.3-18 不重新打分；分數檔跟考試前寫好的模型鎖定檔記的 sha256 一樣。
12/19 的考卷分數沒有更早的雜湊可比，從這次鎖定起才受保護。

| 模型 | 分數檔 sha256 |
| --- | --- |
| `student-fm-guided-20261129/C1b/C-M-s0` | `694a1967f1c1` |
| `student-fm-guided-20261129/C1b/C-M-s1` | `b1bbbe59d09b` |
| `student-fm-guided-20261129/C1b/C-M-s2` | `118c2e3638e5` |
| `student-fm-guided-20261129/C1b/S1-M-s0` | `23347aa5dc63` |
| `student-fm-guided-20261129/C1b/S1-M-s1` | `331c8a73afcb` |
| `student-fm-guided-20261129/C1b/S1-M-s2` | `1df01d8eb1e8` |
| `student-rerun-20261219/seen/s-dense-s0` | `ea36f1a26020` |
| `student-rerun-20261219/seen/s-dense-s1` | `a68fc22ba2a3` |
| `student-rerun-20261219/seen/s-dense-s2` | `22a7c99b5934` |
| `student-fm-guided-20261129/C1b/S1+score-M-s0` | `09539b286132` |
| `student-fm-guided-20261129/C1b/S1+score-M-s1` | `0a99871585f3` |
| `student-fm-guided-20261129/C1b/S1+score-M-s2` | `d708a8a4acec` |
| `student-fm-guided-20261129/C1b/main-M-s0` | `f4981bc5bd03` |
| `student-fm-guided-20261129/C1b/main-M-s1` | `45cd93e8c18b` |
| `student-fm-guided-20261129/C1b/main-M-s2` | `0abd99d04cf5` |

打分紀錄跟模型鎖定檔（sha256 `69602564aa86`）一樣；每個用到的分數檔，都跟打分時的 `scores.json` 或鎖定檔記的 sha256 一樣。

## 各組的數字：`q_align`（判定用）

| 組 | 種子 | AUROC（10 類平均） | AUROC（合起來） | 誤報 1% 的偵測率（10 類平均） | 誤報 1% 的偵測率（合起來） | 誤報 1% 的實際誤報率 | 原本門檻的偵測率（10 類平均） | 原本門檻的偵測率（合起來） | 原本門檻的誤報率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `S1+dense` | 0 | 0.9914 | 0.9897 | 94.41% | 93.51% | 0.98% | 95.98% | 95.26% | 2.65% |
| `S1+dense` | 1 | 0.9905 | 0.9883 | 94.92% | 93.76% | 0.98% | 95.44% | 94.41% | 1.74% |
| `S1+dense` | 2 | 0.9939 | 0.9926 | 98.12% | 97.85% | 0.98% | 98.65% | 98.50% | 2.88% |
| `S1+dense` | 3 | 0.9973 | 0.9967 | 98.56% | 98.30% | 0.98% | 98.92% | 98.75% | 3.18% |
| `S1+dense` | 4 | 0.9927 | 0.9912 | 89.85% | 88.32% | 0.98% | 94.29% | 93.31% | 2.35% |
| `S1+dense` | **平均** | 0.9932 | 0.9917 | 95.17% | 94.35% | 0.98% | 96.66% | 96.05% | 2.56% |
| `C` | 0 | 0.9959 | 0.9958 | 95.13% | 95.56% | 0.98% | 99.17% | 99.15% | 10.60% |
| `C` | 1 | 0.9983 | 0.9980 | 99.01% | 98.95% | 0.98% | 99.48% | 99.35% | 10.75% |
| `C` | 2 | 0.9980 | 0.9976 | 99.25% | 99.20% | 0.98% | 99.08% | 99.00% | 0.15% |
| `C` | 3 | 0.9965 | 0.9957 | 97.28% | 96.71% | 0.98% | 99.32% | 99.20% | 15.75% |
| `C` | 4 | 0.9975 | 0.9970 | 99.20% | 99.10% | 0.98% | 99.56% | 99.45% | 24.75% |
| `C` | **平均** | 0.9972 | 0.9968 | 97.97% | 97.90% | 0.98% | 99.32% | 99.23% | 12.40% |
| `S1` | 0 | 0.9274 | 0.9134 | 38.20% | 29.44% | 0.98% | 37.57% | 28.79% | 0.98% |
| `S1` | 1 | 0.9311 | 0.9180 | 35.40% | 26.40% | 0.98% | 37.11% | 28.29% | 1.21% |
| `S1` | 2 | 0.9323 | 0.9205 | 40.30% | 33.48% | 0.98% | 42.56% | 35.88% | 1.29% |
| `S1` | 3 | 0.9383 | 0.9255 | 53.81% | 45.36% | 0.98% | 47.75% | 38.42% | 0.45% |
| `S1` | 4 | 0.9400 | 0.9282 | 51.31% | 43.56% | 0.98% | 48.84% | 40.82% | 0.91% |
| `S1` | **平均** | 0.9338 | 0.9211 | 43.80% | 35.65% | 0.98% | 42.77% | 34.44% | 0.97% |
| `main-dense` | 0 | 0.9970 | 0.9963 | 96.34% | 95.71% | 0.98% | 96.46% | 95.86% | 1.06% |
| `main-dense` | 1 | 0.9948 | 0.9938 | 96.69% | 96.16% | 0.98% | 97.89% | 97.55% | 1.89% |
| `main-dense` | 2 | 0.9935 | 0.9922 | 96.76% | 96.56% | 0.98% | 96.64% | 96.41% | 0.98% |
| `main-dense` | 3 | 0.9953 | 0.9942 | 97.88% | 97.41% | 0.98% | 97.92% | 97.46% | 1.06% |
| `main-dense` | 4 | 0.9929 | 0.9915 | 95.50% | 95.26% | 0.98% | 95.94% | 95.71% | 1.14% |
| `main-dense` | **平均** | 0.9947 | 0.9936 | 96.64% | 96.22% | 0.98% | 96.97% | 96.60% | 1.23% |
| `S1+score` | 0 | 0.9761 | 0.9730 | 78.62% | 76.00% | 0.98% | 96.37% | 95.86% | 18.09% |
| `S1+score` | 1 | 0.9903 | 0.9885 | 86.03% | 83.38% | 0.98% | 98.84% | 98.70% | 17.26% |
| `S1+score` | 2 | 0.9904 | 0.9891 | 90.09% | 89.02% | 0.98% | 91.86% | 90.87% | 2.12% |
| `S1+score` | 3 | 0.9982 | 0.9978 | 97.32% | 96.66% | 0.98% | 99.40% | 99.25% | 6.36% |
| `S1+score` | 4 | 0.9721 | 0.9679 | 81.27% | 79.44% | 0.98% | 95.90% | 95.31% | 22.86% |
| `S1+score` | **平均** | 0.9854 | 0.9832 | 86.67% | 84.90% | 0.98% | 96.47% | 96.00% | 13.34% |
| `main` | 0 | 0.9992 | 0.9990 | 98.56% | 98.35% | 0.98% | 99.96% | 99.95% | 10.37% |
| `main` | 1 | 0.9958 | 0.9953 | 93.71% | 92.81% | 0.98% | 98.65% | 98.50% | 6.74% |
| `main` | 2 | 0.9958 | 0.9960 | 93.84% | 93.51% | 0.98% | 98.90% | 99.00% | 7.80% |
| `main` | 3 | 0.9994 | 0.9994 | 99.25% | 99.30% | 0.98% | 99.84% | 99.85% | 8.86% |
| `main` | 4 | 0.9942 | 0.9934 | 92.73% | 91.52% | 0.98% | 97.02% | 96.66% | 3.94% |
| `main` | **平均** | 0.9968 | 0.9966 | 95.62% | 95.10% | 0.98% | 98.88% | 98.79% | 7.54% |
| `S1+dense@last` | 0 | 0.9910 | 0.9893 | 91.77% | 90.67% | 0.98% | 92.10% | 91.02% | 1.51% |
| `S1+dense@last` | 1 | 0.9819 | 0.9779 | 87.41% | 84.93% | 0.98% | 89.02% | 86.78% | 1.89% |
| `S1+dense@last` | 2 | 0.9888 | 0.9866 | 92.81% | 91.67% | 0.98% | 92.56% | 91.37% | 0.98% |
| `S1+dense@last` | 3 | 0.9957 | 0.9948 | 94.95% | 94.06% | 0.98% | 95.20% | 94.36% | 1.29% |
| `S1+dense@last` | 4 | 0.9873 | 0.9853 | 87.49% | 86.08% | 0.98% | 89.78% | 88.37% | 1.97% |
| `S1+dense@last` | **平均** | 0.9889 | 0.9868 | 90.89% | 89.48% | 0.98% | 91.73% | 90.38% | 1.53% |
| `main-dense@last` | 0 | 0.9902 | 0.9884 | 89.80% | 87.97% | 0.98% | 90.58% | 88.92% | 1.44% |
| `main-dense@last` | 1 | 0.9935 | 0.9921 | 93.63% | 92.37% | 0.98% | 94.34% | 93.21% | 1.44% |
| `main-dense@last` | 2 | 0.9842 | 0.9810 | 90.14% | 88.27% | 0.98% | 90.18% | 88.32% | 1.06% |
| `main-dense@last` | 3 | 0.9854 | 0.9825 | 88.60% | 86.58% | 0.98% | 88.60% | 86.58% | 1.06% |
| `main-dense@last` | 4 | 0.9890 | 0.9871 | 87.39% | 85.78% | 0.98% | 88.20% | 86.58% | 1.06% |
| `main-dense@last` | **平均** | 0.9885 | 0.9862 | 89.91% | 88.19% | 0.98% | 90.38% | 88.72% | 1.21% |
| `C@last` | 0 | 0.9977 | 0.9973 | 99.25% | 99.25% | 0.98% | 99.33% | 99.30% | 1.82% |
| `C@last` | 1 | 0.9987 | 0.9985 | 99.32% | 99.20% | 0.98% | 99.52% | 99.40% | 3.48% |
| `C@last` | 2 | 0.9974 | 0.9968 | 98.85% | 98.80% | 0.98% | 99.25% | 99.20% | 3.18% |
| `C@last` | 3 | 0.9980 | 0.9975 | 99.44% | 99.30% | 0.98% | 99.56% | 99.45% | 18.17% |
| `C@last` | 4 | 0.9977 | 0.9971 | 99.32% | 99.20% | 0.98% | 99.52% | 99.40% | 18.40% |
| `C@last` | **平均** | 0.9979 | 0.9974 | 99.24% | 99.15% | 0.98% | 99.43% | 99.35% | 9.01% |
| `S1@last` | 0 | 0.9274 | 0.9134 | 38.20% | 29.44% | 0.98% | 37.57% | 28.79% | 0.98% |
| `S1@last` | 1 | 0.9311 | 0.9180 | 35.40% | 26.40% | 0.98% | 37.11% | 28.29% | 1.21% |
| `S1@last` | 2 | 0.9348 | 0.9225 | 43.34% | 36.13% | 0.98% | 42.90% | 35.63% | 0.83% |
| `S1@last` | 3 | 0.9383 | 0.9255 | 53.81% | 45.36% | 0.98% | 47.75% | 38.42% | 0.45% |
| `S1@last` | 4 | 0.9356 | 0.9234 | 47.35% | 39.62% | 0.98% | 48.58% | 41.02% | 1.14% |
| `S1@last` | **平均** | 0.9334 | 0.9206 | 43.62% | 35.39% | 0.98% | 42.78% | 34.43% | 0.92% |
| `T-S1+dense` | 0 | 0.9893 | 0.9870 | 72.05% | 66.12% | 0.98% | 73.37% | 67.71% | 1.06% |
| `T-S1+dense` | 1 | 0.9959 | 0.9950 | 86.57% | 83.68% | 0.98% | 88.41% | 85.93% | 1.06% |
| `T-S1+dense` | 2 | 0.9904 | 0.9884 | 79.40% | 75.10% | 0.98% | 82.96% | 79.39% | 1.29% |
| `T-S1+dense` | 3 | 0.9899 | 0.9877 | 77.02% | 72.11% | 0.98% | 75.71% | 70.61% | 0.76% |
| `T-S1+dense` | 4 | 0.9851 | 0.9819 | 73.13% | 67.42% | 0.98% | 71.79% | 65.82% | 0.53% |
| `T-S1+dense` | **平均** | 0.9901 | 0.9880 | 77.64% | 72.88% | 0.98% | 78.45% | 73.89% | 0.94% |
| `tables-S1+score` | 0 | 0.9947 | 0.9941 | 92.94% | 91.57% | 0.98% | 98.58% | 98.35% | 9.08% |
| `tables-S1+score` | 1 | 0.9963 | 0.9957 | 95.74% | 95.01% | 0.98% | 99.72% | 99.70% | 22.71% |
| `tables-S1+score` | 2 | 0.9955 | 0.9948 | 97.00% | 96.46% | 0.98% | 98.72% | 98.50% | 2.95% |
| `tables-S1+score` | 3 | 0.9951 | 0.9941 | 94.29% | 93.16% | 0.98% | 100.00% | 100.00% | 63.66% |
| `tables-S1+score` | 4 | 0.9989 | 0.9989 | 98.86% | 98.70% | 0.98% | 99.76% | 99.80% | 10.07% |
| `tables-S1+score` | **平均** | 0.9961 | 0.9955 | 95.77% | 94.98% | 0.98% | 99.36% | 99.27% | 21.70% |
| `two-tables` | 沒有種子 | 0.9924 | 0.9912 | 77.39% | 73.25% | 0.98% | 61.99% | 55.64% | 0.08% |

`S1+dense` 減其他組（同種子配對；AUROC 以外都是百分點）：

| 組 | AUROC（10 類平均） | AUROC（合起來） | 誤報 1% 的偵測率（10 類平均） | 誤報 1% 的偵測率（合起來） | 原本門檻的偵測率（10 類平均） | 原本門檻的偵測率（合起來） | 原本門檻的誤報率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C` | -0.0041 [-0.0079, -0.0002] | -0.0051 [-0.0099, -0.0003] | -2.80 [-7.93, +2.32] | -3.55 [-9.39, +2.29] | -2.67 [-5.38, +0.04] | -3.18 [-6.41, +0.04] | -9.84 [-21.07, +1.39] |
| `S1` | +0.0593 [+0.0541, +0.0646] | +0.0706 [+0.0646, +0.0766] | +51.37 [+39.92, +62.81] | +58.70 [+46.87, +70.54] | +53.89 [+46.98, +60.79] | +61.61 [+54.54, +68.68] | +1.59 [+0.62, +2.56] |
| `main-dense` | -0.0015 [-0.0055, +0.0025] | -0.0019 [-0.0068, +0.0030] | -1.46 [-4.88, +1.96] | -1.87 [-5.97, +2.24] | -0.31 [-2.59, +1.96] | -0.55 [-3.36, +2.26] | +1.33 [+0.22, +2.45] |
| `S1+score` | +0.0077 [-0.0042, +0.0197] | +0.0085 [-0.0051, +0.0220] | +8.50 [+2.11, +14.90] | +9.45 [+2.44, +16.46] | +0.19 [-4.64, +5.01] | +0.05 [-5.55, +5.65] | -10.78 [-22.05, +0.49] |
| `main` | -0.0037 [-0.0071, -0.0003] | -0.0049 [-0.0088, -0.0011] | -0.45 [-4.60, +3.71] | -0.75 [-5.21, +3.71] | -2.22 [-4.17, -0.27] | -2.74 [-5.04, -0.45] | -4.98 [-7.72, -2.24] |
| `S1+dense@last` | +0.0042 [+0.0001, +0.0083] | +0.0049 [+0.0000, +0.0098] | +4.28 [+1.63, +6.94] | +4.87 [+1.54, +8.20] | +4.93 [+3.37, +6.48] | +5.67 [+3.68, +7.65] | +1.03 [-0.10, +2.16] |
| `main-dense@last` | +0.0047 [-0.0029, +0.0123] | +0.0055 [-0.0037, +0.0147] | +5.26 [+0.72, +9.80] | +6.16 [+0.65, +11.67] | +6.28 [+1.95, +10.61] | +7.33 [+2.11, +12.54] | +1.35 [+0.49, +2.21] |
| `C@last` | -0.0047 [-0.0083, -0.0012] | -0.0057 [-0.0101, -0.0014] | -4.06 [-8.50, +0.38] | -4.80 [-9.90, +0.30] | -2.78 [-5.37, -0.19] | -3.30 [-6.39, -0.22] | -6.45 [-16.80, +3.90] |
| `S1@last` | +0.0597 [+0.0565, +0.0629] | +0.0711 [+0.0672, +0.0750] | +51.55 [+42.26, +60.84] | +58.96 [+49.23, +68.69] | +53.87 [+47.13, +60.62] | +61.62 [+54.43, +68.80] | +1.64 [+0.60, +2.67] |
| `T-S1+dense` | +0.0030 [-0.0035, +0.0096] | +0.0037 [-0.0043, +0.0117] | +17.54 [+10.58, +24.50] | +21.47 [+12.93, +30.00] | +18.21 [+9.56, +26.86] | +22.16 [+11.59, +32.72] | +1.62 [+0.84, +2.40] |
| `tables-S1+score` | -0.0030 [-0.0072, +0.0013] | -0.0038 [-0.0091, +0.0015] | -0.60 [-6.86, +5.66] | -0.63 [-7.96, +6.70] | -2.70 [-5.46, +0.06] | -3.22 [-6.58, +0.13] | -19.14 [-49.34, +11.07] |

每一檔用原本門檻的誤報率（各種子平均）：

| 檔 | 正常窗 | `S1+dense` | `C` | `S1` | `main-dense` | `S1+score` | `main` | `S1+dense@last` | `main-dense@last` | `C@last` | `S1@last` | `T-S1+dense` | `tables-S1+score` | `two-tables` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `correlated_signal_attack_3_masquerade` | 61 | 0.98% | 24.26% | 0.00% | 0.00% | 11.48% | 1.97% | 0.33% | 0.66% | 16.07% | 0.33% | 0.98% | 46.89% | 0.00% |
| `max_engine_coolant_temp_attack_masquerade` | 354 | 0.17% | 14.86% | 0.06% | 0.40% | 2.43% | 2.71% | 0.06% | 0.23% | 9.38% | 0.11% | 0.00% | 17.01% | 0.00% |
| `max_speedometer_attack_2_masquerade` | 280 | 1.79% | 22.57% | 0.64% | 0.57% | 14.93% | 3.64% | 0.50% | 0.57% | 21.07% | 0.64% | 0.50% | 35.43% | 0.36% |
| `reverse_light_off_attack_1_masquerade` | 291 | 4.26% | 0.34% | 0.69% | 2.75% | 4.33% | 9.00% | 3.02% | 3.23% | 0.34% | 0.55% | 0.82% | 4.47% | 0.00% |
| `reverse_light_on_attack_1_masquerade` | 335 | 4.54% | 9.61% | 2.63% | 1.55% | 31.70% | 15.64% | 2.87% | 1.13% | 4.78% | 2.45% | 2.39% | 25.55% | 0.00% |

每一類的 AUROC／誤報 1% 的偵測率／原本門檻的偵測率（各種子平均）：

| 類 | 攻擊窗 | `S1+dense` | `C` | `S1` | `main-dense` | `S1+score` | `main` | `S1+dense@last` | `main-dense@last` | `C@last` | `S1@last` | `T-S1+dense` | `tables-S1+score` | `two-tables` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `correlated_signal` | 246 | 1.0000／99.8%／100.0% | 0.9995／99.7%／100.0% | 0.9632／27.2%／26.2% | 1.0000／100.0%／100.0% | 0.9944／94.5%／99.1% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9624／24.4%／23.7% | 0.9724／31.5%／33.1% | 0.9913／84.1%／99.3% | 0.9704／1.6%／0.0% |
| `max_speedometer` | 250 | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9467／16.1%／13.4% | 0.9999／100.0%／100.0% | 0.9995／99.2%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9999／99.7%／99.9% | 1.0000／100.0%／100.0% | 0.9439／13.7%／11.8% | 0.9989／96.2%／97.0% | 0.9999／100.0%／100.0% | 0.9923／86.0%／50.8% |
| `reverse_light_off` | 132 | 0.9988／97.6%／98.9% | 0.9990／98.8%／99.5% | 0.9674／42.3%／41.4% | 0.9980／96.8%／97.1% | 0.9883／86.5%／97.0% | 0.9942／93.6%／98.2% | 0.9988／97.1%／98.2% | 0.9985／97.4%／97.6% | 0.9999／99.5%／99.7% | 0.9673／40.8%／40.0% | 0.9987／97.3%／97.1% | 0.9964／98.8%／99.4% | 0.9927／90.2%／67.4% |
| `reverse_light_on` | 250 | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9755／46.8%／45.3% | 0.9985／96.7%／97.2% | 0.9999／99.8%／100.0% | 0.9955／92.8%／97.8% | 1.0000／100.0%／100.0% | 0.9962／92.0%／92.6% | 1.0000／100.0%／100.0% | 0.9759／49.8%／48.6% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9994／99.6%／78.0% |
| `fuzzing` | 13 | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% |
| `accelerator` | 250 | 0.9397／70.4%／76.6% | 0.9780／89.8%／94.6% | 0.6578／2.2%／2.2% | 0.9542／81.5%／83.4% | 0.9273／43.0%／87.8% | 0.9831／74.5%／94.4% | 0.9471／77.3%／80.2% | 0.9616／80.6%／81.5% | 0.9799／94.2%／95.3% | 0.6521／2.0%／2.0% | 0.9584／19.8%／22.9% | 0.9826／91.3%／96.2% | 0.9956／93.6%／33.6% |
| `masq_correlated_signal` | 236 | 0.9952／86.2%／92.8% | 0.9988／97.1%／99.9% | 0.8713／2.5%／2.3% | 0.9983／95.1%／95.3% | 0.9510／49.9%／82.4% | 0.9993／98.8%／99.8% | 0.9458／38.6%／42.0% | 0.9296／32.3%／34.6% | 1.0000／99.9%／100.0% | 0.8756／2.2%／2.2% | 0.9728／31.6%／34.7% | 0.9923／84.3%／99.1% | 0.9741／3.0%／0.0% |
| `masq_max_speedometer` | 250 | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9777／45.4%／42.5% | 0.9998／99.7%／99.7% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9998／99.8%／99.8% | 1.0000／100.0%／100.0% | 0.9766／44.0%／41.3% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9999／100.0%／95.6% |
| `masq_reverse_light_off` | 127 | 0.9980／97.8%／98.3% | 0.9970／94.5%／99.2% | 0.9870／75.1%／74.6% | 0.9984／96.9%／97.2% | 0.9939／93.9%／98.4% | 0.9966／97.0%／98.6% | 0.9977／95.9%／97.0% | 0.9990／97.5%／98.0% | 0.9993／98.7%／99.4% | 0.9884／77.2%／76.5% | 0.9999／99.8%／99.7% | 0.9986／99.2%／99.5% | 0.9999／100.0%／96.1% |
| `masq_reverse_light_on` | 250 | 1.0000／99.9%／100.0% | 1.0000／99.9%／100.0% | 0.9915／80.4%／79.8% | 0.9997／99.7%／99.8% | 1.0000／99.8%／100.0% | 0.9998／99.4%／100.0% | 1.0000／99.9%／99.9% | 0.9999／99.8%／99.8% | 1.0000／100.0%／100.0% | 0.9922／82.2%／81.8% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／98.4% |

## 各組的數字：`percentile`（並列，不影響判定）

| 組 | 種子 | AUROC（10 類平均） | AUROC（合起來） | 誤報 1% 的偵測率（10 類平均） | 誤報 1% 的偵測率（合起來） | 誤報 1% 的實際誤報率 | 原本門檻的偵測率（10 類平均） | 原本門檻的偵測率（合起來） | 原本門檻的誤報率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `S1+dense` | 0 | 0.9913 | 0.9896 | 93.11% | 92.12% | 0.45% | 95.78% | 95.06% | 2.65% |
| `S1+dense` | 1 | 0.9905 | 0.9882 | 94.80% | 93.61% | 0.98% | 95.48% | 94.46% | 1.82% |
| `S1+dense` | 2 | 0.9939 | 0.9926 | 98.12% | 97.85% | 0.91% | 98.65% | 98.50% | 2.80% |
| `S1+dense` | 3 | 0.9969 | 0.9963 | 98.27% | 97.95% | 0.45% | 98.92% | 98.75% | 3.33% |
| `S1+dense` | 4 | 0.9927 | 0.9912 | 89.29% | 87.72% | 0.68% | 94.62% | 93.66% | 2.42% |
| `S1+dense` | **平均** | 0.9931 | 0.9916 | 94.72% | 93.85% | 0.70% | 96.69% | 96.09% | 2.60% |
| `C` | 0 | 0.9827 | 0.9825 | 0.00% | 0.00% | 0.00% | 99.17% | 99.15% | 10.67% |
| `C` | 1 | 0.9800 | 0.9796 | 0.00% | 0.00% | 0.00% | 99.48% | 99.35% | 10.98% |
| `C` | 2 | 0.9977 | 0.9972 | 99.25% | 99.20% | 0.98% | 99.12% | 99.05% | 0.15% |
| `C` | 3 | 0.9415 | 0.9410 | 0.00% | 0.00% | 0.00% | 99.32% | 99.20% | 15.67% |
| `C` | 4 | 0.9656 | 0.9651 | 0.00% | 0.00% | 0.00% | 99.56% | 99.45% | 24.53% |
| `C` | **平均** | 0.9735 | 0.9731 | 19.85% | 19.84% | 0.20% | 99.33% | 99.24% | 12.40% |
| `S1` | 0 | 0.9273 | 0.9134 | 37.97% | 29.24% | 0.98% | 37.57% | 28.79% | 0.98% |
| `S1` | 1 | 0.9311 | 0.9180 | 34.92% | 25.90% | 0.98% | 37.11% | 28.29% | 1.21% |
| `S1` | 2 | 0.9322 | 0.9204 | 40.18% | 33.33% | 0.98% | 42.49% | 35.83% | 1.29% |
| `S1` | 3 | 0.9383 | 0.9255 | 53.77% | 45.31% | 0.98% | 47.75% | 38.42% | 0.45% |
| `S1` | 4 | 0.9400 | 0.9282 | 50.91% | 43.16% | 0.98% | 48.32% | 40.22% | 0.91% |
| `S1` | **平均** | 0.9338 | 0.9211 | 43.55% | 35.39% | 0.98% | 42.65% | 34.31% | 0.97% |
| `main-dense` | 0 | 0.9970 | 0.9964 | 96.30% | 95.66% | 0.98% | 96.30% | 95.66% | 0.98% |
| `main-dense` | 1 | 0.9948 | 0.9938 | 96.26% | 95.66% | 0.76% | 97.69% | 97.36% | 1.82% |
| `main-dense` | 2 | 0.9934 | 0.9921 | 96.72% | 96.51% | 0.98% | 96.56% | 96.31% | 0.98% |
| `main-dense` | 3 | 0.9953 | 0.9942 | 97.96% | 97.50% | 0.83% | 97.84% | 97.36% | 0.83% |
| `main-dense` | 4 | 0.9928 | 0.9915 | 95.66% | 95.41% | 0.98% | 96.10% | 95.91% | 1.14% |
| `main-dense` | **平均** | 0.9947 | 0.9936 | 96.58% | 96.15% | 0.91% | 96.90% | 96.52% | 1.15% |
| `S1+score` | 0 | 0.9482 | 0.9460 | 0.00% | 0.00% | 0.00% | 96.20% | 95.66% | 17.71% |
| `S1+score` | 1 | 0.9875 | 0.9858 | 83.72% | 80.69% | 0.68% | 98.47% | 98.25% | 15.29% |
| `S1+score` | 2 | 0.9904 | 0.9890 | 89.89% | 88.82% | 0.91% | 91.86% | 90.87% | 2.04% |
| `S1+score` | 3 | 0.9980 | 0.9975 | 97.24% | 96.56% | 0.91% | 99.28% | 99.10% | 5.22% |
| `S1+score` | 4 | 0.9555 | 0.9517 | 0.00% | 0.00% | 0.00% | 95.73% | 95.11% | 22.56% |
| `S1+score` | **平均** | 0.9759 | 0.9740 | 54.17% | 53.21% | 0.50% | 96.31% | 95.80% | 12.57% |
| `main` | 0 | 0.9956 | 0.9955 | 98.40% | 98.20% | 0.76% | 99.96% | 99.95% | 10.30% |
| `main` | 1 | 0.9947 | 0.9943 | 92.72% | 91.77% | 0.68% | 98.81% | 98.70% | 7.65% |
| `main` | 2 | 0.9950 | 0.9952 | 92.43% | 92.22% | 0.91% | 98.82% | 98.95% | 8.10% |
| `main` | 3 | 0.9989 | 0.9990 | 99.25% | 99.30% | 0.98% | 99.88% | 99.90% | 9.24% |
| `main` | 4 | 0.9936 | 0.9929 | 92.45% | 91.17% | 0.98% | 97.02% | 96.66% | 4.31% |
| `main` | **平均** | 0.9956 | 0.9954 | 95.05% | 94.53% | 0.86% | 98.90% | 98.83% | 7.92% |
| `S1+dense@last` | 0 | 0.9909 | 0.9892 | 91.69% | 90.57% | 0.98% | 92.10% | 91.02% | 1.51% |
| `S1+dense@last` | 1 | 0.9818 | 0.9778 | 87.41% | 84.88% | 0.98% | 89.18% | 86.98% | 1.97% |
| `S1+dense@last` | 2 | 0.9887 | 0.9865 | 92.72% | 91.57% | 0.98% | 92.72% | 91.57% | 0.98% |
| `S1+dense@last` | 3 | 0.9957 | 0.9948 | 94.90% | 94.01% | 0.91% | 95.16% | 94.31% | 1.29% |
| `S1+dense@last` | 4 | 0.9874 | 0.9855 | 87.73% | 86.33% | 0.98% | 89.87% | 88.57% | 1.89% |
| `S1+dense@last` | **平均** | 0.9889 | 0.9867 | 90.89% | 89.47% | 0.97% | 91.81% | 90.49% | 1.53% |
| `main-dense@last` | 0 | 0.9902 | 0.9885 | 89.76% | 87.92% | 0.98% | 90.67% | 89.02% | 1.44% |
| `main-dense@last` | 1 | 0.9936 | 0.9921 | 93.47% | 92.22% | 0.98% | 94.54% | 93.46% | 1.51% |
| `main-dense@last` | 2 | 0.9838 | 0.9805 | 89.93% | 88.02% | 0.83% | 90.18% | 88.32% | 1.06% |
| `main-dense@last` | 3 | 0.9853 | 0.9824 | 88.48% | 86.43% | 0.98% | 88.56% | 86.53% | 1.06% |
| `main-dense@last` | 4 | 0.9889 | 0.9870 | 87.40% | 85.83% | 0.83% | 89.19% | 87.82% | 1.29% |
| `main-dense@last` | **平均** | 0.9884 | 0.9861 | 89.81% | 88.08% | 0.92% | 90.63% | 89.03% | 1.27% |
| `C@last` | 0 | 0.9977 | 0.9973 | 99.25% | 99.25% | 0.91% | 99.33% | 99.30% | 1.74% |
| `C@last` | 1 | 0.9934 | 0.9931 | 0.00% | 0.00% | 0.00% | 99.52% | 99.40% | 3.48% |
| `C@last` | 2 | 0.9973 | 0.9967 | 98.77% | 98.70% | 0.83% | 99.25% | 99.20% | 3.10% |
| `C@last` | 3 | 0.9668 | 0.9663 | 0.00% | 0.00% | 0.00% | 99.56% | 99.45% | 18.02% |
| `C@last` | 4 | 0.9947 | 0.9941 | 99.28% | 99.15% | 0.61% | 99.52% | 99.40% | 17.71% |
| `C@last` | **平均** | 0.9900 | 0.9895 | 59.46% | 59.42% | 0.47% | 99.43% | 99.35% | 8.81% |
| `S1@last` | 0 | 0.9273 | 0.9134 | 37.97% | 29.24% | 0.98% | 37.57% | 28.79% | 0.98% |
| `S1@last` | 1 | 0.9311 | 0.9180 | 34.92% | 25.90% | 0.98% | 37.11% | 28.29% | 1.21% |
| `S1@last` | 2 | 0.9349 | 0.9225 | 43.30% | 36.08% | 0.98% | 42.78% | 35.48% | 0.83% |
| `S1@last` | 3 | 0.9383 | 0.9255 | 53.77% | 45.31% | 0.98% | 47.75% | 38.42% | 0.45% |
| `S1@last` | 4 | 0.9356 | 0.9234 | 47.15% | 39.42% | 0.98% | 48.58% | 41.02% | 1.14% |
| `S1@last` | **平均** | 0.9334 | 0.9206 | 43.42% | 35.19% | 0.98% | 42.76% | 34.40% | 0.92% |
| `T-S1+dense` | 0 | 0.9889 | 0.9867 | 71.89% | 65.92% | 0.91% | 73.58% | 67.96% | 1.06% |
| `T-S1+dense` | 1 | 0.9959 | 0.9950 | 86.29% | 83.33% | 0.98% | 87.80% | 85.18% | 1.06% |
| `T-S1+dense` | 2 | 0.9901 | 0.9881 | 79.44% | 75.15% | 0.98% | 82.96% | 79.39% | 1.29% |
| `T-S1+dense` | 3 | 0.9902 | 0.9881 | 77.59% | 72.80% | 0.98% | 75.54% | 70.41% | 0.76% |
| `T-S1+dense` | 4 | 0.9850 | 0.9818 | 73.01% | 67.27% | 0.83% | 71.43% | 65.42% | 0.53% |
| `T-S1+dense` | **平均** | 0.9900 | 0.9879 | 77.64% | 72.89% | 0.94% | 78.26% | 73.67% | 0.94% |
| `tables-S1+score` | 0 | 0.9907 | 0.9901 | 92.69% | 91.27% | 0.91% | 98.58% | 98.35% | 8.86% |
| `tables-S1+score` | 1 | 0.9810 | 0.9807 | 0.00% | 0.00% | 0.00% | 99.72% | 99.70% | 22.48% |
| `tables-S1+score` | 2 | 0.9943 | 0.9936 | 95.48% | 94.66% | 0.98% | 98.68% | 98.45% | 2.95% |
| `tables-S1+score` | 3 | 0.8466 | 0.8464 | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | 64.04% |
| `tables-S1+score` | 4 | 0.9954 | 0.9955 | 98.86% | 98.70% | 0.91% | 99.72% | 99.75% | 9.77% |
| `tables-S1+score` | **平均** | 0.9616 | 0.9613 | 57.41% | 56.93% | 0.56% | 99.34% | 99.25% | 21.62% |
| `two-tables` | 沒有種子 | 0.9924 | 0.9912 | 77.39% | 73.25% | 0.98% | 61.95% | 55.59% | 0.08% |

`S1+dense` 減其他組（同種子配對；AUROC 以外都是百分點）：

| 組 | AUROC（10 類平均） | AUROC（合起來） | 誤報 1% 的偵測率（10 類平均） | 誤報 1% 的偵測率（合起來） | 原本門檻的偵測率（10 類平均） | 原本門檻的偵測率（合起來） | 原本門檻的誤報率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C` | +0.0196 [-0.0088, +0.0479] | +0.0185 [-0.0104, +0.0474] | +74.87 [+21.98, +127.76] | +74.01 [+21.52, +126.51] | -2.64 [-5.23, -0.05] | -3.15 [-6.25, -0.05] | -9.80 [-20.84, +1.25] |
| `S1` | +0.0593 [+0.0540, +0.0645] | +0.0705 [+0.0645, +0.0764] | +51.17 [+39.63, +62.71] | +58.46 [+46.54, +70.38] | +54.04 [+47.57, +60.52] | +61.78 [+55.21, +68.34] | +1.64 [+0.63, +2.64] |
| `main-dense` | -0.0016 [-0.0056, +0.0024] | -0.0020 [-0.0069, +0.0029] | -1.86 [-5.67, +1.95] | -2.30 [-6.75, +2.16] | -0.21 [-2.42, +2.00] | -0.43 [-3.18, +2.32] | +1.45 [+0.31, +2.60] |
| `S1+score` | +0.0171 [-0.0091, +0.0434] | +0.0176 [-0.0097, +0.0449] | +40.55 [-17.06, +98.15] | +40.64 [-15.48, +96.76] | +0.38 [-4.26, +5.02] | +0.29 [-5.08, +5.66] | -9.96 [-21.10, +1.17] |
| `main` | -0.0025 [-0.0046, -0.0005] | -0.0038 [-0.0063, -0.0013] | -0.33 [-5.71, +5.05] | -0.68 [-6.36, +5.00] | -2.21 [-4.26, -0.16] | -2.74 [-5.13, -0.36] | -5.31 [-7.93, -2.70] |
| `S1+dense@last` | +0.0042 [-0.0000, +0.0083] | +0.0048 [-0.0001, +0.0098] | +3.83 [+0.64, +7.01] | +4.38 [+0.47, +8.29] | +4.88 [+3.39, +6.38] | +5.60 [+3.70, +7.50] | +1.07 [-0.05, +2.20] |
| `main-dense@last` | +0.0047 [-0.0030, +0.0124] | +0.0055 [-0.0038, +0.0148] | +4.91 [+0.14, +9.68] | +5.77 [+0.00, +11.53] | +6.06 [+1.60, +10.53] | +7.06 [+1.66, +12.46] | +1.33 [+0.42, +2.24] |
| `C@last` | +0.0031 [-0.0158, +0.0220] | +0.0021 [-0.0174, +0.0216] | +35.26 [-34.33, +104.84] | +34.43 [-35.28, +104.14] | -2.74 [-5.23, -0.26] | -3.26 [-6.24, -0.28] | -6.21 [-16.23, +3.81] |
| `S1@last` | +0.0596 [+0.0564, +0.0629] | +0.0710 [+0.0671, +0.0749] | +51.30 [+41.86, +60.73] | +58.66 [+48.79, +68.53] | +53.93 [+47.37, +60.49] | +61.69 [+54.71, +68.67] | +1.68 [+0.64, +2.72] |
| `T-S1+dense` | +0.0030 [-0.0034, +0.0094] | +0.0036 [-0.0043, +0.0116] | +17.07 [+10.66, +23.49] | +20.96 [+13.05, +28.87] | +18.43 [+10.00, +26.86] | +22.42 [+12.13, +32.70] | +1.67 [+0.85, +2.48] |
| `tables-S1+score` | +0.0314 [-0.0512, +0.1141] | +0.0303 [-0.0529, +0.1135] | +37.31 [-30.07, +104.69] | +36.93 [-30.14, +103.99] | -2.65 [-5.28, -0.02] | -3.16 [-6.38, +0.05] | -19.02 [-49.41, +11.38] |

每一檔用原本門檻的誤報率（各種子平均）：

| 檔 | 正常窗 | `S1+dense` | `C` | `S1` | `main-dense` | `S1+score` | `main` | `S1+dense@last` | `main-dense@last` | `C@last` | `S1@last` | `T-S1+dense` | `tables-S1+score` | `two-tables` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `correlated_signal_attack_3_masquerade` | 61 | 0.98% | 24.59% | 0.00% | 0.00% | 11.48% | 2.30% | 0.00% | 0.66% | 15.41% | 0.33% | 0.98% | 46.23% | 0.00% |
| `max_engine_coolant_temp_attack_masquerade` | 354 | 0.17% | 14.92% | 0.06% | 0.28% | 2.03% | 2.77% | 0.06% | 0.23% | 9.44% | 0.11% | 0.00% | 16.89% | 0.00% |
| `max_speedometer_attack_2_masquerade` | 280 | 1.86% | 22.64% | 0.64% | 0.57% | 13.86% | 4.07% | 0.50% | 0.57% | 20.29% | 0.64% | 0.50% | 35.07% | 0.36% |
| `reverse_light_off_attack_1_masquerade` | 291 | 4.40% | 0.27% | 0.69% | 2.61% | 3.92% | 9.48% | 3.02% | 3.37% | 0.27% | 0.55% | 0.82% | 4.60% | 0.00% |
| `reverse_light_on_attack_1_masquerade` | 335 | 4.54% | 9.49% | 2.63% | 1.49% | 30.33% | 16.24% | 2.93% | 1.25% | 4.78% | 2.45% | 2.39% | 25.67% | 0.00% |

每一類的 AUROC／誤報 1% 的偵測率／原本門檻的偵測率（各種子平均）：

| 類 | 攻擊窗 | `S1+dense` | `C` | `S1` | `main-dense` | `S1+score` | `main` | `S1+dense@last` | `main-dense@last` | `C@last` | `S1@last` | `T-S1+dense` | `tables-S1+score` | `two-tables` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `correlated_signal` | 246 | 0.9999／99.8%／100.0% | 0.9757／20.0%／100.0% | 0.9632／26.7%／25.9% | 1.0000／100.0%／100.0% | 0.9839／58.6%／99.0% | 0.9986／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9920／60.0%／100.0% | 0.9625／24.1%／23.7% | 0.9727／31.4%／32.4% | 0.9607／53.0%／99.3% | 0.9705／1.6%／0.0% |
| `max_speedometer` | 250 | 0.9999／99.9%／100.0% | 0.9757／20.0%／100.0% | 0.9467／16.0%／13.3% | 0.9999／100.0%／100.0% | 0.9878／59.7%／100.0% | 0.9986／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9999／99.8%／99.9% | 0.9921／60.0%／100.0% | 0.9439／13.5%／11.8% | 0.9987／96.1%／96.8% | 0.9642／60.0%／100.0% | 0.9923／86.0%／50.8% |
| `reverse_light_off` | 132 | 0.9987／97.1%／98.9% | 0.9751／19.8%／99.5% | 0.9674／41.8%／41.4% | 0.9980／96.7%／97.0% | 0.9795／56.7%／97.0% | 0.9928／92.3%／98.2% | 0.9987／97.3%／97.9% | 0.9985／97.6%／97.7% | 0.9919／59.5%／99.7% | 0.9673／40.5%／40.0% | 0.9985／97.3%／97.0% | 0.9612／59.5%／99.4% | 0.9927／90.2%／67.4% |
| `reverse_light_on` | 250 | 0.9999／100.0%／100.0% | 0.9757／20.0%／100.0% | 0.9755／46.3%／45.1% | 0.9985／96.7%／97.1% | 0.9879／59.7%／100.0% | 0.9944／92.3%／97.6% | 1.0000／100.0%／100.0% | 0.9962／91.2%／93.0% | 0.9921／60.0%／100.0% | 0.9759／49.4%／48.5% | 0.9998／100.0%／100.0% | 0.9642／60.0%／100.0% | 0.9994／99.6%／78.0% |
| `fuzzing` | 13 | 0.9999／100.0%／100.0% | 0.9757／20.0%／100.0% | 0.9998／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9880／60.0%／100.0% | 0.9986／100.0%／100.0% | 1.0000／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9921／60.0%／100.0% | 0.9999／100.0%／100.0% | 0.9998／100.0%／100.0% | 0.9642／60.0%／100.0% | 1.0000／100.0%／100.0% |
| `accelerator` | 250 | 0.9395／68.6%／76.6% | 0.9561／19.0%／94.6% | 0.6579／2.2%／2.2% | 0.9543／81.0%／82.9% | 0.9252／36.0%／86.7% | 0.9824／72.0%／95.0% | 0.9468／77.4%／80.7% | 0.9616／80.6%／82.3% | 0.9722／56.2%／95.3% | 0.6522／2.0%／2.0% | 0.9586／20.1%／22.2% | 0.9501／55.0%／96.2% | 0.9956／93.6%／33.6% |
| `masq_correlated_signal` | 236 | 0.9951／84.5%／93.1% | 0.9754／20.0%／99.9% | 0.8713／2.3%／2.2% | 0.9983／95.1%／95.4% | 0.9477／32.7%／81.9% | 0.9981／98.7%／99.8% | 0.9458／38.3%／42.5% | 0.9288／32.3%／36.1% | 0.9920／59.9%／100.0% | 0.8756／2.2%／2.2% | 0.9731／31.8%／34.5% | 0.9603／46.9%／99.1% | 0.9742／3.0%／0.0% |
| `masq_max_speedometer` | 250 | 0.9999／100.0%／100.0% | 0.9757／20.0%／100.0% | 0.9777／45.2%／42.4% | 0.9998／99.7%／99.7% | 0.9880／60.0%／100.0% | 0.9986／100.0%／100.0% | 1.0000／100.0%／100.0% | 0.9998／99.8%／99.8% | 0.9921／60.0%／100.0% | 0.9766／43.8%／41.2% | 0.9998／100.0%／100.0% | 0.9642／60.0%／100.0% | 0.9999／100.0%／95.6% |
| `masq_reverse_light_off` | 127 | 0.9979／97.3%／98.3% | 0.9742／19.7%／99.2% | 0.9869／74.6%／74.3% | 0.9984／97.0%／97.2% | 0.9834／58.4%／98.4% | 0.9952／96.1%／98.4% | 0.9977／96.1%／97.0% | 0.9989／97.0%／97.6% | 0.9914／58.9%／99.4% | 0.9883／76.7%／76.5% | 0.9997／99.8%／99.7% | 0.9629／59.5%／99.5% | 0.9999／100.0%／96.1% |
| `masq_reverse_light_on` | 250 | 0.9999／99.9%／100.0% | 0.9757／20.0%／100.0% | 0.9915／80.2%／79.8% | 0.9997／99.7%／99.8% | 0.9879／59.9%／100.0% | 0.9984／99.1%／100.0% | 1.0000／99.9%／99.9% | 0.9999／99.8%／99.8% | 0.9921／60.0%／100.0% | 0.9922／82.1%／81.7% | 0.9998／100.0%／100.0% | 0.9642／60.0%／100.0% | 1.0000／100.0%／98.0% |

## 用了哪些 run

| 組 | 種子 | run | 分數檔 sha256 |
| --- | --- | --- | --- |
| `S1+dense` | 0 | `student-dense-20261229__runs__S1+dense-M-s0` | `cb9312ca2de4` |
| `S1+dense` | 1 | `student-dense-20261229__runs__S1+dense-M-s1` | `c48994d2c503` |
| `S1+dense` | 2 | `student-dense-20261229__runs__S1+dense-M-s2` | `4bad4efb161e` |
| `S1+dense` | 3 | `student-dense-20261229__runs__S1+dense-M-s3` | `b48209af2531` |
| `S1+dense` | 4 | `student-dense-20261229__runs__S1+dense-M-s4` | `118e3cf3bae1` |
| `C` | 0 | `student-fm-guided-20261129__C1b__C-M-s0` | `694a1967f1c1` |
| `C` | 1 | `student-fm-guided-20261129__C1b__C-M-s1` | `b1bbbe59d09b` |
| `C` | 2 | `student-fm-guided-20261129__C1b__C-M-s2` | `118c2e3638e5` |
| `C` | 3 | `student-retest-20261228__runs__C-M-s3` | `c298c301f7e9` |
| `C` | 4 | `student-retest-20261228__runs__C-M-s4` | `cfa0b5fb88cc` |
| `S1` | 0 | `student-fm-guided-20261129__C1b__S1-M-s0` | `23347aa5dc63` |
| `S1` | 1 | `student-fm-guided-20261129__C1b__S1-M-s1` | `331c8a73afcb` |
| `S1` | 2 | `student-fm-guided-20261129__C1b__S1-M-s2` | `1df01d8eb1e8` |
| `S1` | 3 | `student-retest-20261228__runs__S1-M-s3` | `f1ffcc0610bd` |
| `S1` | 4 | `student-retest-20261228__runs__S1-M-s4` | `89c259d9bc1d` |
| `main-dense` | 0 | `student-rerun-20261219__seen__s-dense-s0` | `ea36f1a26020` |
| `main-dense` | 1 | `student-rerun-20261219__seen__s-dense-s1` | `a68fc22ba2a3` |
| `main-dense` | 2 | `student-rerun-20261219__seen__s-dense-s2` | `22a7c99b5934` |
| `main-dense` | 3 | `student-dense-20261229__runs__main-dense-M-s3` | `f635f5256581` |
| `main-dense` | 4 | `student-dense-20261229__runs__main-dense-M-s4` | `8554f2352960` |
| `S1+score` | 0 | `student-fm-guided-20261129__C1b__S1+score-M-s0` | `09539b286132` |
| `S1+score` | 1 | `student-fm-guided-20261129__C1b__S1+score-M-s1` | `0a99871585f3` |
| `S1+score` | 2 | `student-fm-guided-20261129__C1b__S1+score-M-s2` | `d708a8a4acec` |
| `S1+score` | 3 | `student-retest-20261228__runs__S1+score-M-s3` | `57c4e1eba1dd` |
| `S1+score` | 4 | `student-retest-20261228__runs__S1+score-M-s4` | `388895056e0b` |
| `main` | 0 | `student-fm-guided-20261129__C1b__main-M-s0` | `f4981bc5bd03` |
| `main` | 1 | `student-fm-guided-20261129__C1b__main-M-s1` | `45cd93e8c18b` |
| `main` | 2 | `student-fm-guided-20261129__C1b__main-M-s2` | `0abd99d04cf5` |
| `main` | 3 | `student-retest-20261228__runs__main-M-s3` | `8303d350fee2` |
| `main` | 4 | `student-retest-20261228__runs__main-M-s4` | `8cfd83cf03d9` |
| `S1+dense@last` | 0 | `student-dense-20261229__runs__S1+dense-M-s0@last` | `7a5c3a2ae94b` |
| `S1+dense@last` | 1 | `student-dense-20261229__runs__S1+dense-M-s1@last` | `44cbf779e630` |
| `S1+dense@last` | 2 | `student-dense-20261229__runs__S1+dense-M-s2@last` | `25fabe4d7289` |
| `S1+dense@last` | 3 | `student-dense-20261229__runs__S1+dense-M-s3@last` | `af6ad6d0917a` |
| `S1+dense@last` | 4 | `student-dense-20261229__runs__S1+dense-M-s4@last` | `bf0e9bb9802b` |
| `main-dense@last` | 0 | `student-rerun-20261219__seen__s-dense-s0@last` | `e177b78ff062` |
| `main-dense@last` | 1 | `student-rerun-20261219__seen__s-dense-s1@last` | `1d600f766723` |
| `main-dense@last` | 2 | `student-rerun-20261219__seen__s-dense-s2@last` | `eac1966bd459` |
| `main-dense@last` | 3 | `student-dense-20261229__runs__main-dense-M-s3@last` | `72fe279b60ac` |
| `main-dense@last` | 4 | `student-dense-20261229__runs__main-dense-M-s4@last` | `6556a0f2c256` |
| `C@last` | 0 | `student-fm-guided-20261129__C1b__C-M-s0@last` | `9cd8f4d433f3` |
| `C@last` | 1 | `student-fm-guided-20261129__C1b__C-M-s1@last` | `8e2e2824cd00` |
| `C@last` | 2 | `student-fm-guided-20261129__C1b__C-M-s2@last` | `2bded320d11d` |
| `C@last` | 3 | `student-retest-20261228__runs__C-M-s3@last` | `4d66b8d4d22f` |
| `C@last` | 4 | `student-retest-20261228__runs__C-M-s4@last` | `13d19541e2dc` |
| `S1@last` | 0 | `student-fm-guided-20261129__C1b__S1-M-s0@last` | `23347aa5dc63` |
| `S1@last` | 1 | `student-fm-guided-20261129__C1b__S1-M-s1@last` | `331c8a73afcb` |
| `S1@last` | 2 | `student-fm-guided-20261129__C1b__S1-M-s2@last` | `86c5da6ea91e` |
| `S1@last` | 3 | `student-retest-20261228__runs__S1-M-s3@last` | `f1ffcc0610bd` |
| `S1@last` | 4 | `student-retest-20261228__runs__S1-M-s4@last` | `b47c3608eb36` |
| `T-S1+dense` | 0 | `student-final-20261231__runs__T-S1+dense-M-s0` | `1e27c218294d` |
| `T-S1+dense` | 1 | `student-final-20261231__runs__T-S1+dense-M-s1` | `b8312d29a93f` |
| `T-S1+dense` | 2 | `student-final-20261231__runs__T-S1+dense-M-s2` | `8b31a9af6038` |
| `T-S1+dense` | 3 | `student-final-20261231__runs__T-S1+dense-M-s3` | `951a58abe175` |
| `T-S1+dense` | 4 | `student-final-20261231__runs__T-S1+dense-M-s4` | `75e91783ce94` |
| `tables-S1+score` | 0 | `student-retest-20261228__runs__tables-S1+score-M-s0` | `b4a000a1bdf5` |
| `tables-S1+score` | 1 | `student-retest-20261228__runs__tables-S1+score-M-s1` | `589a0957f80f` |
| `tables-S1+score` | 2 | `student-retest-20261228__runs__tables-S1+score-M-s2` | `85648652976b` |
| `tables-S1+score` | 3 | `student-retest-20261228__runs__tables-S1+score-M-s3` | `483339f1ba24` |
| `tables-S1+score` | 4 | `student-retest-20261228__runs__tables-S1+score-M-s4` | `ae4a4a8bc71e` |
| `two-tables` | 沒有種子 | `two-tables` | `e9d45565806d` |
