# 平台跟單機模擬比（4.4）

**過**

| 輪 | 逐位元一樣 | 不一樣的陣列 | 最大的差 |
|---:|---|---:|---:|
| 1 | 是 | 0 | 0.00e+00 |
| 2 | 是 | 0 | 0.00e+00 |
| 3 | 是 | 0 | 0.00e+00 |
| 4 | 是 | 0 | 0.00e+00 |

```json
{
  "cpu": "Intel(R) Core(TM) i5-14400",
  "python": "3.11.17",
  "torch": "2.11.0+cu128",
  "numpy": "1.26.4",
  "commit": "f05c00b5238382082ce7ed5cc4cd38ebe15e832d",
  "rounds_warm_share": [
    4,
    2,
    0.05
  ],
  "seed": 0,
  "simulation_s": 320,
  "platform_s": 109,
  "peak_mib": {
    "server": 108,
    "car1_road_A": 2140,
    "car2_road_B": 2438,
    "car3_bench_exercise": 2003,
    "car4_bench_driving": 2212,
    "car5_bench_other": 2090
  },
  "seconds_per_step": {
    "car1_road_A": {
      "fill": 0.394,
      "pack": 0.767
    },
    "car2_road_B": {
      "fill": 0.381,
      "pack": 0.748
    },
    "car3_bench_exercise": {
      "fill": 0.396,
      "pack": 0.774
    },
    "car4_bench_driving": {
      "fill": 0.372,
      "pack": 0.728
    },
    "car5_bench_other": {
      "fill": 0.402,
      "pack": 0.77
    }
  }
}
```
