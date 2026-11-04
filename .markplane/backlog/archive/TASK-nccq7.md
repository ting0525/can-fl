---
id: TASK-nccq7
title: 4.2 S13 Flower：單車到 5 台車，接上實驗工具
status: planned
priority: medium
type: feature
effort: large
epic: EPIC-7kymf
plan: null
depends_on:
- TASK-qmjcj
- TASK-5ctp3
- TASK-4s6eh
- TASK-bjsi4
blocks:
- TASK-46hbi
related: []
assignee: null
tags:
- poc
- fl
- gpu
- m5
position: a0
created: 2026-11-03
updated: 2026-11-04
---

# 4.2 S13 Flower：單車到 5 台車，接上實驗工具

## Description

合併自 4.2、4.3、4.4。

**原 4.2 S13 單車：1 台車、1 輪、30 個 epoch**：把集中式訓練包成多進程的聯邦學習，先確認數字跟集中式一致，再加車。用修正後 S12 的數字當標準。

**原 4.3 S13 多車：1 台車多輪，再到 5 台車**：Adam 每輪會重設，多輪不會跟集中式完全一樣，比對時要考慮。

**原 4.4 聯邦實驗接上實驗工具**：方法、資料條件、種子都由設定決定，E6 才能一行設定一組。

## Acceptance Criteria

- [ ] Flower 伺服器和客戶端可以跑完 1 輪
- [ ] 數字跟集中式對得上
- [ ] 定好每輪本地 epoch 數和總輪數
- [ ] 5 台車穩定跑完
- [ ] 記下每次要多久，用來估 E6
- [ ] 只用本地、FedAvg、FedAvg＋蒸餾都能用設定切換
- [ ] 結果寫進同一張結果表

## References

- `docs/poc-plan.md`
- `docs/experiments.md`
