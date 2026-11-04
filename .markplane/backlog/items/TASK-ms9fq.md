---
id: TASK-ms9fq
title: 2.4 單機聯邦模擬
status: planned
priority: high
type: feature
effort: small
epic: EPIC-rzx2t
plan: null
depends_on:
- TASK-jbrht
blocks: []
related: []
assignee: null
tags: []
position: a3
created: 2026-11-04
updated: 2026-11-04
---

# 2.4 單機聯邦模擬

## Description

不走網路，10 台車在同一個程式裡輪流呼叫 `train_local`，再用 `aggregate` 合併（FedAvg）。RQ2（Part 3）直接用這個跑；Part 4 的平台版要跑出跟這個一樣的結果。

## Acceptance Criteria

- [ ] `aggregate`：依各車持有的樣本數加權平均（D25），只用 numpy，有測試
- [ ] 模擬迴圈：10 台車、多輪，可以給知識包，同一個種子結果一樣
- [ ] Car-Hacking IID 100%：聯邦和集中式的 F1 差 ≤ 2 個百分點
- [ ] 加蒸餾（2.2 的知識包）、Non-IID、本地 10% 都跑得動

## References

- `docs/interfaces.md` 第 4 節
