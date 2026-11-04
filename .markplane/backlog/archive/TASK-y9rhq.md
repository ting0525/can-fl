---
id: TASK-y9rhq
title: 10.5 E3、E4 學生與傳知識篩選
status: planned
priority: medium
type: research
effort: medium
epic: EPIC-uf943
plan: null
depends_on:
- TASK-9c6fd
- TASK-eiech
blocks:
- TASK-2b2cq
related: []
assignee: null
tags:
- poc
- experiment
- gpu
- m4
position: aW
created: 2026-11-03
updated: 2026-11-04
---

# 10.5 E3、E4 學生與傳知識篩選

## Description

合併自 10.5、10.6。

**原 10.5 E3 學生篩選（72 次）**：4 架構 × 3 窗口 × 2 條件 × 3 資料集，不蒸餾。

**原 10.6 E4 傳知識篩選（372 次）**：前 2 名學生 × 2 條件 × 3 資料集 × 31 組超參數。

## Acceptance Criteria

- [ ] 選出前 2 名
- [ ] 先套 10 ms 底線
- [ ] 只看驗證集
- [ ] 選出前 3 組合
- [ ] 回答：老師比真實標籤多帶來什麼

## References

- `docs/experiments.md`
