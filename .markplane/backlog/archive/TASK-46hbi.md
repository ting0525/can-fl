---
id: TASK-46hbi
title: 10.8 E6 聯邦主實驗（81 次，S14）
status: planned
priority: high
type: research
effort: medium
epic: EPIC-uf943
plan: null
depends_on:
- TASK-2b2cq
- TASK-nccq7
blocks:
- TASK-qxn7s
related: []
assignee: null
tags:
- poc
- experiment
- gpu
- fl
- rq2
- m6
position: a3
created: 2026-11-03
updated: 2026-11-04
---

# 10.8 E6 聯邦主實驗（81 次，S14）

## Description

3 種方法（只用本地、FedAvg、FedAvg＋蒸餾）× 4 種資料條件（IID、Non-IID、Non-IID 10%、Non-IID 1%）× 3 個種子 × 2 個資料集（72），加 4 車情境（9）。

## Acceptance Criteria

- [ ] 種子 1、2 的資料都齊備
- [ ] 全部跑完
- [ ] 指標包含 F1、誤報、沒看過的攻擊，並對照簡單統計基線
- [ ] 產出 POC 主要結果表

## References

- `docs/experiments.md`
