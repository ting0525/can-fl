---
id: TASK-ny69k
title: 5.2 車隊部署
status: backlog
priority: high
type: feature
effort: medium
epic: EPIC-7bebv
plan: null
depends_on:
- TASK-g2x3w
blocks:
- TASK-9284j
related: []
assignee: null
tags: []
position: a2
created: 2026-11-04
updated: 2026-11-06
---

# 5.2 車隊部署

## Description

照部署設定（介面 6）在主機二開 N 台車，Pod 只用 CPU。

## Acceptance Criteria

- [ ] 用空容器開 10 台
- [ ] 三級算力：4 台 1 CPU、3 台 0.5、3 台 0.25（D26）
- [ ] 每台的資料和設定分開
- [ ] 可以加減車
- [ ] 先測主機二連不連得到主機一 WSL 裡的協調器；連不到就把協調器放主機二

## References

- `docs/proposal.md`
- `docs/interfaces.md`（參考初稿，用到時在各小項定稿）
