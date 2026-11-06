---
id: TASK-9284j
title: 5.3 故障注入
status: backlog
priority: high
type: feature
effort: medium
epic: EPIC-7bebv
plan: null
depends_on:
- TASK-ny69k
blocks: []
related: []
assignee: null
tags: []
position: a3
created: 2026-11-04
updated: 2026-11-06
---

# 5.3 故障注入

## Description

製造 RQ1 要的情境，參數照 `docs/proposal.md` 3.2（D26）。

## Acceptance Criteria

- [ ] 斷線、晚到、中途加入、限 CPU、限速（tc）
- [ ] 用設定檔描述情境，做出 S0–S9（proposal 3.2，D26）；所有組別用同一份按秒排的排程，「離線 k 輪」＝k × 截止時間（D31）
- [ ] 同一個種子結果可重現

## References

- `docs/proposal.md`
- `docs/interfaces.md`（參考初稿，用到時在各小項定稿）
