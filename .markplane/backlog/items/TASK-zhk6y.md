---
id: TASK-zhk6y
title: 2.3 協調器
status: backlog
priority: high
type: feature
effort: large
epic: EPIC-7etga
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags: []
position: a5
created: 2026-11-04
updated: 2026-11-04
---

# 2.3 協調器

## Description

論文核心。指令設計成「狀態」不是「事件」：斷線回來的車讀最新狀態就能跟上。

## Acceptance Criteria

- [ ] 輪次、截止時間、心跳、上下線判斷、版本檢查、部分聚合
- [ ] 截止時間到就用已收到的更新聚合；舊版本的更新會被丟棄
- [ ] 用假車程式跑完一輪
- [ ] 有測試

## References

- `docs/proposal.md`
- `docs/interfaces.md`（1.3 完成後）
