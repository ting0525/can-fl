---
id: TASK-efjhv
title: 7.11 通知同學刪除主機二的節點
status: planned
priority: medium
type: chore
effort: xs
epic: EPIC-9zrde
plan: null
depends_on:
- TASK-rzzkj
blocks: []
related: []
assignee: 使用者
tags:
- user
- k8s
position: ai
created: 2026-11-04
updated: 2026-11-04
---

# 7.11 通知同學刪除主機二的節點

## Description

主機二退出 140.114.77.72 的叢集後，同學那邊會留下一個 NotReady 的節點 wmnet-rtx-4060ti。

## Acceptance Criteria

- [ ] 同學執行 kubectl delete node wmnet-rtx-4060ti
