---
id: TASK-s27cq
title: 2.5 偵測與換模型
status: cancelled
priority: medium
type: feature
effort: medium
epic: EPIC-7etga
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags: []
position: a1
created: 2026-11-04
updated: 2026-11-04
---

# 2.5 偵測與換模型

> 2026-11-04 併入 4.2 車端代理與偵測。

## Description

車端的偵測迴圈。RQ3 要量的東西在這裡產生。

## Acceptance Criteria

- [ ] 依時間戳重播本地資料（虛擬 CAN 或直接讀檔），原始資料不出車
- [ ] 邊收邊判斷，呼叫 detect
- [ ] 背景載入新模型後一次切換，記錄漏掉幾個窗口
- [ ] 有測試

## References

- `docs/proposal.md`
- `docs/interfaces.md`（1.3 完成後）
