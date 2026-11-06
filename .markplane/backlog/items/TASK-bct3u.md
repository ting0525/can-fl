---
id: TASK-bct3u
title: 4.1 傳輸層（HTTP 版）
status: backlog
priority: high
type: feature
effort: small
epic: EPIC-7etga
plan: null
depends_on: []
blocks:
- TASK-zhk6y
related: []
assignee: null
tags: []
position: a0
created: 2026-11-04
updated: 2026-11-06
---

# 4.1 傳輸層（HTTP 版）

## Description

控制訊息（輪次狀態、心跳、警報）統一走這一層；模型和知識包這種大檔案走 HTTP 下載。之後換 IoTtalk（4.6）只要多做一個版本。

## Acceptance Criteria

- [ ] 協調器和代理都透過同一個介面收發控制訊息
- [ ] HTTP 實作
- [ ] 附一個記憶體版的假傳輸給測試用
- [ ] 有測試

## References

- `docs/proposal.md`
- `docs/interfaces.md`（參考初稿，用到時在各小項定稿）
