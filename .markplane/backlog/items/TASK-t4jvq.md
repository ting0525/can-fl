---
id: TASK-t4jvq
title: 3.1 Car-Hacking 資料
status: backlog
priority: high
type: feature
effort: medium
epic: EPIC-rzx2t
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags: []
position: a8
created: 2026-11-04
updated: 2026-11-04
---

# 3.1 Car-Hacking 資料

## Description

沿用 canfl.data 的前處理（10 ms × 29 通道）和切分規則（60 秒一塊、公開／本地／測試 20/60/20，D18）。

## Acceptance Criteria

- [ ] 輸出成介面格式的窗口檔和切分檔
- [ ] 切 5 台和 10 台車：IID、Non-IID，本地資料 100%、10%、1%
- [ ] 3 個種子
- [ ] 原始資料不進 git

## References

- `docs/proposal.md`
- `docs/interfaces.md`（1.3 完成後）
