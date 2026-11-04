---
id: TASK-5kfqc
title: 5.4 RQ3 車端
status: backlog
priority: medium
type: research
effort: medium
epic: EPIC-mbbyf
plan: null
depends_on:
- TASK-bacif
blocks: []
related: []
assignee: null
tags: []
position: a2
created: 2026-11-04
updated: 2026-11-04
---

# 5.4 RQ3 車端

## Description

有樹莓派就用，沒有就在容器裡限制 CPU（單核、降頻）模擬。

## Acceptance Criteria

- [ ] 推論 p50／p99，目標 p99 ≤ 10 ms；記憶體
- [ ] 背景訓練對偵測延遲的影響
- [ ] 換模型漏掉的窗口數，目標 0
- [ ] 攻擊開始到第一次警報的時間
- [ ] 產出 RQ3 結果表

## References

- `docs/proposal.md`
- `docs/interfaces.md`（1.3 完成後）
