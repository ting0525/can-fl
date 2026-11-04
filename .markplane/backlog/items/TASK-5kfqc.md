---
id: TASK-5kfqc
title: 6.3 RQ3 車端
status: backlog
priority: medium
type: research
effort: medium
epic: EPIC-mbbyf
plan: null
depends_on:
- TASK-ndrem
blocks: []
related: []
assignee: null
tags: []
position: a2
created: 2026-11-04
updated: 2026-11-04
---

# 6.3 RQ3 車端

## Description

有樹莓派就用，沒有就在容器裡限制 CPU（單核、降頻）模擬。

## Acceptance Criteria

- [ ] 推論 p50／p99，目標 p99 ≤ 10 ms（從一格結束算到判斷完成，前處理、推論、排隊都算，D26）；記憶體
- [ ] 限制 CPU 的結果標明是模擬，不是樹莓派實測
- [ ] 背景訓練對偵測延遲的影響
- [ ] 換模型漏掉的窗口數，目標 0
- [ ] 攻擊開始到第一次警報的時間
- [ ] 產出 RQ3 結果表

## References

- `docs/proposal.md`
- `docs/interfaces.md`（1.3 完成後）
