---
id: TASK-jbrht
title: 3.4 學生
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
position: aB
created: 2026-11-04
updated: 2026-11-04
---

# 3.4 學生

## Description

學生固定用 64 格的 LSTM（24,450 參數）。沿用 canfl.student 和 canfl.distill.train。

## Acceptance Criteria

- [ ] 照介面包好 train_local 和 detect，不依賴 Flower 和網路
- [ ] 支援軟標籤蒸餾（本地用交叉熵，公開窗口用 λ·T²·KL）
- [ ] 驗證集不跟老師的交叉擬合重疊
- [ ] Car-Hacking 100% 資料重現 F1 約 0.998
- [ ] 有測試

## References

- `docs/proposal.md`
- `docs/interfaces.md`（1.3 完成後）
