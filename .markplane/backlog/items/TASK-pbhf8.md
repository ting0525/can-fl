---
id: TASK-pbhf8
title: 1.2 指標與實驗情境
status: planned
priority: medium
type: research
effort: small
epic: EPIC-93dtb
plan: null
depends_on:
- TASK-5mfgi
blocks: []
related: []
assignee: null
tags: []
position: a0
created: 2026-11-04
updated: 2026-11-04
---

# 1.2 指標與實驗情境

## Description

把要量的東西和情境參數定清楚，4.3、4.4 和第 5 大項都照這份做。

## Acceptance Criteria

- [ ] 指標定義：F1、誤報率、收斂輪數、達到目標 F1 的時間、斷線的車回來後追上最新模型的時間、車隊每台車在用模型的平均 F1、推論 p50／p99、記憶體、換模型漏掉的窗口數、攻擊開始到第一次警報的時間
- [ ] 斷線情境參數：斷線率 0–50%、離線 1–5 輪、晚到、中途加入、限 CPU
- [ ] 每個設定 3 個種子
- [ ] 使用者確認

## References

- `docs/proposal.md`
- `docs/interfaces.md`（1.3 完成後）
