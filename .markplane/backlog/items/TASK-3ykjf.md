---
id: TASK-3ykjf
title: 4.5 平台的指標和紀錄
status: backlog
priority: high
type: feature
effort: medium
epic: EPIC-7etga
plan: null
depends_on:
- TASK-4hshz
blocks: []
related: []
assignee: null
tags: []
position: a4
created: 2026-11-04
updated: 2026-11-04
---

# 4.5 平台的指標和紀錄

## Description

RQ1、RQ3 的指標（定義見 `docs/proposal.md` 3.1），紀錄格式照 `docs/interfaces.md` 第 7 節。

## Acceptance Criteria

- [ ] 協調器和車端代理照紀錄格式寫事件
- [ ] RQ1：達到目標 F1 的時間和輪數、斷線的車回來追上最新模型的時間、車隊平均 F1（每個版本用 2.1 評估一次）
- [ ] RQ3：推論 p50／p99（存延遲直方圖才合併得準）、記憶體、換模型漏掉的窗口、攻擊開始到第一次警報的時間
- [ ] 用假紀錄就能產生結果表；失敗的實驗也記
- [ ] 有測試

## References

- `docs/proposal.md` 3.1
- `docs/interfaces.md` 第 7 節
