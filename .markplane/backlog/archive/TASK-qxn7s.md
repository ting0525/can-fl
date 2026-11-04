---
id: TASK-qxn7s
title: 10.9 一個指令重跑、對照成功標準（S15、S16）
status: planned
priority: medium
type: feature
effort: medium
epic: EPIC-uf943
plan: null
depends_on:
- TASK-46hbi
blocks: []
related: []
assignee: null
tags:
- poc
- module
- m7
position: aZ
created: 2026-11-03
updated: 2026-11-04
---

# 10.9 一個指令重跑、對照成功標準（S15、S16）

## Description

合併自 10.9、10.10。

**原 10.9 S15 一個指令重跑**：從原始資料重跑到結果表。可以用 DVC，也可以用簡單的腳本，先試 dvc repro --dry，依賴列得清楚才用。

**原 10.10 S16 POC 結果對照成功標準**：寫一頁 POC 結果，逐條對照。IoTtalk 那條已移出 POC。

## Acceptance Criteria

- [ ] 全新環境（新資料夾、新 .venv）重跑成功
- [ ] 數字跟結果表一致
- [ ] 逐條對照成功標準
- [ ] 決定要不要進第二階段

## References

- `docs/experiments.md`
- `docs/poc-plan.md`
