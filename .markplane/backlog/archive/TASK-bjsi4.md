---
id: TASK-bjsi4
title: 10.1 實驗工具：設定檔和結果表
status: planned
priority: high
type: feature
effort: medium
epic: EPIC-uf943
plan: null
depends_on: []
blocks:
- TASK-9c6fd
- TASK-nccq7
related: []
assignee: null
tags:
- poc
- module
- m2
position: aB
created: 2026-11-03
updated: 2026-11-04
---

# 10.1 實驗工具：設定檔和結果表

## Description

一份設定跑一組，結果存成一列。模組做好後，多一組實驗只是多一行設定。

## Acceptance Criteria

- [ ] 結果列包含設定、種子、指標、程式版本
- [ ] 失敗的實驗也記錄
- [ ] 中斷後能接著跑
- [ ] 新結果不覆蓋舊檔

## References

- `docs/experiments.md`
- `src/canfl/results.py`
