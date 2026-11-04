---
id: TASK-xtmdp
title: 2.2 老師模組化與知識包版本
status: planned
priority: high
type: enhancement
effort: medium
epic: EPIC-c2yty
plan: null
depends_on:
- TASK-4s6eh
blocks:
- TASK-eiech
- TASK-9c6fd
related: []
assignee: null
tags:
- poc
- module
- m2
position: a4
created: 2026-11-03
updated: 2026-11-04
---

# 2.2 老師模組化與知識包版本

## Description

合併自 2.2、2.3。

**原 2.2 老師模組化：統一介面**：用名稱選老師和輸入，才能一直換著實驗。高斯對照、MOMENT T2、MOMENT-small、Chronos-2 都走同一個介面。

**原 2.3 知識包帶版本和來源**：區塊 2 交給區塊 3 的串接點。之後模型倉庫也要靠版本號。

## Acceptance Criteria

- [ ] 用設定選老師和輸入，回傳分數和特徵
- [ ] Car-Hacking 上重現 T2：F1 0.993、沒看過 gear 99.0%、RPM 96.7%
- [ ] 有測試
- [ ] 記下資料集、老師、輸入、種子、程式版本、檢查碼
- [ ] 學生讀取時會檢查
- [ ] 記下大小

## References

- `src/canfl/teacher/heads.py`
- `src/canfl/teacher/probe.py`
- `src/canfl/distill/pack.py`
