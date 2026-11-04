---
id: TASK-kzjty
title: 0.6 規劃儀表板
status: done
priority: medium
type: feature
effort: small
epic: EPIC-5c793
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags:
- rules
position: aj
created: 2026-11-04
updated: 2026-11-04
---

# 0.6 規劃儀表板

## Description

從 Markplane 的任務檔產生一頁本機網頁：等使用者處理的事、POC 先後順序、只畫 POC 的依賴圖、實驗矩陣、12 個區塊的進度。執行 `python scripts/plan_dashboard.py --open`。

## Acceptance Criteria

- [x] 四項內容都有，狀態用圖示加文字，不只靠顏色
- [x] 淺色、深色模式都檢查過
- [x] 滑過步驟會標出上下游

## References

- `scripts/plan_dashboard.py`
