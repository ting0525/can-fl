---
id: TASK-zhk6y
title: 4.2 模型倉庫與協調器
status: backlog
priority: high
type: feature
effort: large
epic: EPIC-7etga
plan: null
depends_on:
- TASK-bct3u
blocks:
- TASK-mrqj6
related: []
assignee: null
tags: []
position: a1
created: 2026-11-04
updated: 2026-11-04
---

# 4.2 模型倉庫與協調器

## Description

論文核心。先定平台 API（`docs/interfaces.md` 第 5 節）。指令設計成「狀態」不是「事件」：斷線回來的車讀最新狀態就能跟上。原本的「模型倉庫」併進這張。

## Acceptance Criteria

- [ ] 定好平台 API：心跳回傳狀態、下載模型和知識包、上傳更新、警報
- [ ] 模型倉庫：存模型、知識包、各車的更新，帶版本號和檢查碼；不會讀到寫一半的檔
- [ ] 輪次、截止時間、在線判斷、部分聚合；有開版本檢查時只收本輪的更新，重複上傳只收第一筆
- [ ] 版本檢查能用設定關掉；支援等全部到齊模式（五組實驗設定，D25）
- [ ] 截止時一筆更新都沒有：版本不變，直接開下一輪
- [ ] 用假車程式跑完多輪；有測試

## References

- `docs/interfaces.md` 第 5 節
