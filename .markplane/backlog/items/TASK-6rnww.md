---
id: TASK-6rnww
title: 4.6 IoTtalk（擱置，最後才接）
status: draft
priority: low
type: chore
effort: small
epic: EPIC-7etga
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags:
- parked
position: a5
created: 2026-11-04
updated: 2026-11-04
---

# 4.6 IoTtalk（擱置，最後才接）

## Description

合併自 6.1–6.3。實驗室共用的 IoTtalk 伺服器（140.114.77.93:9999）。只要照 4.1 的介面多做一個 IoTtalk 版的傳輸層，其他模組不用改。IoTtalk 每個功能只留最新一筆，多台車寫同一個功能時可能互相蓋掉，要先測。帳號密碼不寫進文件。

## Acceptance Criteria

- [ ] 向管理者要權限，註冊 device model
- [ ] 10 台假車同時送心跳，記下收到比例、延遲、會不會互相蓋掉；測完刪掉測試裝置
- [ ] 照 4.1 的介面做 IoTtalk 版傳輸層，一輪完整流程跑通，其他模組不用改

## References

- `docs/proposal.md`
