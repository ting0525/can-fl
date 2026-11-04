---
id: TASK-9tut3
title: 0.1 協作規則與工具（A7）
status: planned
priority: high
type: chore
effort: medium
epic: EPIC-5c793
plan: null
depends_on: []
blocks:
- TASK-jcxqv
related: []
assignee: null
tags:
- poc
- rules
- m1
position: a0
created: 2026-11-03
updated: 2026-11-04
---

# 0.1 協作規則與工具（A7）

## Description

合併自 0.1、0.2、0.3。

**原 0.1 跟 Codex 的協作規則（A7）**：Claude 和 Codex 會同時動 repo 和主機一，要避免兩邊做同一步或搶 GPU。

**原 0.2 Claude 和 Codex 接上 Markplane**：目前只測過 MCP 有回應，還沒實際接進 Claude Code 和 Codex。文件沒列 Codex 的寫法，要實測。

**原 0.3 決策和進度來源更新（D25 起）**：docs/decisions.md 和 docs/poc-plan.md 停在 10/23，要跟上這次的規劃。

## Acceptance Criteria

- [ ] 開工前認領任務的規則寫進 AGENTS.md
- [ ] 新增 CLAUDE.md，內容指向 AGENTS.md
- [ ] AGENTS.md 的現況一節改成指向 Markplane，不再自己維護一份
- [ ] scripts/host1_job.sh 新增 list，列出主機一正在跑的工作
- [ ] 使用者決定分工後，任務標上負責人
- [ ] Claude Code 看得到 Markplane 的 MCP 工具
- [ ] Codex 能查任務；接不上就改用指令列，並寫進規則
- [ ] 兩邊各實際更新過一個任務的狀態
- [ ] 完整計畫下，依賴圖還看得清楚；看不清楚就記下改善做法
- [ ] 決策紀錄補上：12 個區塊、IoTtalk 移到最後、ROAD 不等教授先做、實驗矩陣、主機二退出同學的叢集
- [ ] poc-plan.md 標成歷史紀錄，進度改看 Markplane
- [ ] 論文文件的 README 更新

## References

- `AGENTS.md`
- `scripts/host1_job.sh`
- `docs/blocks.md`
- `docs/decisions.md`
- `docs/poc-plan.md`
