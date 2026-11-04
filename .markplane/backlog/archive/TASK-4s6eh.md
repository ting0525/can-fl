---
id: TASK-4s6eh
title: 2.1 修驗證集洩漏並重跑 E0
status: planned
priority: high
type: bug
effort: medium
epic: EPIC-c2yty
plan: null
depends_on: []
blocks:
- TASK-xtmdp
- TASK-nccq7
related: []
assignee: null
tags:
- poc
- fix
- m1
position: a1
created: 2026-11-03
updated: 2026-11-04
---

# 2.1 修驗證集洩漏並重跑 E0

## Description

合併自 2.1、10.2。

**原 2.1 修 S11 驗證集洩漏**：S12 的驗證集（teacher/adapt.py 的 val_split，GroupKFold 第一折）就是 distill/pack.py 的 oof_logits 第 1 組，替其他窗口打分的老師看過驗證標籤，影響挑輪數和 T、λ。測試集沒有混進訓練。

**原 10.2 E0 修正重跑 S11、S12、S12b**：修掉驗證集洩漏後，看數字變多少。S12 共 187 次訓練。

## Acceptance Criteria

- [ ] 先拿出驗證組，再做交叉擬合
- [ ] 新增測試：驗證窗口不進老師訓練
- [ ] 不覆蓋舊的 outputs/ 和 knowledge/
- [ ] 結果放新資料夾，舊結果留著
- [ ] 產出修正前後對照表
- [ ] 紀錄、canfl.demo、簡報和報告的數字都更新，並告訴使用者線上版沒有跟著更新

## References

- `src/canfl/distill/pack.py`
- `src/canfl/teacher/adapt.py`
- `docs/steps/S12-distill.md`
- `docs/experiments.md`
