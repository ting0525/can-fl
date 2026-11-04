---
id: TASK-8cu7x
title: 1.4 ROAD 切分與種子 1、2
status: planned
priority: medium
type: feature
effort: medium
epic: EPIC-p4bcq
plan: null
depends_on:
- TASK-x2f98
blocks:
- TASK-9c6fd
related: []
assignee: null
tags:
- poc
- data
- rq2
- m3
position: a6
created: 2026-11-03
updated: 2026-11-04
---

# 1.4 ROAD 切分與種子 1、2

## Description

合併自 1.4、1.5。

**原 1.4 ROAD 切分（種子 0）**：切成公開、本地、測試，分給 5 台車，跟 Car-Hacking 同一套規則（D18）。

**原 1.5 種子 1、2 的切分**：確認階段要 3 個種子。目前所有數字都只有種子 0。

## Acceptance Criteria

- [ ] 20/60/20 按時間塊切，不隨機抽窗口
- [ ] 5 台車的 IID、Non-IID，本地資料 100%、10%、1%
- [ ] 附切分統計，偽裝攻擊的窗口數要列出來
- [ ] Car-Hacking 和 ROAD 各多兩份切分
- [ ] 附切分統計
- [ ] 不覆蓋種子 0 的檔案

## References

- `docs/steps/S05-split.md`
