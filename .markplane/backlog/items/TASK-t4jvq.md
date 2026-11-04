---
id: TASK-t4jvq
title: 1.1 Car-Hacking 資料
status: planned
priority: high
type: feature
effort: medium
epic: EPIC-57qa4
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags: []
position: a0
created: 2026-11-04
updated: 2026-11-04
---

# 1.1 Car-Hacking 資料

## Description

沿用 `canfl.data` 的前處理（10 ms × 29 通道）和切分規則（60 秒一塊，D18）。檔案格式照 `docs/interfaces.md` 第 1 節，做這張時一起定稿。D30：Car-Hacking 是 RQ1 主力和文獻對照；車端沒有攻擊標籤。

## Acceptance Criteria

- [ ] 依 Verma 2024 截掉每段攻擊後面的空白
- [ ] 切分加驗證組：公開／驗證／本地／測試＝15／5／60／20，老師完全不用驗證組
- [ ] 切 10 台車：車上只放正常流量，攻擊只放公開資料和測試（D31）；IID；Non-IID＝正常流量依時間切 10 段；本地資料 100%、10%、1%
- [ ] 匯出：每台車的窗口檔、驗證和測試檔、重播檔（含 payload）、輸入標準化參數（建初始模型用）
- [ ] 3 個種子
- [ ] 測試：各份資料不重疊、1% ⊂ 10% ⊂ 100%
- [ ] 原始資料不進 git

## References

- `docs/proposal.md` 第 7 節
- `docs/interfaces.md` 第 1 節
- `docs/decisions.md` D30
