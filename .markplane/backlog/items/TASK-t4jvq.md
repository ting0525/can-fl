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
updated: 2026-11-06
---

# 1.1 Car-Hacking 資料

## Description

把 Car-Hacking 讀成報文序列（D32）：每條報文的時間戳、CAN ID、DLC、8 個位元組、是不是注入的。這是平台的統一資料轉換模組，1.2 的 ROAD 也轉成同一種格式。不再用 POC 的 10 ms × 29 通道。切分規則照舊（60 秒一塊，D18）。檔案格式寫回 `docs/interfaces.md` 第 1 節，做這張時一起定稿。D30：Car-Hacking 是 RQ1 主力和文獻對照；車上只有正常流量（D31）。

## Acceptance Criteria

- [ ] 依 Verma 2024 截掉每段攻擊後面的空白
- [ ] 讀成報文序列（`ts`、`can_id`、`dlc`、`data` [N, 8]、`injected`），順便算每條報文跟同一個 ID 上一次的間隔
- [ ] 切分加驗證組：公開／驗證／本地／測試＝15／5／60／20，老師完全不用驗證組
- [ ] 切 10 台車：車上只放正常報文，攻擊只放公開資料和測試（D31）；IID；Non-IID＝正常流量依時間切 10 段；本地資料 100%、10%、1%
- [ ] 匯出：每台車的報文檔、公開／驗證／測試的報文檔、重播檔（含 payload）；窗口在讀的時候才切，匯出檔不綁窗口長度
- [ ] 3 個種子
- [ ] 測試：各份資料不重疊、1% ⊂ 10% ⊂ 100%、驗證和測試沒有共用的塊、車上沒有注入的報文
- [ ] 原始資料不進 git

## References

- `docs/implementation-plan.md` 1.1
- `docs/proposal.md` 第 7 節
- `docs/interfaces.md` 第 1 節
- `docs/decisions.md` D30、D31、D32
