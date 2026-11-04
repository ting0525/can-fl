---
id: TASK-7a7fg
title: 3.3 老師知識包
status: backlog
priority: high
type: feature
effort: medium
epic: EPIC-rzx2t
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags:
- gpu
position: aA
created: 2026-11-04
updated: 2026-11-04
---

# 3.3 老師知識包

## Description

老師固定用 T2（MOMENT 本體不動＋每個通道共用分類頭，D23）。POC 有一個洩漏要在這裡避開：teacher/adapt.py 的 val_split 就是 distill/pack.py 的 oof_logits 第 1 組，替其他窗口打分的老師看過驗證標籤。

## Acceptance Criteria

- [ ] 先拿出驗證組，再做交叉擬合產生軟標籤
- [ ] 輸出介面格式的知識包，帶版本和來源（資料集、老師、輸入、種子、檢查碼）
- [ ] Car-Hacking 版先做；ROAD 版等 3.2
- [ ] 主機一顯存峰值控制在約 10 GB 內（D19）
- [ ] 不覆蓋舊的 knowledge/、features/

## References

- `docs/proposal.md`
- `docs/interfaces.md`（1.3 完成後）
