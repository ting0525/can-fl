---
id: TASK-2b2cq
title: 10.7 E5 集中式確認（含種子 1、2 的特徵）
status: planned
priority: medium
type: research
effort: medium
epic: EPIC-uf943
plan: null
depends_on:
- TASK-y9rhq
blocks:
- TASK-46hbi
related: []
assignee: null
tags:
- poc
- experiment
- gpu
- rq2
- m6
position: aY
created: 2026-11-03
updated: 2026-11-04
---

# 10.7 E5 集中式確認（含種子 1、2 的特徵）

## Description

合併自 10.7、2.4。

**原 10.7 E5 集中式確認（279 次）**：前 3 組合 × 5 條件 × 3 種子 × 3 資料集（135），加零日攻擊（144）。這裡才第一次用測試集。

**原 2.4 種子 1、2 的特徵與知識包**：E2 選出的老師才要做，不用每個老師都做。Car-Hacking 每個種子抽特徵約 7 分鐘。

## Acceptance Criteria

- [ ] 產出集中式結果表，含平均和標準差
- [ ] 選出最終組合，套用三條底線
- [ ] 記下總共試過幾種
- [ ] 每個資料集選定老師的 3 個種子都齊備
- [ ] 顯存峰值控制在約 10 GB 內（D19）
- [ ] 放新資料夾，不覆蓋舊檔

## References

- `docs/experiments.md`
