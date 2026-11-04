---
id: TASK-9c6fd
title: 10.3 E1、E2 資料集基準與老師篩選
status: planned
priority: high
type: research
effort: medium
epic: EPIC-uf943
plan: null
depends_on:
- TASK-8cu7x
- TASK-qmjcj
- TASK-bjsi4
- TASK-xtmdp
blocks:
- TASK-y9rhq
related: []
assignee: null
tags:
- poc
- experiment
- rq2
- m4
position: aD
created: 2026-11-03
updated: 2026-11-04
---

# 10.3 E1、E2 資料集基準與老師篩選

## Description

合併自 10.3、10.4。

**原 10.3 E1 資料集基準（6 組）**：ROAD 訊息數、ROAD 訊號值、can-train-and-test（有做才算）× 高斯、LSTM。

**原 10.4 E2 老師篩選（9 組）**：MOMENT T2、MOMENT-small、Chronos-2 × 3 種資料和輸入組合。

## Acceptance Criteria

- [ ] 回答：只看訊息數是否真的抓不到偽裝攻擊
- [ ] 回答：這個資料集夠不夠難
- [ ] 只看驗證集
- [ ] 每個資料集選出一個老師
- [ ] 顯存峰值控制在約 10 GB 內（D19）

## References

- `docs/experiments.md`
