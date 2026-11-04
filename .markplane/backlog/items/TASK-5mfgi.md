---
id: TASK-5mfgi
title: 1.1 研究問題與對照組
status: planned
priority: high
type: research
effort: small
epic: EPIC-93dtb
plan: null
depends_on: []
blocks:
- TASK-pbhf8
related: []
assignee: null
tags: []
position: a1
created: 2026-11-04
updated: 2026-11-04
---

# 1.1 研究問題與對照組

## Description

RQ1 平台：車輛斷線、晚到、中途加入、算力不一時，能不能持續收斂並讓每台車盡快用上新模型？對照：等全部到齊（參考）、FedAvg＋截止時間（主要對照）、平台（截止時間＋部分聚合＋版本檢查＋弱設備能做多少做多少）；消融：不查版本。

RQ2 老師：本地資料少、Non-IID、沒遇過的攻擊時，雲端老師的知識透過平台送到車端，有沒有比不蒸餾好？對照：只用本地、FedAvg、FedAvg＋蒸餾、簡單基線（只用訊息數的高斯）。平台型論文，效果不必最好。

RQ3 車端：閘道器等級的裝置上能不能每 10 ms 判斷一次？背景訓練、換模型時會不會變慢或中斷？

## Acceptance Criteria

- [ ] 一頁研究設計：三個研究問題、各自的對照組和判斷標準
- [ ] 跟 docs/proposal.md 一致
- [ ] 使用者確認

## References

- `docs/proposal.md`
- `docs/interfaces.md`（1.3 完成後）
