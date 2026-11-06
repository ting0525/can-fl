---
id: TASK-ph3mh
title: 3.1 RQ2 ROAD（主力）
status: backlog
priority: high
type: research
effort: large
epic: EPIC-dzj53
plan: null
depends_on: []
blocks:
- TASK-9za7b
related: []
assignee: null
tags:
- gpu
position: a0
created: 2026-11-04
updated: 2026-11-06
---

# 3.1 RQ2 ROAD（主力）

## Description

雲端老師的知識有沒有幫助，主力用 ROAD（D30）。用 2.4 的單機聯邦模擬，不斷線（D26）。效果不必最好，負面結果照實寫。

## Acceptance Criteria

- [ ] 先列條件和次數給使用者確認：資料少（10%、1%）、Non-IID（依駕駛情境）、沒看過的攻擊（公開資料裡沒有的種類，用 2.2 的零日包，D31）
- [ ] 五組對照：只用本地（各車只用自己的正常資料）、FedAvg（不蒸餾）、FedAvg＋蒸餾（老師的異常分數）、FedAvg＋公開資料的攻擊標籤（上限）、簡單基準（D30）
- [ ] D32 的三組：老師預訓練對比同架構從零訓練、遮蓋填空老師對比監督式老師（上限）、學生小 Transformer 對比 LSTM
- [ ] 偽裝攻擊另外列；同一組攻擊的注入版對偽裝版
- [ ] 超參數只看驗證集挑，測試集最後才用
- [ ] 3 個種子，產出 RQ2 結果表（ROAD）

## References

- `docs/proposal.md` 第 3 節
- `docs/decisions.md` D30
