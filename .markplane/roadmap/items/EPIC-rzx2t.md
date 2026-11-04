---
id: EPIC-rzx2t
title: 2 模型訓練
status: now
priority: high
started: null
target: null
related: []
tags: []
created: 2026-11-04
updated: 2026-11-04
---

# 2 模型訓練

## 做什麼

不碰網路，先在單機把訓練做對。照順序：模型的指標和簡單基準 → 老師（D30 暫定：正常資料上自監督的異常分數老師）→ 學生（車端沒有攻擊標籤）→ 單機聯邦模擬（含蒸餾）。老師比學生早做（D29）。

## 交出什麼

老師和知識包；能用的 `train_local`、`score`、`aggregate`；單機聯邦模擬跟集中式的 F1 差 ≤ 2 個百分點

## 要先完成

1 資料（1.1、1.2 都要）

## 小項

- 2.1 模型的指標和結果表
- 2.2 老師
- 2.3 學生
- 2.4 單機聯邦模擬

## 參考

- `docs/proposal.md` 第 5 節
- `docs/interfaces.md`
