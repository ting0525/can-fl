---
id: TASK-5mfgi
title: 1.1 研究問題與對照組
status: done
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

研究設計就是 `docs/proposal.md` 第 3 節。2026-11-04 使用者定了四項（D25）：

- RQ1：平台＝FedAvg＋截止時間＋版本檢查＋弱設備少做。對照：等全部到齊（參考）、FedAvg＋截止時間（主要對照）、平台；消融：版本檢查、弱設備少做各拿掉一次。
- RQ2：對照加「同一批公開資料＋真實標籤」當上限，分開公開資料和老師各自的幫助。全部對照：只用本地、FedAvg、FedAvg＋蒸餾、FedAvg＋真實標籤、簡單基線（高斯）。平台型論文，效果不必最好。
- 聚合權重用各車持有的樣本數；實際訓練的樣本數記進紀錄。
- 隱私只主張「原始 CAN 資料不出車，減少直接暴露」，不宣稱隱私保證。

RQ3 不變：閘道器等級的裝置上能不能每 10 ms 判斷一次？背景訓練、換模型時會不會變慢或中斷？

## Acceptance Criteria

- [x] 一頁研究設計：三個研究問題、各自的對照組和判斷標準（proposal 第 3 節）
- [x] 跟 docs/proposal.md 一致
- [x] 使用者確認（2026-11-04）

## References

- `docs/proposal.md` 第 3 節
- `docs/decisions.md` D25
