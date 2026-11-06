---
id: TASK-7a7fg
title: 2.2 老師
status: planned
priority: high
type: feature
effort: medium
epic: EPIC-rzx2t
plan: null
depends_on:
- TASK-45wdc
blocks:
- TASK-jbrht
related: []
assignee: null
tags:
- gpu
position: a1
created: 2026-11-04
updated: 2026-11-06
---

# 2.2 老師

## Description

做法照 D32：ModernBERT（BERT 當基準）在公開資料的**正常報文**上做遮蓋填空（MLM），不用攻擊標籤；填不回去的程度＝異常分數。報文寫成十六進位文字（例如 `0350 05 28 84 66 6d 00 00 a2`），用模型原本的詞表和斷詞器，不加新詞元。對照組：同架構從零訓練（預訓練對 CAN 有沒有用）、用攻擊標籤做監督式微調（RQ2 上限）。

**開工前要先跟使用者討論**（`docs/implementation-plan.md` 的「待討論」）：時間間隔怎麼寫、分數怎麼算（逐個遮太慢）、BERT 基準怎麼處理（只讀得下約 40 條報文）、窗口長度。

風險：基礎模型做異常偵測常常贏不了簡單方法（ICLR 2026、TSB-AD）；預訓練可能對 CAN 幫助有限（El Boukkouri 2022）。負面結果照實寫（D01）。POC 的驗證洩漏（`val_split` 就是 `oof_logits` 第 1 組）要避開。

## Acceptance Criteria

- [ ] 報文寫成十六進位文字，加上時間間隔，用原本的斷詞器
- [ ] 從預訓練的 ModernBERT 在正常報文上繼續做遮蓋填空；顯存峰值 ≤ 10 GB（D19）
- [ ] 異常分數：照討論定的方法，記下每個窗口要算多久
- [ ] 對照組：同架構從零訓練（同步數，畫學習曲線）、監督式微調（上限，可多類別）
- [ ] 跟 2.1 的簡單基準比，ROAD 和 Car-Hacking 各一張表；偽裝攻擊和沒看過的攻擊另外列
- [ ] 知識包：公開窗口（原始報文）＋老師的異常分數，只用公開資料、不含驗證組（`docs/interfaces.md` 第 2 節）；另做攻擊標籤版（RQ2 上限對照）
- [ ] 零日包：每包從公開資料拿掉一種攻擊，用來測「沒看過的攻擊」（D31）
- [ ] 知識包的格式讓學生（2.3）能直接讀
- [ ] 不覆蓋舊的 `knowledge/`、`features/`、`checkpoints/`

## References

- `docs/implementation-plan.md` 2.2
- `docs/decisions.md` D32
- `docs/steps/S11-pack.md`、`S12-distill.md`（POC 的知識包和蒸餾）
