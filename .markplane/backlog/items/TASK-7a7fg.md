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
updated: 2026-11-04
---

# 2.2 老師

## Description

做法照 D30（暫定，使用者看完論文可以改）：MOMENT 輸入訊息數＋訊號值，用 LoRA 在**正常資料**上做自監督適應（遮罩重建），輸出異常分數。不需要攻擊標籤，偽裝攻擊和沒看過的攻擊都涵蓋，分數本來就是連續的。根據和反證在 `docs/lit-survey-20261104.md`。

風險：時間序列基礎模型做異常偵測常常贏不了簡單方法（ICLR 2026、TSB-AD）；POC 的 S7b T5（Car-Hacking 正常窗口上自監督 LoRA）下游沒變好。負面結果照實寫（D01）。POC 的驗證洩漏（`val_split` 就是 `oof_logits` 第 1 組）要避開。

## Acceptance Criteria

- [ ] 老師輸入訊息數＋訊號值；絕對值另外補給它（MOMENT 每個窗口各自正規化，整條升高會看不出來）
- [ ] LoRA 在正常資料上做自監督適應，輸出異常分數；顯存峰值 ≤ 10 GB（D19）
- [ ] 跟 2.1 的簡單基準比，ROAD 和 Car-Hacking 各一張表；偽裝攻擊和沒看過的攻擊另外列
- [ ] 知識包：公開窗口＋老師的異常分數，只用公開資料、不含驗證組（`docs/interfaces.md` 第 2 節）；另做攻擊標籤版（RQ2 上限對照）
- [ ] 零日包：每包從公開資料拿掉一種攻擊，用來測「沒看過的攻擊」（D31）
- [ ] 知識包的格式讓學生（2.3）能直接讀
- [ ] 不覆蓋舊的 `knowledge/`、`features/`

## References

- `docs/decisions.md` D30
- `docs/lit-survey-20261104.md`
- `docs/steps/S07b-teacher.md`（T5）、`S11-pack.md`、`S12-distill.md`、`S12b-augment.md`
