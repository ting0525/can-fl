---
id: TASK-nh52w
title: 1.2 ROAD 資料
status: planned
priority: high
type: feature
effort: large
epic: EPIC-57qa4
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags: []
position: a1
created: 2026-11-04
updated: 2026-11-06
---

# 1.2 ROAD 資料

## Description

ROAD 是 RQ2 主力（D30）：13 組攻擊各有注入版和偽裝版，同一段錄製；偽裝攻擊把原本的報文替換掉，數量和頻率不變，只有位元組不同。D32：只用原始 CAN 紀錄，不解碼訊號、不用 DBC，偽裝攻擊改掉的位元組直接看得到。用 1.1 的讀取和匯出。CC BY 4.0、約 557 MB。不等教授決定，先做。

## Acceptance Criteria

- [ ] 下載到主機一 `~/data/can-fl/raw/road/`，記下來源和檢查碼；盤點每個檔的攻擊、注入版或偽裝版、長度、ID 數、攻擊時段
- [ ] 用 1.1 的讀取轉成報文序列，標出每條報文是不是攻擊
- [ ] 量 ROAD 一條報文切成幾個詞元（Car-Hacking 約 11–14 個），給窗口長度的討論用
- [ ] 按 60 秒塊配對切：同一段錄影的第 k 塊，注入版和偽裝版放同一邊，公開和測試都有兩種攻擊；切完各有多少先給使用者看（D31）
- [ ] 車上只放正常報文，依駕駛情境分給 10 台車（Non-IID）；重播檔含 payload；輸出格式跟 1.1 一樣
- [ ] `docs/data.md` 記下格式、攻擊怎麼分組、遇到的坑

## References

- `docs/implementation-plan.md` 1.2
- `docs/proposal.md` 第 7 節
- `docs/lit-survey-20261104.md`（資料集的根據）
- `docs/interfaces.md` 第 1 節
- `docs/decisions.md` D30、D31、D32
