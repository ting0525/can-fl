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
updated: 2026-11-04
---

# 1.2 ROAD 資料

## Description

ROAD 是 RQ2 主力（D30）：13 組攻擊各有注入版和偽裝版，同一段錄製，差別只在時間上看不看得出來。老師（2.2）要用它的訊號值，所以照順序接在 1.1 後面。CC BY 4.0、約 557 MB。不等教授決定，先做。

## Acceptance Criteria

- [ ] 下載到主機一 `~/data/can-fl/raw/road/`，記下來源和檢查碼；盤點每個檔的攻擊、注入版或偽裝版、有沒有訊號 CSV
- [ ] 輸入：訊息數＋訊號值（改 D06，寫成決策）；挑訊號只根據正常資料（去掉常數、保留變化大的），不能專挑被攻擊的訊號
- [ ] 訊號對齊到 10 ms 一格，用「保持上一個值」，不用未來的資料（D31）；注入版用附的 DBC 解碼
- [ ] 按 60 秒塊配對切：同一段錄影的第 k 塊，注入版和偽裝版放同一邊，公開和測試都有兩種攻擊；切完各有多少先給使用者看（D31）
- [ ] 車上只放正常流量，依駕駛情境分給 10 台車（Non-IID）；重播檔含 payload；輸出格式跟 1.1 一樣
- [ ] `docs/data.md` 記下格式、攻擊怎麼分組、遇到的坑

## References

- `docs/proposal.md` 第 7 節
- `docs/lit-survey-20261104.md`
- `docs/interfaces.md` 第 1 節
