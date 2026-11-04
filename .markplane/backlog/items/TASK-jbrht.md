---
id: TASK-jbrht
title: 2.3 學生
status: planned
priority: high
type: feature
effort: medium
epic: EPIC-rzx2t
plan: null
depends_on:
- TASK-7a7fg
blocks:
- TASK-ms9fq
related: []
assignee: null
tags: []
position: a2
created: 2026-11-04
updated: 2026-11-04
---

# 2.3 學生

## Description

學生用 LSTM（POC 是 64 格、24,450 參數），沿用 `canfl.student`。函式照 `docs/interfaces.md` 第 3 節，只吃 numpy 陣列，不碰網路、不依賴 Flower；Part 4 的車端直接呼叫。D30：車端沒有攻擊標籤。

## Acceptance Criteria

- [ ] 輸入照 2.2 老師（訊息數；ROAD 加訊號值）
- [ ] 同時學兩件事：預測自己車上正常流量的下一格，以及老師在公開窗口上的異常分數排序（D30）
- [ ] `init_weights`、`train_local`、`score` 三個函式；`score` 輸出異常分數
- [ ] `train_local` 從給的權重接著訓練；能設時間上限、能中途叫停
- [ ] 公開窗口也能改用攻擊標籤訓練（RQ2 上限對照）
- [ ] 回傳持有的樣本數和實際訓練的樣本數（D25）
- [ ] 窗口長度實測：64 格對串流 LSTM（看到幾秒）
- [ ] 跟 2.1 的簡單基準和 POC 的監督式學生（Car-Hacking F1 0.998）比
- [ ] 有測試

## References

- `docs/interfaces.md` 第 3 節
- `docs/decisions.md` D30
