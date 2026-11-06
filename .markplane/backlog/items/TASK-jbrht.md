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
updated: 2026-11-06
---

# 2.3 學生

## Description

D32（暫定）：自己用 PyTorch 搭小 Transformer 編碼器，一條報文一個詞元（ID、位元組、時間間隔各查小嵌入表再相加，參考 CANBERT+），起始 2 層、寬度 64、4 個注意力頭；LSTM 當對照。不延續 POC 的學生。函式照 `docs/interfaces.md` 第 3 節，只吃 numpy 陣列，不碰網路、不依賴 Flower；Part 4 的車端直接呼叫。車上只有正常報文、沒有攻擊標籤。

**開工前要先跟使用者討論**：學老師的數值還是排序、最後用哪個分數、LSTM 用什麼練法。

## Acceptance Criteria

- [ ] 一條報文一個詞元；ID 對照表每台車共用，外加「未知 ID」（待使用者確認）
- [ ] 同時學兩件事：在自己車上的正常報文練遮蓋填空，以及模仿知識包裡老師的分數
- [ ] `init_weights`、`train_local`、`score` 三個函式；`score` 每個窗口輸出一個異常分數
- [ ] `train_local` 從給的權重接著訓練；能設時間上限、能中途叫停
- [ ] 公開窗口也能改用攻擊標籤訓練（RQ2 上限對照）
- [ ] 回傳持有的樣本數和實際訓練的樣本數（D25）
- [ ] LSTM 對照版
- [ ] 量參數量、檔案大小、CPU 單執行緒每個窗口的推論時間
- [ ] 跟 2.1 的簡單基準比
- [ ] 有測試

## References

- `docs/implementation-plan.md` 2.3
- `docs/interfaces.md` 第 3 節
- `docs/decisions.md` D32
