---
id: TASK-qmjcj
title: 3.1 學生模組化與新架構（含窗口可調、延遲量測）
status: planned
priority: high
type: enhancement
effort: large
epic: EPIC-nk3ep
plan: null
depends_on: []
blocks:
- TASK-eiech
- TASK-nccq7
- TASK-9c6fd
related: []
assignee: null
tags:
- poc
- module
- m2
position: a5
created: 2026-11-03
updated: 2026-11-04
---

# 3.1 學生模組化與新架構（含窗口可調、延遲量測）

## Description

合併自 3.1、3.2、3.3、3.4。

**原 3.1 學生模組化：統一訓練函式**：區塊 3 交給區塊 4、6 的串接點：模型和資料進，新權重和指標出。不依賴 Flower。

**原 3.2 新增 1D-CNN、小型 Transformer、通道共用 LSTM（P3.5）**：S12b 顯示學生要推廣可能得改架構。三種都走 3.1 的訓練函式。

**原 3.3 學生窗口可調：32、64、128 格（P3.6）**：窗口由設定決定，標註仍對齊老師看的最後一段。

**原 3.4 CPU 推論延遲量測**：選方法的第一條底線。硬體先擱置，先在 CPU 單執行緒量，樹莓派之後再量。

## Acceptance Criteria

- [ ] 用設定選學生架構
- [ ] 訓練函式不依賴 Flower
- [ ] 重現 S8：LSTM 100% 時 F1 0.998
- [ ] 有測試
- [ ] 三種架構用名稱就能選
- [ ] 記下參數量
- [ ] 窗口長度由設定決定
- [ ] 64 格重現原本結果
- [ ] 單執行緒量 p50、p99，記下機器
- [ ] 每種架構和窗口都量得到
- [ ] 底線 10 ms；LSTM 對照原本的 0.12 ms

## References

- `src/canfl/student/train.py`
- `src/canfl/distill/train.py`
- `docs/experiments.md`
- `src/canfl/student/data.py`
