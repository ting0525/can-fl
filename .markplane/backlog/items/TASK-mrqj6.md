---
id: TASK-mrqj6
title: 4.3 車端代理與偵測
status: backlog
priority: high
type: feature
effort: large
epic: EPIC-7etga
plan: null
depends_on:
- TASK-zhk6y
blocks:
- TASK-4hshz
related: []
assignee: null
tags: []
position: a2
created: 2026-11-04
updated: 2026-11-04
---

# 4.3 車端代理與偵測

## Description

每台車共用同一份程式。代理負責跟平台溝通和背景訓練；偵測負責每 10 ms 判斷一次和換模型，RQ3 要量的東西在這裡產生。原本的「偵測與換模型」併進這張。

## Acceptance Criteria

- [ ] 心跳讀狀態、下載並核對、背景呼叫 `train_local`、上傳（附持有和實際訓練的樣本數，D25）
- [ ] 弱設備少做：依剩下的時間縮減工作量；輪次換了就放棄（兩個都能用設定關掉，RQ1 消融）
- [ ] 斷線回來能跟上最新狀態
- [ ] 偵測：依時間戳重播 CAN、邊收邊切 10 ms 一格（ROAD 用 payload 即時解碼訊號、保持上一個值）；照 2.3 定的窗口方式每格判斷一次，門檻照 2.1；原始資料不出車（D31）
- [ ] 背景載入新模型後一次切換，記錄漏掉幾個窗口
- [ ] 用假伺服器跑完多輪；有測試

## References

- `docs/interfaces.md` 第 5 節
