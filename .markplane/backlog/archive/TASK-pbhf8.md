---
id: TASK-pbhf8
title: 1.2 指標與實驗情境
status: done
priority: medium
type: research
effort: small
epic: EPIC-93dtb
plan: null
depends_on:
- TASK-5mfgi
blocks: []
related: []
assignee: null
tags: []
position: a0
created: 2026-11-04
updated: 2026-11-04
---

# 1.2 指標與實驗情境

## Description

定義和情境在 `docs/proposal.md` 3.1、3.2，4.3、4.4 和第 5 大項都照這份做。2026-11-04 使用者定了四項（D26）：目標 F1＝參考組最終 F1 的 95%；RQ1 十個情境 S0–S9，一次只變一個因素，消融只跑 S2、S9；Car-Hacking Non-IID 10% 為主、ROAD 只跑 S9；車隊 10 台三級算力（4×1、3×0.5、3×0.25 CPU）。共 117 次。

## Acceptance Criteria

- [x] 指標定義：F1、誤報率、收斂輪數、達到目標 F1 的時間、斷線的車回來後追上最新模型的時間、車隊每台車在用模型的平均 F1、推論 p50／p99、記憶體、換模型漏掉的窗口數、攻擊開始到第一次警報的時間
- [x] 斷線情境參數：S0–S9（隨機 10/30/50%、連續離線 1/3/5 輪、晚到、中途加入、綜合），10 台三級算力
- [x] 每個設定 3 個種子，種子固定資料切分和斷線順序
- [x] 使用者確認（2026-11-04）

## References

- `docs/proposal.md` 3.1、3.2
- `docs/decisions.md` D26
