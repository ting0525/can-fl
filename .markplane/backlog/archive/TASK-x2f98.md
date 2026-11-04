---
id: TASK-x2f98
title: 1.1 ROAD 下載與前處理（訊息數、訊號值）
status: planned
priority: high
type: research
effort: large
epic: EPIC-p4bcq
plan: null
depends_on: []
blocks:
- TASK-8cu7x
related: []
assignee: null
tags:
- poc
- data
- rq2
- m3
position: a2
created: 2026-11-03
updated: 2026-11-04
---

# 1.1 ROAD 下載與前處理（訊息數、訊號值）

## Description

合併自 1.1、1.2、1.3。

**原 1.1 ROAD 下載與格式確認**：ROAD 有偽裝攻擊，是實驗矩陣的主力資料集。不等教授決定，先做完，有加和沒加兩種結果都給教授選。

**原 1.2 ROAD 前處理：訊息數輸入**：用跟 Car-Hacking 相同的輸入，才能直接比較，也驗證只看訊息數是否真的抓不到偽裝攻擊。

**原 1.3 ROAD 前處理：訊號值輸入（改 D06）**：偽裝攻擊的訊息數不變，一定要看內容。ROAD 已提供解碼成訊號的 CSV。

## Acceptance Criteria

- [ ] 下載到主機一 ~/data/can-fl/raw/road/（約 557 MB），記下來源和檢查碼，原始資料不進 git
- [ ] docs/data.md 記下檔案清單、格式、攻擊種類怎麼分組
- [ ] 統計 ID 數和訊號數，估出 MOMENT 抽特徵要多久
- [ ] 產生 10 ms 切格的訊息數資料，格式跟 Car-Hacking 相同
- [ ] 窗口不跨段，標註方式沿用 D17
- [ ] 有測試，並記下窗口數和各類比例
- [ ] 決定用哪些訊號、怎麼對齊取樣、缺值怎麼處理，寫成決策
- [ ] 產生訊號值的窗口資料，老師和學生都讀得到
- [ ] 有測試，並記下通道數和窗口數

## References

- `docs/dataset-survey.md`
- `docs/data.md`
- `docs/decisions.md`
