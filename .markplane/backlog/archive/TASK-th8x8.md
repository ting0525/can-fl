---
id: TASK-th8x8
title: 1.3 介面規格
status: cancelled
priority: high
type: feature
effort: medium
epic: EPIC-93dtb
plan: null
depends_on: []
blocks: []
related: []
assignee: asd45
tags: []
position: a2
created: 2026-11-04
updated: 2026-11-04
---

# 1.3 介面規格

> 2026-11-04 規劃改成 6 個 Part：介面不再是獨立小項，拆進 1.1（資料檔）、2.1（訓練和判斷）、2.2（知識包）、2.3（聚合）、4.1（平台 API）、4.5（紀錄）、5.2（部署設定）。`docs/interfaces.md` 留作參考。

## Description

唯一要先完成的小項。介面定好，每個模組就能用「假的對方」各自開發、同時進行。

## Acceptance Criteria

- [x] 寫成 docs/interfaces.md，列出 7 個介面：資料檔格式、知識包格式、train_local 和 detect、aggregate、平台 API、部署設定、紀錄格式
- [x] 每個介面附最小範例
- [x] 每個模組都說明開發時用什麼假的對方
- [x] 照 1.1 的決定（D25）：aggregate 用各車持有的樣本數；紀錄含實際訓練的樣本數；知識包能放真實標籤；版本檢查、弱設備少做都能用設定關掉；定好怎麼判定舊版本
- [ ] 使用者確認（初稿 2026-11-04）
- [ ] Codex 審過、照意見修完

## References

- `docs/proposal.md`
- `docs/interfaces.md`（1.3 完成後）
