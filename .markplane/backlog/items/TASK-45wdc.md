---
id: TASK-45wdc
title: 2.1 模型的指標和結果表
status: planned
priority: high
type: feature
effort: small
epic: EPIC-rzx2t
plan: null
depends_on: []
blocks:
- TASK-7a7fg
related: []
assignee: null
tags: []
position: a0
created: 2026-11-04
updated: 2026-11-06
---

# 2.1 模型的指標和結果表

## Description

模型這邊的指標（定義見 `docs/proposal.md` 3.1）和簡單基準。每個模型版本只評估一次；快取的鍵是模型檢查碼＋資料切分＋門檻＋評估設定（D31）。老師（2.2）、學生（2.3）都用它評估，所以排在最前面；Part 4 算車隊平均 F1 也用這裡的評估。

## Acceptance Criteria

- [ ] 評估一個模型：二分類 F1、誤報率、平衡準確率、AUC，每種攻擊分開報（D30）
- [ ] 零日：沒看過的攻擊抓到多少、看過的攻擊、誤報率；偽裝攻擊另外列
- [ ] 門檻只用正常的驗證資料決定，沒看過的攻擊不能拿來調
- [ ] 簡單基準：訊息數高斯、每個 ID 的統計殘差（PIRD）、滑動視窗變異數、OCSVM（D30）；訊息數改從報文算（D32）
- [ ] 結果表：設定、種子、指標、程式版本；3 個種子的平均和標準差；每台車 F1 的平均、最差、標準差；失敗的實驗也記
- [ ] 有測試

## References

- `docs/proposal.md` 3.1
- `docs/lit-survey-20261104.md`
