---
id: TASK-bjiwt
title: 3.4 CPU 推論延遲量測
status: planned
priority: medium
type: feature
effort: small
epic: EPIC-nk3ep
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags:
- poc
- module
- m2
position: aD
created: 2026-11-03
updated: 2026-11-04
---

# 3.4 CPU 推論延遲量測

## Description

選方法的第一條底線。硬體先擱置，先在 CPU 單執行緒量，樹莓派之後再量。

## Acceptance Criteria

- [ ] 單執行緒量 p50、p99，記下機器
- [ ] 每種架構和窗口都量得到
- [ ] 底線 10 ms；LSTM 對照原本的 0.12 ms

## References

- `docs/experiments.md`
