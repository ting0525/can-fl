---
id: TASK-q6gn4
title: 7.2 K2 移除 K3s、退出同學的叢集
status: planned
priority: high
type: chore
effort: small
epic: EPIC-9zrde
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags:
- k8s
position: a9
created: 2026-11-03
updated: 2026-11-04
---

# 7.2 K2 移除 K3s、退出同學的叢集

## Description

使用者同意清除環境，也同意退出 140.114.77.72 的叢集。只清 K3s 和舊的 kubelet 設定，別人的東西不動。應該不用重開機；真的要重開，時間由使用者決定。

## Acceptance Criteria

- [ ] K3s 移除乾淨，kubeadm reset 完成
- [ ] opsim、registry、/home/wmnet、/home/leeho、別人的映像都沒動
- [ ] 告訴使用者：同學那邊要刪掉節點 wmnet-rtx-4060ti

## References

- `docs/hosts.md`
