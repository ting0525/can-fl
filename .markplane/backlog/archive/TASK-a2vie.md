---
id: TASK-a2vie
title: 7.3 K3 用 kubeadm 裝單節點 K8s
status: planned
priority: high
type: chore
effort: medium
epic: EPIC-9zrde
plan: null
depends_on: []
blocks: []
related: []
assignee: null
tags:
- k8s
position: aA
created: 2026-11-03
updated: 2026-11-04
---

# 7.3 K3 用 kubeadm 裝單節點 K8s

## Description

kubeadm 1.33.2 已裝。Pod 只用 CPU，不用裝 GPU 外掛。

## Acceptance Criteria

- [ ] 節點 Ready
- [ ] 測試 Pod 能跑
- [ ] 能從主機二現有的 registry 拉映像
- [ ] docker 的 registry、opsim 容器還在跑

## References

- `docs/hosts.md`
