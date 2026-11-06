---
id: TASK-g2x3w
title: 5.1 主機二 K8s
status: in-progress
priority: high
type: chore
effort: medium
epic: EPIC-7bebv
plan: null
depends_on:
- TASK-hnjb3
blocks:
- TASK-ny69k
related: []
assignee: null
tags: []
position: a1
created: 2026-11-04
updated: 2026-11-06
---

# 5.1 主機二 K8s

## Description

使用者同意清除環境、重裝 K8s、退出 140.114.77.72（同學 OFL 伺服器）的叢集。主機二是共用機器：wmnet、leeho 都有程序在跑。不用 sudo 的盤點已完成（docs/hosts.md）。GPU 驅動已正常，應該不用重開機；要重開由使用者決定時間。tim 在 docker 群組，但不能拿來繞過 sudo。

## Acceptance Criteria

- [ ] 用 sudo 備份 /etc/kubernetes、kubelet 設定、containerd 設定、K3s 資料庫到 ~/backup-k8s-20261103/
- [ ] k3s-uninstall.sh、kubeadm reset
- [ ] kubeadm init（1.33.2 已裝）、裝 CNI、測試 Pod 能跑
- [ ] 能拉 localhost:5000 registry 的映像
- [ ] opsim 容器、registry 容器、/home/wmnet、/home/leeho、joy211／joychang 的映像都沒動
- [ ] 寫安裝手冊、更新 docs/hosts.md
- [ ] 告訴使用者：請同學刪除節點 wmnet-rtx-4060ti

## References

- `docs/proposal.md`
- `docs/interfaces.md`（參考初稿，用到時在各小項定稿）
