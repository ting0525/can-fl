---
id: TASK-rzzkj
title: 7.1 主機二 K8s：盤點、移除 K3s、安裝、手冊（K1–K4）
status: in-progress
priority: high
type: chore
effort: medium
epic: EPIC-9zrde
plan: null
depends_on:
- TASK-qvdas
blocks:
- TASK-efjhv
related: []
assignee: null
tags:
- k8s
position: a8
created: 2026-11-03
updated: 2026-11-04
---

# 7.1 主機二 K8s：盤點、移除 K3s、安裝、手冊（K1–K4）

## Description

合併自 7.1、7.2、7.3、7.4。

**原 7.1 K1 主機二盤點與備份**：清除前先看清楚上面有什麼。盤點發現主機二是共用的：`opsim` 容器掛載 /home/wmnet/opsim，rtp-env 等映像看來是別人的，wmnet、leeho 都有程序在跑。K3s 已重啟 23,203 次；kubelet 從 2025-06 起連到 140.114.77.72:6443（同學 OFL 伺服器那台），使用者已同意退出。GPU 驅動已正常（580.178.04）。

**原 7.2 K2 移除 K3s、退出同學的叢集**：使用者同意清除環境，也同意退出 140.114.77.72 的叢集。只清 K3s 和舊的 kubelet 設定，別人的東西不動。應該不用重開機；真的要重開，時間由使用者決定。

**原 7.3 K3 用 kubeadm 裝單節點 K8s**：kubeadm 1.33.2 已裝。Pod 只用 CPU，不用裝 GPU 外掛。

**原 7.4 K4 安裝手冊**：把過程寫下來，密碼不寫進文件。

## Acceptance Criteria

- [ ] 不用 sudo 的盤點已完成
- [ ] 用 sudo 備份 /etc/kubernetes、kubelet 設定、containerd 設定、K3s 資料庫到 ~/backup-k8s-20261103/
- [ ] 記下 K3s 上的工作清單
- [ ] K3s 移除乾淨，kubeadm reset 完成
- [ ] opsim、registry、/home/wmnet、/home/leeho、別人的映像都沒動
- [ ] 告訴使用者：同學那邊要刪掉節點 wmnet-rtx-4060ti
- [ ] 節點 Ready
- [ ] 測試 Pod 能跑
- [ ] 能從主機二現有的 registry 拉映像
- [ ] docker 的 registry、opsim 容器還在跑
- [ ] 照手冊能重裝
- [ ] docs/hosts.md 更新主機二現況

## References

- `docs/hosts.md`
