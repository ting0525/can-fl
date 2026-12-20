# 實驗室主機

主機一到三透過 Tailscale 連線，帳號都是 `tim`（使用者自己的帳號），筆電用金鑰登入（12/19 加入的 Precision 7920 用學校公開 IP，筆電也是金鑰登入，見下面）。在筆電的 `~/.ssh/config` 設好別名後，直接 `ssh fl-cloud`、`ssh fl-fleet`、`ssh fl-carla`。sudo 密碼（向使用者索取），不寫進任何檔案。

```
Host fl-cloud
  HostName 100.105.44.35
  User tim
Host fl-fleet
  HostName 100.108.112.32
  User tim
Host fl-carla
  HostName 100.104.68.77
  User tim
```

## 規格與用途

| 別名 | 主機名稱 | 系統 | CPU / 記憶體 | GPU | 用途 |
|---|---|---|---|---|---|
| fl-cloud（主機一） | DESKTOP-NH25F9D | Windows 11 25H2＋WSL2 Ubuntu 24.04 | Core Ultra 7 265K（20 核）/ 31 GB | RTX 5060 Ti 16 GB | 雲端：老師、協調器、聚合器、模型倉庫；POC 全在這台 |
| fl-fleet（主機二） | wmnet-RTX-4060Ti | Ubuntu 22.04 | i5-14400（16 執行緒）/ 31 GB | 3 × RTX 4060 Ti 16 GB | 模擬車隊（K8s，Pod 只用 CPU）；GPU 閒置時跑平行的訓練實驗（D39） |
| fl-carla（主機三） | tim-System-Product-Name | Ubuntu 20.04 | i5-13400 / 15 GB | RTX 2080 SUPER 8 GB | CARLA 產生 CAN 資料（第三階段） |
| `fl-precision`（`140.114.77.84`） | wmnet-Precision-7920-Tower | Ubuntu 20.04.6 | 2 × Xeon Silver 4110（32 執行緒）/ 125 GB | 2 × RTX 2080 Ti 11 GB（驅動 570.211.01，12/19 前是 495.29.05） | 實驗室共用機器；用途待定 |

## 目前狀態

- **主機一**：使用者的日常桌機，重開機前要先問使用者。C 槽約 1.5 TB 可用。
  - 2026-10-21 裝好 WSL2：發行版 `Ubuntu-24.04`（預設），使用者 `tim`（sudo 免密碼），systemd 已開，20 核、15 GB 記憶體，看得到 5060 Ti。細節見 `steps/S01-wsl.md`。
  - 從筆電執行 WSL 裡的指令：`ssh fl-cloud "wsl -d Ubuntu-24.04 -- bash -lc '<指令>'"`；指令複雜時先 base64 編碼。
  - WSL 裡：程式在 `~/can-fl`（唯讀 deploy key 從 GitHub 拉），資料在 `~/data/can-fl`，長時間工作的輸出在 `~/logs/`。uv 0.13.4 在 `~/.local/bin`。
  - Windows 端（2026-11-28）：工作資料夾 `C:\Users\tim\Desktop\can-fl` 是 `main` 的 git clone，給 Codex 用；可寫 deploy key `C:\Users\tim\.ssh\id_canfl_github`（GitHub 上叫「fl-cloud Windows (read-write)」，只對 can-fl 有效），用 git 自帶的 ssh（`...\OpenClaw\deps\portable-git\usr\bin\ssh.exe`，設在 `core.sshCommand`）。Windows 內建的 OpenSSH 從 SSH 工作階段跑 `git clone` 會卡住不動。同步方式見 `AGENTS.md`「兩台電腦同步」。
  - 長時間工作（安裝、訓練）用 `scripts/host1_job.sh start|status|stop`，SSH 登出後會繼續跑（D15）。
  - GPU：桌面平常占約 1.5 GB 顯存。顯存不夠時 WSL 不會報錯，而是借系統記憶體，會拖慢整台桌機，工作的顯存峰值控制在約 10 GB 以內（D19）。
- **主機二**（2026-11-03 查看，還沒動手清除）：
  - **是共用的機器**：帳號有 tim、wmnet、leeho，後兩者都有程序在跑。`opsim` 容器掛載 `/home/wmnet/opsim`；`joy211`、`joychang` 的 `rtp-env` 等映像看來是別人的。這些都不要動。
  - GPU 驅動已正常（三張都是 580.178.04，10/31 有人重開機）。
  - 根目錄已用 85%（約 67 GB 可用）。
  - K3s v1.36.2（7/25 由 tim 安裝）已壞，重啟超過 2 萬次，API 連不上。
  - `kubelet` 從 2025-06 起是另一個叢集的工作節點，連到 `140.114.77.72:6443`（同學 OFL 伺服器那台），節點名稱 `wmnet-rtx-4060ti`。使用者已同意退出；退出後同學那邊要刪掉這個節點。
  - Docker 的 `registry` 容器（port 5000，22 GB，111 個 feddronelab 映像）保留給 K8s 用。
  - kubeadm、kubelet、kubectl 1.33.2 已裝且 hold，swap 關閉，containerd 已開 `SystemdCgroup`。
  - tim 在 sudo 群組，但需要密碼（向使用者索取）。步驟見 Markplane 區塊 7 的 7.1–7.4。
- **主機二拿來訓練（D39，2026-11-07 設定）**：
  - 程式在 `~/can-fl`（`scripts/host2_sync.sh` 從筆電複製，不是 git repo，版本在 `.commit`），uv 0.13.4 在 `~/.local/bin`（`pip install --user`），`uv sync --frozen` 裝好 torch 2.11＋cu128，三張卡都看得到（sm_89）。
  - 資料在 `~/data/can-fl`（目前只有 ROAD：`raw/road`、`teacher-road/frames-cache`），Hugging Face 模型在 `~/.cache/huggingface`。`~/data`、`~/can-fl`、`~/logs`、`~/jobs` 都是 700。
  - 工作用 `scripts/host2_job.sh start <名稱> '<指令>' [GPU]`：只挑沒人用的卡（沒有運算程式、顯存 < 1 GB、使用率 < 10%），一個工作一張卡，`nice -n 10`。`scripts/host2_job.sh gpus` 看每張卡誰在用。
  - 非互動 SSH 的 PATH 沒有 `~/.local/bin`，指令裡用完整路徑或 `host2_job.sh`（它會加）。
  - **系統記憶體只有 31 GB、沒有 swap，三個工作同時跑時每個要控制在約 6 GB 以內**。11/14 的事故：2.2-12 ② 打分時一次把 13 萬個小窗口斷詞，每個程式約 10 GB，三張卡同時跑把記憶體用光，主機二約 11:50–13:20 SSH、Tailscale 都連不上（K8s 等別人的服務也受影響），系統在 13:20 殺掉其中一個程式。已改成分批斷詞（`scripts/teacher_road_views.py` 的 `CHUNK`；這支沒進 git，11/29 跟 2.2-12 的其他檔一起搬到筆電的 `C:\Users\asd45\data\can-fl\archive\2.2-12-wip-20261129\`）。開新工作前先看 `free -g` 的 available。
  - 根目錄剩約 48 GB（90%）：模型權重只留最後一份，結果抓回筆電後清掉。
  - **12/20 資料搬到第二顆硬碟**（使用者 12/19 要求「跑完後搬到 /data」）：`~/data/can-fl`（62 GB、32,215 個檔）用 `rsync -aH` 複製到 `/data/tim/can-fl`，兩邊逐檔 sha256 一致後，原位置改成捷徑 `~/data/can-fl -> /data/tim/can-fl`，舊的刪掉。程式和腳本照舊寫 `~/data/can-fl` 就好。`/data` 是 469 GB 的 `/dev/nvme1n1p1`，`/data/tim` 是 700；`/data/wmnet`、`/data/containerd-ofl` 是別人的，不要動。搬完：根目錄剩 77 GB（83%）、`/data` 剩 288 GB（39%）。紀錄和兩邊的 sha256 清單在 `/data/tim/migrate.log`、`sha-src.txt`、`sha-dst.txt`。2.2-21 在主機二練的 21 個對照老師權重（`teacher-road/runs/rr-*/best/`，共 12 GB；另外 9 個在主機一）先留著，要刪再問使用者。
  - `pytest` 有 2 個 `test_show` 會失敗：它們讀 `results/`，主機二沒有複製，不影響訓練。
  - **驗證（11/07 22:51）**：在主機二照 mb15-seg4（種子 0）重跑一次 `mb15-seg4-h2`。最低驗證損失 1.3989（主機一 1.3959），測試 AUC（前 5 條）0.920、偽裝攻擊 0.872；主機一同設定三個種子是 0.905–0.921、0.861–0.879，落在範圍內。同一個種子換一張卡結果不會一模一樣（GPU 運算的非確定性，差距跟換種子差不多），所以同一張表裡互相比較的組別要在同一種卡上跑（D39）。訓練 25.6 分鐘（主機一 19.8），每窗口打分 212 ms（主機一 188–223）。
- **主機三**（2026-10-20 查看）：已裝 CARLA 0.9.16（`~/carla-venv`）、openpilot；家目錄有 `AIoTtalk_plus.zip`。約 673 GB 可用。
- **Precision 7920（140.114.77.84）**（2026-12-19 加入）：
  - 學校的公開 IP，不在 Tailscale 上；筆電用金鑰登入：`ssh fl-precision`（`~/.ssh/config` 的別名，帳號 `tim`，金鑰 `~/.ssh/id_ed25519`）；其他電腦用密碼（向管理員索取）。主機金鑰 ed25519，SHA-256 前 32 碼 `80e04971208f2b552bdf614ce32507e5`。
  - 帳號：`wmnet`（實驗室的帳號，在 sudo 群組）；`tim`（uid 1002，12/19 由 `wmnet` 建立，家目錄 `/home/tim`）。12/19 照使用者要求給 `tim` 最大權限：跟 `wmnet` 一樣的群組（sudo、adm、docker、lxd、libvirt 等），加上免密碼 sudo（`/etc/sudoers.d/tim`，0440，`visudo` 檢查過）。`visudo -c` 另外提醒 `/etc/sudoers.d/wmnet` 權限是 644（應為 0440），那是原本的檔，沒有動。
  - 是共用機器，`wmnet` 底下的東西不要動。
  - 根目錄 938 GB，已用 83%（約 160 GB 可用）。
  - **安全**：SSH 開著密碼登入，沒有 fail2ban，而且是公開 IP。`tim` 現在等同 root（免密碼 sudo、docker 群組），密碼一定要換成強密碼，或改用金鑰登入。
  - GPU 驅動 495.29.05（CUDA 最高 11.5），跑不了 torch 2.11＋cu128；2080 Ti 不支援 bf16。2.2-21／2.3-17 沒用這台訓練。
  - **12/19 01:00 驅動更新成 570.211.01（CUDA 12.8）**（使用者要求）：用 apt 把 `cuda-drivers` 換成 570 版，同時移除 17 個 495 套件；CUDA 11.5 工具包（`cuda-11-5`）沒動，它的 `deviceQuery`、`bandwidthTest` 在新驅動下都 PASS。重開機前用 `vmrun suspend` 暫停 `wmnet` 的 5 台 VMware 虛擬機（`gNB_1`、`gNB_2`、`o1`、`Non_RT_RIC`、`SliceMgmt-Backend-main`），開機後用 `vmrun start … nogui` 從暫停處恢復；原本在 `wmnet` 桌面視窗裡的那台現在沒有視窗，`wmnet` 要看畫面得自己在 VMware Workstation 打開。開機時的 `vmware-authdlauncher: libssl.so.3` 錯誤更新前就有。
  - **退回 495**：備份在 Precision 的 `/home/tim/nvidia-495-backup/`（17 個 `.deb`＋`SHA256SUMS`、`packages.txt`、更新前的 `dpkg -l`、`nvidia-smi`、`dkms status`、安裝紀錄 `install-570.log`）。步驟：暫停虛擬機 → `sudo apt-get install cuda-drivers=495.29.05-1 $(grep -v '^cuda-drivers=' packages.txt | cut -d= -f1)` 並移除 `*-570` 套件（套件庫沒有 495 時改 `sudo apt install ./*.deb`）→ 確認 `dkms status` 有 495 → 重開機 → 恢復虛擬機。

## 筆電上的資料副本

- 2026-10-22（S7 完成後）把主機一的 `~/data/can-fl/` 整份複製到筆電的 `C:\Users\asd45\data\can-fl\`，也就是程式預設的 `~/data/can-fl`，共 1.3 GB。主機一的 `~/logs/` 放在裡面的 `logs-host1/`。
- 主機一的資料不動，實驗照樣在主機一跑。
- 第一次是手動整份複製：在主機一的 WSL 裡用 `tar` 加 `xz -T0` 打包到 `C:\Users\tim\can-fl-transfer\`，從筆電 `scp` 取回（385 MB），解開後用每個檔案的 sha256 清單逐檔驗證，32 個檔案都相符。
- 之後每一步做完，在筆電跑 `scripts/sync_laptop.sh`（D21）：
  1. 主機一算每個檔案的檢查碼，跟筆電上的比對。
  2. 只把有變動的檔案打包到同一個暫存資料夾，`scp` 回來解開，逐檔驗證。
  3. 刪掉主機一的暫存資料夾。主機一已經刪掉的檔案，筆電不會跟著刪，只列出來。
  4. 把 `outputs/*.json` 複製到 repo 的 `results/`，再跟那一步的紀錄一起提交。
- 沒有變動時約 20 秒，大部分時間花在兩邊算檢查碼。

## 網路注意

2026-10-21 在主機一實測：

- 慢：GitHub 下載只有 64–490 KB/s，Ubuntu 官方伺服器約 330 KB/s（主機三也一樣）。這類大檔案先在筆電下載，再用 `scp` 經 Tailscale 傳過去（約 0.85 MB/s）。Windows 端的 scp 路徑寫成 `fl-cloud:/C:/Users/tim/...`。
- 主機一 → 筆電：2026-10-22 用 `scp` 取回 385 MB 花了 60 秒，約 6.4 MB/s，比上面筆電 → 主機一的 0.85 MB/s 快很多。
- 正常：PyPI（uv 同時下載多個檔案，合計 4–7 MB/s）、download.pytorch.org（約 4.7 MB/s）、Hugging Face（2.3–9 MB/s）、Dropbox（約 4.4 MB/s）。直接在主機一下載。

## 外部服務

| 服務 | 位址 | 說明 |
|---|---|---|
| 實驗室 IoTtalk | 140.114.77.93:9999 | 控制、狀態、警報用（D04） |
| 同學的 OFL 伺服器 | 140.114.77.72:3002 | 無人機聯邦學習，跟本論文的關係待定 |
