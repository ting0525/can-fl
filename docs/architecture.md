# 平台架構

![平台架構](figures/platform-architecture.drawio.png)

2026-10-20 的草案。PNG 裡嵌著原始圖檔，直接用 draw.io 打開就能編輯。

## 區塊

| 區塊 | 機器 | 放什麼 |
|---|---|---|
| 左上 | 主機三 fl-carla | CARLA → DBC 編成 CAN 幀 → 注入攻擊 → CAN 日誌。第三階段才建，POC 用 Car-Hacking |
| 上方 | 主機一 fl-cloud | 老師服務、FL 協調器、聚合器、模型倉庫 |
| 下方 | 主機二 fl-fleet | 模擬車隊和實驗工具（故障注入、量測） |
| 右下 | 實體設備 | Jetson、樹莓派，跑同一套車端程式，第二階段才買 |

## 連線

- **橘色（經 IoTtalk）**：協調器發布輪次狀態；各車回報心跳、狀態、警報；警報轉給監控儀表板。只傳小筆資料。
- **藍色（HTTP）**：老師把知識包寫進模型倉庫；聚合器從倉庫讀更新、寫回新版本；車端下載全域模型和知識包、上傳更新。
- **灰色虛線**：CAN 日誌依 Non-IID 分給各車，離線複製。
- **紅色虛線**：故障注入（砍 Pod、限制資源、用 tc 加延遲和掉包）。

## 要新做的部分（綠框）

- **FL 協調器**：輪次狀態、參加名單、截止時間、心跳與上下線判斷、更新的收件規則，時間到就觸發聚合。論文的核心。
- **車端代理**：以 IoTtalk 裝置身分註冊，加上 HTTP 客戶端。回報心跳、讀輪次狀態、下載模型、上傳更新，不中斷偵測就換上新模型。
- **模型倉庫**：所有檔案都有版本號，協調器靠它確認更新是根據正確的基礎版本訓練的。
- **故障注入、量測**：實驗工具。

沿用的部分（白框）：MOMENT、FedAvg、IoTtalk、CARLA，以及 POC 寫好的偵測器和本地訓練器。

## 設計原則

- 指令是「狀態」不是「事件」，斷線回來的車讀到最新狀態就能跟上。
- 大檔案不走 IoTtalk。
- 原始 CAN 資料不離開車。

## 待解決

- **多車寫入互蓋**：IoTtalk 每個功能只留最新一筆，多台車寫同一個功能時，協調器兩次輪詢之間的資料會被蓋掉。由 S10 驗證。
- **跟同學 OFL 的關係**：待定。
- **正式實驗要不要自架 IoTtalk**：目前先用實驗室共用那台（D04），跟圖上寫的一致；正式實驗要不要自架之後再看。

## 重新產生圖

```bash
python docs/figures/build_platform_arch.py platform-architecture.drawio
"/c/Program Files/draw.io/draw.io.exe" -x -f png -e -b 20 -s 1.5 \
  -o docs/figures/platform-architecture.drawio.png platform-architecture.drawio
rm platform-architecture.drawio
```
