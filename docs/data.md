# 資料集

## Car-Hacking（HCRL）

POC 用的資料集，韓國高麗大學 Hacking and Countermeasure Research Lab（HCRL）發布。他們在實車上經 OBD-II 接頭錄 CAN 流量，同時注入攻擊訊息。

- **網頁**：https://ocslab.hksecurity.net/Datasets/car-hacking-dataset
- **下載**：網頁上有 Dropbox 連結，不用填申請表。執行 `scripts/get_car_hacking.sh`，會下載、解出五個檔案，再用 `scripts/car_hacking.sha256` 核對檢查碼。檔案放在 `~/data/can-fl/raw/car-hacking/`。
- **使用條件**：網頁寫明提供學術用途，使用時要引用下面兩篇論文。沒有寫授權條款，也沒說能不能轉發，所以原始檔不進 git、不轉給別人。

### 引用

BibTeX 取自 HCRL 網頁提供的檔案，Song 2020 補上了 DOI（已向 Crossref 核對）。

```bibtex
@article{song2020vehicle,
  title     = {In-vehicle network intrusion detection using deep convolutional neural network},
  author    = {Song, Hyun Min and Woo, Jiyoung and Kim, Huy Kang},
  journal   = {Vehicular Communications},
  volume    = {21},
  pages     = {100198},
  year      = {2020},
  publisher = {Elsevier},
  doi       = {10.1016/j.vehcom.2019.100198}
}

@inproceedings{seo2018gids,
  title     = {GIDS: GAN based Intrusion Detection System for In-Vehicle Network},
  author    = {Seo, Eunbi and Song, Hyun Min and Kim, Huy Kang},
  booktitle = {2018 16th Annual Conference on Privacy, Security and Trust (PST)},
  pages     = {1--6},
  year      = {2018},
  doi       = {10.1109/PST.2018.8514157}
}
```

網頁說 GIDS 會議版的 Table 2 有錯，作者補做實驗後的正確數字在 arXiv 版（arXiv:1907.07377）。論文裡要引用 GIDS 的數字時，以 arXiv 版為準。

### 檔案

每個攻擊檔有 300 次注入，每次 3–5 秒。

| 檔案 | 內容 | 筆數 | 正常（R） | 注入（T） | 注入用的 ID |
|---|---|---|---|---|---|
| `DoS_dataset.csv` | 每 0.3 ms 注入一筆 ID `0000` | 3,665,771 | 3,078,250 | 587,521 | `0000`（車上原本沒有） |
| `Fuzzy_dataset.csv` | 每 0.5 ms 注入一筆隨機 ID、隨機內容 | 3,838,860 | 3,347,013 | 491,847 | 2,048 種，所有 11 位元 ID 都出現過 |
| `gear_dataset.csv` | 每 1 ms 注入一筆假的檔位訊息 | 4,443,142 | 3,845,890 | 597,252 | `043f`（車上原本就有） |
| `RPM_dataset.csv` | 每 1 ms 注入一筆假的轉速訊息 | 4,621,702 | 3,966,805 | 654,897 | `0316`（車上原本就有） |
| `normal_run_data.txt` | 正常行駛，沒有攻擊 | 988,871 | 全部 | 0 | — |

四個攻擊檔的筆數，以及正常和注入的筆數，都跟文獻常引用的數字一致。

### 格式

**攻擊檔（CSV，沒有標題列）**：

```
1478198376.389427,0316,8,05,21,68,09,21,21,00,6f,R
1478195721.905736,02b0,5,ff,7f,00,05,49,R
```

- 欄位依序是時間戳（秒）、CAN ID（16 進位）、DLC、DATA[0]…DATA[DLC-1]、旗標。T 是注入的訊息，R 是正常訊息。
- **欄數隨 DLC 變**：DLC 2 的列只有 2 個資料欄，所以旗標要讀最後一欄，不能固定讀第 12 欄。大部分訊息的 DLC 是 8，約 1% 是 2；Fuzzy 另有 DLC 5 和 6。
- **換行是 CRLF**，讀旗標前要先去掉 `\r`。

**正常檔（文字格式，換行是 LF）**：

```
Timestamp: 1479121434.850202        ID: 0350    000    DLC: 8    05 28 84 66 6d 00 00 a2
```

- ID 後面那個 `000` 欄位，網頁沒有說明是什麼。
- **最後一行被截斷**，只剩時間戳。壓縮檔裡另有一份 `.7z`，解開後跟 `.txt` 一模一樣，所以原始檔就是這樣，讀的時候丟掉最後一行即可。
- 長 506 秒，有 27 個 ID。時間戳比攻擊檔晚約 11 天，不是同一次錄製。

### 四個攻擊檔結尾是同一段資料

每個攻擊檔都分成兩段，中間隔一個長空檔。後段在四個檔案裡**完全相同**：

- 891,068 筆，長 481.6 秒，沒有注入。
- 四個檔案後段的起訖時間都一樣（1478200727.4–1478201209.1），整段內容的雜湊也一樣。

| 檔案 | 前段（有攻擊） | 空檔 | 後段（共用、沒有攻擊） |
|---|---|---|---|
| RPM | 3,730,634 筆，1952.5 秒 | 7744.9 秒 | 891,068 筆，481.6 秒 |
| gear | 3,552,074 筆，1949.3 秒 | 5588.1 秒 | 同上 |
| Fuzzy | 2,947,792 筆，2466.0 秒 | 2539.5 秒 | 同上 |
| DoS | 2,774,703 筆，2328.6 秒 | 22.4 秒 | 同上 |

從時間戳看，錄製順序是 RPM → gear → Fuzzy → DoS，後段緊接在 DoS 之後（只隔 22 秒），可能是 DoS 那次攻擊結束後繼續錄的部分。前段長度 32–41 分鐘，符合網頁說的「每個檔案 30–40 分鐘」。

**S4、S5 要處理**：

- 切時間格前，要先在空檔處把檔案切開，否則空檔會變成幾千秒的空白格。
- 共用後段只能算一次。不能照時間比例切每個檔案的最後一段當測試資料，否則四台車和測試集會拿到同一段資料。

### 其他觀察

- 偽造攻擊（gear、RPM）用的是車上原本就有的 ID。在「每個 ID 一個通道」的表示裡，看不到新的 ID，只看得到那個 ID 的訊息數變多。
- 正常訊息裡的 ID 數量：Fuzzy 檔有 38 個，DoS、gear、RPM 各 26 個，正常檔 27 個。Fuzzy 多出來的 ID 是怎麼來的還沒查，S4 再看。
