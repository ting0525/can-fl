# 2.3-15 學生雙頭融合修正（開發集）

紀錄：[2.3-15](../../docs/steps/2.3-15-student-fusion-qalign.md)。只用開發集，沒有載入測試集。

| 檔案 | 內容 | 產生方式 |
|---|---|---|
| `full-2.3-15.json` | 22 種融合規則的開發集成績（3 種子）、6 家族留一類（3 種子）、種子 0 的平手窗數 | `scripts/student_fm_fusion_3a.py`，主機二 GPU 0，2026-12-18 17:22，121 秒（驗證重跑） |
| `report-events-qalign.json` | 新融合 `q_align_max` 的事件層級誤報 | `scripts/student_fm_events.py`，主機二，2026-12-18 17:15 |
| `run.log` | 驗證重跑的工作紀錄 | `scripts/host2_job.sh` |

主要數字（main-M，3 種子平均）：

| 融合 | 看過的 macro10 | 偵測率 | 誤報率 | Moriano（開發 4 段） | 留一類 AUROC／偵測率 |
|---|---:|---:|---:|---:|---:|
| `pct_max`（原登記） | 0.99995 | 99.8% | 0.87% | 0.8216 | 0.9427／65.3% |
| `q_align_max`（採用） | 0.99994 | 99.8% | 0.90% | 0.9999 | 0.9429／65.3% |

sha256：
- `full-2.3-15.json` `aab84b9ef6340acfe388d987aef843acf11c8de77737fea540c0c0035317483d`
- `report-events-qalign.json` `f243842adf78f4d652324d617af486d45798acee9f51b8cde4d747f6dd034bd5`
