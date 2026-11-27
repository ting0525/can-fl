# 文獻調查：基礎模型做入侵偵測用什麼指標；ROAD 被怎麼用（2026-11-16）

使用者（11/16）：「1. 現在用 foundation model 做 IDS 的論文都用甚麼指標來評估 2. 現在用 ROAD 資料集的論文都是拿甚麼資料來做甚麼事情，有沒有人是注入攻擊跟偽裝攻擊都偵測的」

做法：兩個代理分頭調查，各自讀全文、逐篇標核對程度（全文／只看摘要）；附錄 A、B 是它們的完整表格（英文）。延續 `docs/lit-survey-20261107-road.md`（11/07）。Claude 抽查了幾個關鍵說法：LAnoBERT 在測試集挑最佳 F1 的門檻（原文 p.11「The best F1 score threshold cannot be determined in advance」）、CAN-ODTL 的設定跟 11/07 的紀錄一致。

## 問題 1：基礎模型做入侵偵測的論文用什麼指標（附錄 A）

31 篇讀過全文（CAN／車內 13 篇、其他入侵偵測 14 篇、日誌和時間序列 4 篇），5 篇只看摘要不計。

| 指標 | 幾篇報（31 篇裡） | 備註 |
|---|---|---|
| F1 | 24 | 只有 6 篇講清楚是 macro、weighted 還是只算攻擊類 |
| Recall | 21 | |
| Precision | 20 | |
| Accuracy | 18 | |
| 模型大小／參數量 | 14 | |
| 推論時間 | 11（另 5 篇部分） | 在邊緣裝置上量的只有 2 篇：Fed-CALiBER（Raspberry Pi 5，每筆 3–4 ms）、Adjewa（Raspberry Pi 4，每筆 0.45 s） |
| 誤報率（FPR／FAR） | 7 | CAN 論文只有 3 篇 |
| 混淆矩陣 | 7 | |
| AUROC | 6 | CAN 論文只有 Bi-GPT、CC-IDPS |
| AUPRC | 1 | |
| 平衡準確率 | 1 | |
| MCC | 0 | |
| 聯邦學習的通訊量 | 7 篇聯邦論文裡 1 篇 | |

**重點**：

1. **訓練方式決定用什麼指標**。8 篇只用正常資料訓練的，**沒有一篇報 Accuracy**，用的是 F1、誤報率、AUROC。23 篇監督式（或提示、弱標籤）的都報 Accuracy／Precision／Recall／F1，其中只有 3 篇報誤報率、3 篇報 AUROC。Jiao 2025（你的架構參考）屬於後者。
2. **門檻很少交代**。13 篇沒寫（隱含 softmax 0.5）；4 篇在測試集上挑（LAnoBERT 取最佳 F1、MOMENT、Tri-LLM、Bi-GPT）。**只有 PLM-NIDS 用正常驗證資料的分位數（第 95 百分位）定門檻；沒有一篇 CAN 論文這樣做**。我們用第 99 百分位，做法比多數論文嚴格。
3. **蒸餾的論文**（LSF-IDM、KDBC、CANMentor）老師都是監督式，都報 Accuracy／Precision／Recall／F1 和模型大小。**沒有人把只用正常資料訓練的老師的異常分數蒸餾給學生**。
4. **你的老師的做法在 CAN 上沒有前例**：沒有一篇從公開的預訓練權重開始、只用正常 CAN 做遮蓋填空適應、直接用它的分數。有 4 篇先在正常 CAN 上預訓練、再用標籤微調；2 篇只用正常資料，但都是從零訓練。
5. 你借用分數算法的兩篇：CAN-BERT 只報 F1、LogBERT 只報 P／R／F1；LAnoBERT 另外報 AUROC，理由是最佳 F1 跟門檻有關。

**對你的建議**：主表報 Accuracy／Precision／Recall／F1（對齊 Jiao 和多數基礎模型論文）＋ **誤報率、AUROC**（只用正常資料訓練的論文都報）＋ 門檻規則；學生另外報模型大小、推論時間（最好在樹莓派上）、聯邦的通訊量。MCC、平衡準確率只有很少論文報，放補充。

## 問題 2：ROAD 被誰用、用了什麼、做什麼（附錄 B）

19 篇（列）讀過全文，9 篇只看摘要或程式說明。

| 問題 | 篇數 |
|---|---|
| 用偽裝攻擊的檔 | 13（**只用偽裝的 8 篇**） |
| 用注入（targeted ID）的檔 | 7（只用注入的 3 篇） |
| 用 Fuzzing | 8 |
| **注入和偽裝都用、而且分開報數字** | **4**（CAN-ODTL、Guerra、Koltai、MOO-IDS） |
| 用 Accelerator 的檔 | **0**（幾篇明說因為沒有標籤而排除） |
| 輸入是原始報文 | 12 |
| 輸入是解碼後的訊號（CAN-D） | 5 |
| 只用正常資料訓練 | 7 |
| 監督式 | 9 |
| 訓練和測試照錄製（檔）分開 | 6，**全部是只用正常資料的**；監督式的都隨機切（逐訊息或逐窗口） |
| 門檻在測試集上挑 | 2（Blevins、Koltai） |
| 門檻用另外的正常資料定 | 2（CAN-ODTL、CANShield 用正常訓練損失的分位） |

**做什麼事**：大多是二元偵測（窗口或逐訊息），少數做多類分類（Guerra、MOO-IDS、CANDOR 等）或整檔判定（Moriano 2022）。2025–2026 新增的大多是監督式、逐訊息隨機切分的論文（MOO-IDS、CANLP、CANDOR、LiPar、Aljabri 等）；只用正常資料的近期論文只有 Moriano 2026、Koltai、PIRD、Xiang。

### 有沒有人注入和偽裝都偵測？

| 論文 | 設定 | 注入 | 偽裝 | 限制 |
|---|---|---|---|---|
| **CAN-ODTL**（VehicleSec 2023） | 只用正常資料；門檻用另一份正常資料；照檔分；100 ms 窗口；**只看 ID** | F1 99.8–100% | F1 99.9–100% | 只有 5 個目標裡的 3 個（沒有相關訊號、冷卻液），**論文沒有說明為什麼**：§V-A（p.6）只寫「The attacks shown in Table I along with their masquerade versions are selected」，全文沒提到冷卻液、相關訊號（Claude 11/16 核對）；作者自己說偽裝抓得到是因為「時間不同步」（p.7），也就是 ROAD 偽裝版做法留下的時間痕跡 |
| **Koltai 2026** | 只用正常資料；**門檻取測試集最佳 F1**；1 秒窗口 | MBA-OCSVM F1 96.32 | CANShield F1 65.69、CANet 15.57 | **注入和偽裝用不同方法**，沒有一個偵測器兩種都評 |
| **Guerra 2024**（CSCS'24） | 監督式＋SMOTE；逐訊息 80/20 | 多類 LSTM F1 0–0.67；每種攻擊一個二元模型 1.00 | 多類 0–0.86；二元 1.00 | 監督式；設定不同數字差很多 |
| **MOO-IDS**（Sci. Rep. 2026） | 監督式；逐訊息隨機 80/20 | F1 0.968 | F1 0.963 | 拿掉「100 ms 內同 ID 的次數」等特徵後掉到 0.36、0.34（代理推論：也是吃到偽裝版的時間痕跡） |

**結論：沒有一篇論文同時做到**「只用正常資料訓練、門檻不看測試標籤、讀內容和時間、5 個注入目標和 5 個偽裝目標分開報」。**這正是你的老師在做的事，是論文可以主張的空白。**

**偽裝版的時間痕跡**：兩個代理都提醒，偽裝攻擊抓得到可能是 ROAD 做偽裝版時刪報文留下的時間痕跡（CAN-ODTL 作者自己說的、MOO-IDS 的特徵消融）。**你已經做過這個對照**（2.2-10、2.2-11 L5）：老師拿掉間隔欄位後，Moriano 規則下偽裝攻擊 5 類平均是 **0.910**（完整的是 0.894），沒有變差，所以老師在偽裝攻擊上的優勢不是只靠時間痕跡。這點論文要寫，可以直接回應這類質疑。

## 要更正 11/07 的紀錄

- Koltai 2026 的出處：Semantic Scholar 寫的是 IEEE EuroS&PW 2026，11/07 寫的是 ACSW'26，還沒確認哪個對；引用前要核對。
- STATGRAPH：Semantic Scholar 列為 IEEE TMC。

## 沒核對到的

MDPI、ScienceDirect、IEEE Xplore 擋了抓取，所以 Xiang 2026（只核對到 Crossref 摘要）、Khreasat（Sensors 2026）、Array 2026 那篇「shortcut learning」等只看摘要，不要當關鍵論據。

---

## 附錄 A：基礎模型做入侵偵測的論文和指標（代理的完整表格，英文）

## Evaluation metrics in foundation-model / pretrained-LM intrusion and anomaly detection papers

Survey date: 2026-11-16. Scope: papers from 2021–2026 that use a foundation model, pretrained language model, LLM or time-series foundation model for intrusion or anomaly detection.

- **Papers read in full: 31.** 13 are CAN or in-vehicle and 18 are other kinds of IDS: 14 network, IoT, VANET or CPS papers and 4 log or time-series papers.
- **Abstract only: 5.** They are listed in the table but left out of every count.
- **Reference paper (Jiao et al., IEEE IoT-J 2025):** included as a reference row. The details come from the student's own earlier reading; this survey did not re-read it. Not counted.

How to read the table:
- A metric is listed only if numbers for it appear in a results table, figure or the results text. "Defined only" means the paper gives a formula but no values.
- "From scratch" means the model has a BERT or GPT architecture but was trained only on domain data, with no public checkpoint.
- "Public checkpoint" means the paper starts from released weights (BERT-base, LLaMA, Qwen, MOMENT and so on).

Sources: open papers come from arXiv HTML/PDF or publisher open access. Some papers were read from school-licensed copies in the local library, and only short facts were taken from them. "School-licensed" in the Verified column marks these.

---

### 1. Per-paper table

#### 1a. CAN / in-vehicle (13 full text, 2 abstract only)

| # | Paper (first author, year, venue, link) | Model and how it is used | Data | Training | Task | Metrics reported (where) | Efficiency / FL metrics | Threshold / decision rule | Verified |
|---|---|---|---|---|---|---|---|---|---|
| C1 | *Intrusion Detection Method Using Bi-Directional GPT for In-Vehicle CANs*. Nam, 2021, IEEE Access 9:124931–124944, [doi](https://doi.org/10.1109/ACCESS.2021.3110524) | Two GPT decoders (forward and backward) trained from scratch on CAN-ID sequences. Anomaly score = sequence negative log-likelihood. | Own recordings, 2020 Hyundai Avante CN7 (flooding, spoofing, replay, fuzzing) | Normal only | Anomaly score, then binary per sequence | TPR, FPR, ROC curves and AUC (Figs 8, 10). TPR at fixed FPR (Table 2). FNR and F-measure at FPR = 0.5% (Table 3). F-measure vs training length (Fig 12). | None: no latency, parameter count or memory | Says "prespecified threshold". Results are given at an FPR = 0.5% operating point taken from the evaluation ROC. No separate validation split is described. | Full text (Sec VI-A, Tables 2–3) |
| C2 | *CAN-BERT do it? CAN IDS based on BERT Language Model*. Alkhatib, 2022, IEEE/ACS AICCSA 2022, [arXiv:2210.09439](https://arxiv.org/abs/2210.09439) | BERT-style encoder (4 layers, d = 256) trained from scratch with masked-language-model (MLM) training on CAN-ID sequences | HCRL in-vehicle IDS challenge data. 3 cars; flooding, fuzzy, malfunction (Table I). | Normal only (MLM on normal sequences) | Binary per window (T = 16–256) | **F1 only** (Fig 6). Precision and recall are defined only (Sec V-C). | Parameter count, model size (MB), inference time 0.8–3.8 ms per sample on a Tesla V100S GPU (Table III) | A window is abnormal if a masked ID's true value is not among the top-5 predicted candidates (Table II, "# Candidates 5"). Mask ratio and number of heads were tuned on a validation set (Sec VI-A). | Full text |
| C3 | *CANBERT: A Language-based IDS Model for In-vehicle Networks*. Nwafor, 2022, IEEE ICMLA 2022 pp. 294–299, [author PDF](https://dipupo.github.io/pdf/CANBERT.pdf) | RoBERTa-style encoder trained from scratch. Byte-level BPE tokenizer, MLM (15%) on normal CAN, then supervised fine-tuning with a softmax head. | HCRL Car-Hacking (DoS, Fuzzy, RPM, Gear); 64/20/16 split | MLM on normal traffic, then supervised fine-tuning | Binary, one model per attack file | Accuracy, Precision, Recall, F1 per attack (Table II); averaging not stated. Accuracy vs GIDS (Table III). | None (trained on a Colab TPU; no inference time or parameter count) | Not stated (softmax) | Full text (Tables II–III) |
| C4 | *LSF-IDM: Automotive IDS with Lightweight Attribution and Semantic Fusion*. Cheng, 2023, preprint, [arXiv:2308.01237](https://arxiv.org/abs/2308.01237) | Public checkpoint: bert-base-uncased fine-tuned as the teacher. Knowledge distillation (soft labels with temperature) to a BiLSTM (and a DNN) student. | HCRL Car-Hacking (DoS, Fuzzy, Gear, RPM) | Supervised (binary labels) | Binary per attack type | ACC, PRE, RE, F1, **FNR, FPR** (Tables 5–6, Figs 7–8). F1/PRE/RE vs baselines (Table 7). Confusion matrix defined only (Sec 5.2). | No numeric latency or size (only asymptotic complexity; hardware: Tesla T4) | Not stated (softmax) | Full text (Sec 5.2–5.6) |
| C5 | *SecureBERT and LLAMA 2 Empowered CAN Intrusion Detection and Classification*. Li (Xuemei), 2025, IEEE T-ITS 26(10):15248 (arXiv 2311.12074) | Public checkpoints. Full fine-tuning of BERT-base (110M) and SecureBERT (123M). LoRA on LLaMA-2-7B (0.57% of parameters trained). Classification heads. | Car Hacking (70/30 split; training and validation on 1%/10% subsets), can-train-and-test | Supervised | Multi-class (normal plus attack types) | **Balanced accuracy**, PREC, DR (recall), **FAR**, F1 (Sec V; Tables V–XI). BA comparison (Fig 10). No plain accuracy. | Model parameter size (Table IV). Training time in minutes, and LLaMA inference about 8× slower than BERT, measured relatively on 2× RTX 3090 (Sec VII-B). | Not stated (softmax). Also shows that pretrained models with a head but no fine-tuning predict randomly (Sec VII-C). | Full text, school-licensed |
| C6 | *Efficient Intrusion Detection for IVNs Using Knowledge Distillation From BERT to CNN-BiLSTM (KDBC)*. Li (Sifan), 2025, IEEE TIFS 20:6398 | Pretrained BERT fine-tuned as a binary teacher. Response-based KD (KL divergence with temperature, α = 0.5) to a CNN-BiLSTM student. | TOW-IDS (automotive Ethernet/TSN), can-train-and-test, the two combined. Also a real-gateway test (InchTek A1000Plus). | Supervised | Binary | Accuracy, Precision, Recall, F1 (Sec V-B; Figs 8, 10; Tables III–V, VII). Confusion matrices (Figs 7, 9). | Model size in MB and parameter count (Table II: teacher 417.64 MB vs students 2.35 / 1.01 MB). No latency figure seen. | Not stated (sigmoid) | Full text, school-licensed |
| C7 | *A Cloud Collaborative-Based IDPS for IVN (CC-IDPS)*. Li (Sifan), 2025, IEEE TCCN 11(4):2768 | BERT-base with MLM pre-training on unlabeled CAN windows, then supervised binary fine-tuning in the cloud; the model is pushed to vehicles. Whether it starts from public BERT weights is not stated. | Car Hacking, Survival, own IVAD (Smart #1) | MLM on unlabeled data, then supervised fine-tuning | Binary, plus an unknown-attack test (Table VI) | Accuracy, Precision, Recall, F1, loss, **ROC-AUC** (Sec VI-B; Figs 8, 10, 13; Tables IV–VI) | Training/test time vs window size (Fig 12). Total vehicle-side test time 31 s (Table VIII; vehicles simulated as virtual machines). No per-sample latency. | Sigmoid to 0/1; cut-off not stated | Full text, school-licensed |
| C8 | *PA-JJAMA: An LLM Based IDS for CAN Bus Networks*. Quintano, 2025, IEEE MASS 2025 pp. 682–687, [NSF PAR](https://par.nsf.gov/servlets/purl/10651645) | Public checkpoints. SecureBERT (top layer fine-tuned). LLaMA-2-7B and LLaMA-3-8B with 4-bit quantization plus LoRA, answering in a "Yes – attack" / "No – Benign" format. LLaMA-3 is also prompted for reasoning. | Car-Hacking, per attack and on a balanced multi-attack set; 80/20 split | Supervised | Binary per attack; 5-class combined | Accuracy, Precision, Recall on single-attack sets (Table IV); **no F1**. 5-class: confusion matrices only (Fig 4). Explanations judged qualitatively (Fig 3). | Parameter counts in the text only. No latency or memory. | The model's generated label | Full text |
| C9 | *Fed-CALiBER: Federated Lightweight BERT IDS on CAN Bus*. Bimmo, 2025, IEEE Access 13, [doi](https://doi.org/10.1109/ACCESS.2025.3616784) | Lightweight BERT pre-trained from scratch with RoBERTa-style MLM on normal CAN. Then supervised fine-tuning through federated learning: Flower, FedAvg, 3 Raspberry Pi 5 clients, 1 local epoch per round, 2 cycles × 5 rounds. | Car Hacking, Hacking Challenge, Survival Analysis; one dataset per client (non-IID) | MLM on normal traffic, then supervised fine-tuning | Multi-class (Normal, DoS, Fuzzy, Spoofing) | Accuracy, **weighted** P/R/F1, per-class P/R/F1 (Tables 4–24). Confusion matrices (Figs 12–17). Cross-dataset generalization. | **Inference 3–4 ms per sample on Raspberry Pi 5.** CPU use and about 0.6 GB RAM. Model about 13 MB, which is also the payload per update. (Sec V-C, Table 11.) Fixed 10 rounds; no convergence curve. | Not stated (softmax) | Full text |
| C10 | *Good Enough to Learn: LLM-based Anomaly Detection in ECU Logs without Reliable Labels*. Bogdan, 2025, IEEE IV 2025, [arXiv:2507.01077](https://arxiv.org/abs/2507.01077) | Qwen2-architecture decoders (0.4B, 1.3B) and Mamba-130M trained from scratch on next-token prediction. Then LoRA (r = 64) with an entropy regularizer on noisy rule-based labels. Perplexity is the score. | One ECU's Ethernet/UDP logs (in-vehicle but not CAN) | Weak, noisy labels | Binary from perplexity | Next-token accuracy and perplexity (Tables I–III). Precision and Recall against rule-based labels (Table IV). Region-level recall (Sec IV-D). | Parameter counts stated. No latency. | A fixed perplexity threshold (value and how it was chosen not stated), plus a 3-consecutive-line filter | Full text |
| C11 | *CANMentor: A Large-Small Model Collaboration Framework for CAN Bus IDS*. Liu (Zhiquan), 2026, preprint, [arXiv:2611.07853](https://arxiv.org/abs/2611.07853) | Cloud LLM teacher (Qwen2.5-1.5B/7B, OPT-2.7B) with LoRA, a CAN-frame encoder and a classification head. Periodic KD from teacher logits to an on-vehicle BiLSTM under 1 MB. A WGAN-GP privacy proxy stands in for raw data. 5 non-IID local sets; no FL. | ROAD, HCRL Car-Hacking | Supervised | Multi-class | Accuracy, per-class and **macro** P/R/F1 (Tables IV–XI). Macro-F1 curves (Figs 4–5, 7). Row-normalised confusion matrix (Fig 6). Teacher accuracy (Table XII). Privacy bit-error rate (Table XIII). | Latency per windowed sample: student about 0.6 ms, generator 2.9–3.6 ms, teacher 27–34 ms (Table XIV; laptop with RTX 4060 and i7, not an edge device). Sizes in the text. | Argmax. A confidence threshold of 0.90 decides which samples go to the teacher; no method for choosing it is given. | Full text |
| C12 | *CANBERT+: An Optimized Multi-Layer BERT-Based IDS for CAN Bus*. Won, 2026, USENIX VehicleSec 2026, [link](https://www.usenix.org/conference/vehiclesec26/presentation/won) | BERT (hidden size 768) with multi-layer CAN input embeddings. MLM (15% of IDs) on benign CAN, then supervised binary fine-tuning with BCE. Small variants S-CANBERT+ and T-CANBERT+. | 8 public sets (2019 Challenge, ROAD, CanML, CSU, Car Hacking, M-CAN, B-CAN, Survival) | MLM on benign traffic, then supervised fine-tuning | Binary per message | **F1** as the main metric (Tables 4–7, 10; Figs 4–7). Accuracy only for logs with zero attacks (Appendix). P/R/F1 only in the ablation (Fig 8). | Parameters, model size, checkpoint size, memory, 0.19–0.23 ms per message on a GTX 1080 Ti (Table 9; Secs 6.7–6.8). Jetson only discussed. | Not stated (classification head; Sec 4 argues that direct classification needs no post-hoc threshold) | Full text (Sec 6) |
| C13 | *CAN-QA: A Question-Answering Benchmark for Reasoning over In-Vehicle CAN Traffic*. Chen (Jing), 2026, ICCCN 2026 (arXiv 2604.24935) | Prompting only: zero-shot, 5-shot, chain-of-thought (CoT) and few-shot plus CoT. 7–9B open LLMs: Qwen-2/2.5-7B, Llama-3.1-8B, InternLM-3-8B, Ministral-3-8B, GLM-4-9B, Foundation-Sec-8B. Plus a Qwen model-size study. | 33,128 QA pairs from Car Hacking windows, 10 categories | No task training | True/False and 4-way multiple-choice QA (not a detector) | **Accuracy only**: overall (Fig 3), per category (Fig 4), by prompting style (Fig 5), by model size (Fig 6) | None | Not applicable (answer string) | Full text |
| C14 | *IoV-BERT-IDS*. Fu (Meng-Yi), 2025, IEEE TVT 74(2), doi 10.1109/TVT.2024.3402366 | BERT pre-trained on CAN and traffic "byte sentences", then fine-tuned | CICIDS, BoT-IoT, Car-Hacking, IVN-IDS | Supervised fine-tuning (per the abstract) | Not stated | Not stated | Not stated | Not stated | **Abstract only** |
| C15 | *Evaluating Small Language Models for Intrusion Detection on Automotive Embedded Platforms*. Salah, 2025, ACM RACS, doi 10.1145/3769002.3769959 | MiniLM, DistilBERT and TinyBERT on CAN converted to text, run on an embedded board | Not seen | Not seen | Not seen | The abstract mentions accuracy, power and memory | Not seen | Not seen | **Abstract only** (publisher returned 403) |

#### 1b. Other IDS: network, IoT, VANET, CPS (14 full text, 2 abstract only)

| # | Paper | Model and how it is used | Data | Training | Task | Metrics reported (where) | Efficiency / FL metrics | Threshold / decision rule | Verified |
|---|---|---|---|---|---|---|---|---|---|
| O1 | *SecurityBERT: Privacy-preserving BERT-based lightweight model for IoT/IIoT*. Ferrag, 2024, IEEE Access, [arXiv:2306.14263](https://arxiv.org/abs/2306.14263) | BERT-style model (about 11.2M parameters) trained from scratch on hashed flow text, with a softmax head | Edge-IIoTset | Supervised | 15-class | Accuracy. Per-class P/R/F1 with **macro and weighted** averages (Table VI). Per-class ROC-AUC (Fig 7). Confusion matrix (Fig 8). | Model size. Inference time per sample on A100, T4, V100, TPU and Xeon CPU (Table VIII; 0.158 s on CPU). No edge device. | Not stated (softmax) | Full text |
| O2 | *Efficient Federated Intrusion Detection in 5G Ecosystem Using Optimized BERT-Based Model*. Adjewa, 2024, preprint, [arXiv:2409.19390](https://arxiv.org/abs/2409.19390) | BERT-base cut down to 4 layers and 4 heads, with byte-level BPE. Fine-tuned centrally and with FedAvg (3–10 clients, IID and Dirichlet non-IID). Post-training linear quantization. | Edge-IIoTset (80/20) | Supervised | 15-class | **Accuracy only** (Table V; Figs 5, 7–8). Confusion matrix only for the model before fine-tuning (Fig 4). | Model size before and after cutting and quantization (Fig 3). Inference: Quadro RTX 2.63 ms, Xeon 35.2 ms, i5 87.4 ms, **Raspberry Pi 4: 0.45 s** (Table VI). Training time vs number of clients (Fig 9). Accuracy over FL epochs and rounds (Figs 7–8). No communication bytes. | Not stated | Full text |
| O3 | *Privacy-Preserving Intrusion Detection in Software-Defined VANET using Federated Learning with BERT*. Ahsan, 2024, preprint, [arXiv:2401.07343](https://arxiv.org/abs/2401.07343) | Public checkpoint: bert-base-uncased for sequence classification, fine-tuned with FL weight averaging | VeReMi (VANET misbehaviour) | Supervised | Multi-class | Accuracy (Table 4, Fig 2). Per-class Precision, Recall, F1 and support (Table 5). | None | Not stated | Full text |
| O4 | *Towards Explainable NIDS using LLMs*. Houssel, 2024, IEEE/ACM BDCAT, [arXiv:2408.04342](https://arxiv.org/abs/2408.04342) | GPT-4 zero-shot. LLaMA-3-8B zero-shot and fine-tuned with KTO/ORPO. | NF-UNSW-NB15-v2, NF-CSE-CIC-IDS2018-v2 | Prompting plus preference fine-tuning | Binary | **Macro Precision and macro Recall only** (Tables 1–4) | Inference in µs per sample on an RTX 3090, and parameter counts (Table 5) | The model outputs "1" or "0" | Full text |
| O5 | *From Flows to Words: Can Zero-/Few-Shot LLMs Detect Network Intrusions?* Rehman, 2025, preprint, [arXiv:2510.17883](https://arxiv.org/abs/2510.17883) | Prompting only, no fine-tuning: Qwen2.5-3B/7B, Mistral-7B, TinyLlama-1.1B (4-bit) | UNSW-NB15, balanced subsets | No task training | Binary | Accuracy. Positive-class P/R/F1 and macro-F1 (Tables 1–2). Confusion matrices given in the text. | Latency described only qualitatively | **A threshold τ on p(attack), chosen on a development slice to maximize F1, then frozen** | Full text |
| O6 | *Lightweight LLMs for Network Attack Detection in IoT Networks*. Sudasinghe, 2025, ComComAp, [arXiv:2601.15269](https://arxiv.org/abs/2601.15269) | QLoRA (r = 16) on GPT-2, LLaMA-3.2-1B, Mistral-7B, LLaMA-3-8B. RAG zero-shot for classes not seen in training. | CICIoT2023 (24 seen and 10 unseen classes) | Supervised, plus RAG | Multi-class | Accuracy, P, R, F1 (Table VIII). Per-class with **macro and weighted** averages (Tables IX, XII). Top-3 retrieval recall (Table XI). | Trainable vs total parameters (Table VII). A "Runtime/s" column with no definition. | The model's generated label | Full text |
| O7 | *BERTector: Intrusion Detection Based on Joint-Dataset Learning*. Hu, 2025, preprint, [arXiv:2508.10327](https://arxiv.org/abs/2508.10327) | BERT (checkpoint not stated) with supervised fine-tuning, LoRA and a custom traffic tokenizer | NSL-KDD, KDD99, UNSW-NB15, X-IIoTID, and a mix of all four | Supervised | Not stated | Accuracy, P, R, F1 (Tables 2, 4, 5); averaging not stated | Training time (Table 5); tokenizer time only (Table 1) | Not stated | Full text (HTML) |
| O8 | *INERCIA: Cyberattack Detection through NLP using a Fine-Tuned LLM*. Domínguez-Jiménez, 2026, CEUR-WS Vol-4301 (project paper) | Pretrained T5, fully fine-tuned on flow statistics written as text | CIC-IDS2017, CSE-CIC-IDS2018, BCCC-CIC-IDS2017; 5-fold cross-validation | Supervised | Multi-class | Accuracy, P, R, F-score, **FPR, FNR** (Table 5). Confusion matrices mentioned. | Detection latency 0.032–0.037 s on a Xeon server (Sec 8.3) | Not stated | Full text of the project paper. Its results summarize an Applied Sciences 2025 paper that was not opened. |
| O9 | *FL-TFlow: Benign-Only Federated LoRA Tuning of SLMs for Edge Ransomware Detection*. Cruz, 2026, WGRS 2026 (SBC) | SmolLM-135M with LoRA (r = 16). FedProx, 50 clients, Dirichlet 0.5, 30 rounds. Score from top-k token prediction. | CIC-BCCC-NRC-Edge-IIoTSet-2022 (test: 639 ransomware vs 16,331 benign) | **Normal only (benign only)** | Anomaly score, then binary | F1 and **benign FPR** per round (Fig 3), vs top-k (Fig 4), and for flows vs 30 s windows (Fig 5). P/R defined only. | Per-round curves. Communication cost said to be reduced but not measured. Time-to-detection mentioned without numbers. | A flow is flagged if its score < β; how β was chosen is not stated. The "best round" is picked on the test results. | Full text |
| O10 | *HFL-FlowLLM*. Tian, 2025, preprint, [arXiv:2511.14199](https://arxiv.org/abs/2511.14199) | ChatGLM2-6B truncated to 18 layers, plus a classifier head. LoRA with a different rank per client in heterogeneous FL (10 clients, 10 rounds). | USTC-TFC2016, ISCX-Botnet2014, ISCX-VPN/Tor 2016, CSTNET2023. Mostly traffic classification. | Supervised | Multi-class | P, R, F1 (Tables II–III; averaging not stated). Precision vs Dirichlet α (Fig 5). Accuracy vs aggregation weights (Fig 6). | Trainable parameter counts (Fig 4). No communication bytes or latency. | Argmax | Full text |
| O11 | *PLM-NIDS*. Sharma, 2026, preprint, [arXiv:2606.00155](https://arxiv.org/abs/2606.00155) | RWKV causal LM (4.8M parameters). Phase 1: next-token training on benign Monday flows, with perplexity as the score (PLM-PPL). Phase 2: supervised fine-tuning (PLM-CLS). Whether it starts from public weights is not stated. | CIC-IDS2017 (15% test set, 410,591 flows) | Normal only (PPL variant); supervised (CLS variant) | Anomaly score / binary | **PR-AUC, ROC-AUC**, F1, P, R, FPR@95 (Table 3). ROC and PR curves (Fig 5). Confusion matrix (Fig 6). TPR/FPR vs threshold (Fig 7). Per-attack TPR (Fig 13). | Throughput about 4,500 flows per minute on an A100. Operation counts (Table 4). | **95th percentile of benign validation scores** (aiming for 5% FPR) | Full text. Table 3 gives FPR@95 = 0.769, while the text says FPR = 4.9%; the paper does not reconcile these. |
| O12 | *Attack Detection using Time Series Foundation Models*. Anand, 2026, preprint, [arXiv:2606.06347](https://arxiv.org/abs/2606.06347) | TimesFM zero-shot forecaster used as a residual generator, followed by a χ² detector | Simulated CPS (mass-spring system, IEEE 14-bus); not network traffic | Attack-free context only | Binary alarm | **False-alarm rate** (0.5% vs 2.8%). Alarm timelines (Figs 2, 4). Reconstruction error (Fig 3). TPR not given as a number. | None | **χ² quantile for a target false-alarm rate** (derived analytically, Prop. 1) | Full text |
| O13 | *Towards IDS for RPL-based IoT Networks using Foundation Models*. Lunderbye, 2026, preprint, [arXiv:2606.03530](https://arxiv.org/abs/2606.03530) | Public checkpoint: MOMENT (35.4M) with the backbone frozen and only a linear head trained (23k trainable parameters) | Cooja RPL simulation (Blackhole, DIS flooding, Worst parent, Local repair) | Supervised | 5-class per window | **Macro-F1** (Sec IV; Figs 3–4), by attack pattern and family, and for non-attack, transition and attack windows | Trainable vs total parameters. Training 311 s. **Inference 7.80 ms per window** on an unspecified "evaluation platform". | Argmax. The 0.30 majority threshold is only used to label windows. | Full text (4 pages) |
| O14 | *Tri-LLM Cooperative Federated Zero-Shot Intrusion Detection*. Jamshidi, 2026, preprint, [arXiv:2602.00219](https://arxiv.org/abs/2602.00219) | GPT-4o, DeepSeek-V3 and LLaMA-3-8B build semantic attack prototypes; the LLMs themselves are not trained. FL trains a projection model with trust-weighted aggregation. | No dataset named in the experiments section | Labelled seen attacks; zero-shot on unseen attacks | Zero-shot attribution by cosine similarity | Zero-shot detection **accuracy** 82.8% (Sec V-E). Statistics on embeddings, similarity and disagreement (Tables III–VI, VIII–IX). | LLM inference-latency statistics vs output token length (Fig 2, Table I). Trust-entropy and alignment convergence over rounds (Tables II, VII; Figs 3, 8). | τ* is the similarity threshold that maximizes accuracy on the plotted distribution (Fig 6). No separate validation split is described. | Full text |
| O15 | *IDS-Agent*. Li, 2024, NeurIPS 2024 workshop, [OpenReview](https://openreview.net/forum?id=iiK0pRyLkw) | LLM agent that calls ML classifiers as tools, with memory and RAG | ACI-IoT, CIC-IoT | Not seen | Binary plus explanation | The abstract gives F1 and zero-day recall | Not seen | Not seen | **Abstract only** |
| O16 | *MT-FBERT*. Tang, 2025, Future Internet 17(8):323, doi 10.3390/fi17080323 | BERT pretrained on unlabelled traffic, then federated fine-tuning that updates only the most significant neurons | Not seen | Not seen | Not seen | Not stated in the abstract | Not seen | Not seen | **Abstract only** (publisher returned 403) |

#### 1c. Log / time-series anomaly detection with BERT-style models or foundation models (4 full text)

These are the sources for the scoring approach. They are counted under "other IDS".

| # | Paper | Model and how it is used | Data | Training | Task | Metrics reported (where) | Efficiency / FL metrics | Threshold / decision rule | Verified |
|---|---|---|---|---|---|---|---|---|---|
| L1 | *LogBERT: Log Anomaly Detection via BERT*. Guo, 2021, IJCNN 2021, [arXiv:2103.04475](https://arxiv.org/abs/2103.04475) | 2-layer Transformer encoder trained from scratch. Objectives: masked log-key prediction and hypersphere-volume minimization. | HDFS, BGL, Thunderbird-mini | **Normal only** | Binary per sequence | Precision, Recall, F1 (Table 2). Ablation (Table 3). Sensitivity (Fig 4). | None | A key is anomalous if it is not in the top-g candidates. A sequence is anomalous if it has more than r anomalous keys. **g and r tuned on a small validation set** (Secs 3.3, 4.1). | Full text |
| L2 | *LAnoBERT: System Log Anomaly Detection based on BERT Masked Language Model*. Lee, arXiv 2021 (journal version 2023), [arXiv:2111.09564](https://arxiv.org/abs/2111.09564) | BERT-base configuration trained from scratch with MLM (20% masking) on normal logs; no log parser. Score = mean of the top-k masked-prediction errors, k = 5 (Sec 4.3.4, Eq 4). | HDFS, BGL, Thunderbird | **Normal only** | Anomaly score, then binary | **Best F1** and **AUROC** (Tables 3–4). P/R defined only. | No numbers (de-duplication for inference is described) | **Best-F1 threshold computed on the test set**. The paper says this explicitly and adds AUROC because F1 depends on the threshold (Sec 5.3). | Full text |
| L3 | *DP-FlogTinyLLM*. Thompson, 2026, preprint, [arXiv:2604.19118](https://arxiv.org/abs/2604.19118) | Public checkpoints with LoRA (r = 8): OPT-1.3B, Phi-1.5, TinyLlama-1.1B, DeepSeek-R1-Distill-Qwen-1.5B. FL with FedProx plus central differential privacy (ε = 10). | Thunderbird, BGL | Supervised | Binary per window | Accuracy, P, R, F1, **ROC-AUC** (Tables 4, 5, 8, 12–14). Per-round F1 (Table 10). | Trainable parameters and memory in MB (Table 3). Time per round (Tables 6–7). No communication bytes or inference time. | Not stated (softmax). The "best round" is reported on evaluation data (Tables 4, 12). | Full text |
| L4 | *MOMENT: A Family of Open Time-series Foundation Models*. Goswami, 2024, ICML 2024, [arXiv:2402.03885](https://arxiv.org/abs/2402.03885) | Time-series foundation model pre-trained by masked patch reconstruction. For anomaly detection: zero-shot and linear probing, with reconstruction MSE as the score. | UCR Anomaly Archive subset | Unsupervised (no labels) | Anomaly score | **Adjusted best F1** and **VUS-ROC** (Table 7; Sec 4) | None reported for anomaly detection | Adjusted best F1 is a best-over-thresholds F1 with point adjustment, so it is optimized against test labels; the paper defines it by citing earlier work. VUS-ROC does not depend on a threshold. | Full text |

#### Reference paper (not counted)

| Paper | Notes |
|---|---|
| Jiao et al., *Foundation-Model-Based Federated Learning for Intrusion Detection in Drone-Aided IIoT*, IEEE IoT-J 2025 (DOI 10.1109/JIOT.2025.3597349) | Cloud RoBERTa teacher, LSTM plus self-attention student, FL. Binary task. Metrics: Accuracy, Recall, Precision, F1, confusion matrix. From the student's own earlier reading; not re-read here. |

#### Checked and excluded

Each of these was checked in full text or by keyword scan of the local copy.
- **CANLP** (Balasubramanian, IEEE TDSC 2025): uses TF-IDF features, not a pretrained language model.
- **Foundation CAN LM** (Esashi, arXiv 2602.00866): a CAN foundation model, but its downstream tasks are collision detection and point of impact, not intrusion. It reports P/R/F1 with macro and weighted averages.
- **Zero-Trust Foundation Models** (IEEE IoT-J 2025): a survey or vision paper with no IDS experiments.
- **No FM teacher found** (no BERT, GPT, LLM or foundation-model terms beyond citations): MKF-ADS (TVT 2025), TinyCAN-IDS, the ICCCN 2026 distilled-decision paper, the WCNC 2026 lightweight distillation paper, Sentinel, FedTransKD-IDS (its "pretrained model" is RF or XGBoost), FLEKD, Alruwaili 2026.
- **Not verified:** CANalyze-AI (Inscrypt 2026, LoRA plus 4-bit GPT-2 on CAN). Only a search snippet was found; the publisher page needs a login.

---

### 2. Frequency summary (full-text papers only)

Counts: CAN / in-vehicle n = 13 (C1–C13). Other IDS n = 18 (O1–O14 and L1–L4). Total n = 31.

- **✓** means numeric values are reported.
- **(+k)** means k more papers report the metric only partially. The per-paper notes are in the appendix.

| Metric | CAN / in-vehicle (n = 13) | Other IDS (n = 18) | Total (n = 31) |
|---|---|---|---|
| Accuracy | 8 (+1) | 10 | 18 (+1) |
| Precision | 9 (+1) | 11 | 20 (+1) |
| Recall / TPR / DR | 10 (+1) | 11 | 21 (+1) |
| F1 / F-measure | 10 | 14 | 24 |
| ↳ F1 averaging stated | macro: C11. weighted: C9 | macro: O5, O6, O13; macro and weighted: O1, O6; positive class: O5. Houssel gives macro P/R but no F1. | Stated in only 6 of 24 papers that report F1 (C9, C11, O1, O5, O6, O13) |
| FPR / FAR (or FNR alongside) | 3 (C1, C4, C5) | 4 (O8, O9, O11, O12) | **7** |
| AUROC | 2 (C1, C7) | 4 (O1, O11, L2, L3) (+1: MOMENT's VUS-ROC) | **6 (+1)** |
| AUPRC / AP | 0 | 1 (O11) | **1** |
| MCC | 0 | 0 | **0** |
| Balanced accuracy | 1 (C5) | 0 | **1** |
| Confusion matrix | 4 (C6, C8, C9, C11) | 3 (O1, O5, O11) (+2) | 7 (+2) |
| Latency / inference time / throughput | 4 (C2, C9, C11, C12) (+2: C5, C7) | 7 (O1, O2, O4, O8, O11, O13, O14) (+3) | 11 (+5) |
| ↳ measured on an edge device | **1** (C9, Raspberry Pi 5) | **1** (O2, Raspberry Pi 4) | **2** |
| Model size / parameters / memory | 6 (+2) | 8 | 14 (+2) |
| Energy / power | 0 | 0 | **0** (only the abstract-only C15 mentions power) |
| FL communication cost (bytes) | 1 of 1 FL paper (C9: about 13 MB model payload) | 0 of 6 FL papers (O2, O3, O9, O10, O14, L3) | **1 of 7** |
| FL convergence / per-round curves | 0 (+1: C9 fixed 10 rounds, results per cycle) | 4 of 6 (O2, O9, O14, L3) | 4 of 7 (+1) |

#### Split by training regime

Normal-only (anomaly-score) papers, n = 8: C1, C2, O9, O11, O12, L1, L2, L4.

| Metric | Normal-only (n = 8) | Supervised, prompting or weak labels (n = 23) |
|---|---|---|
| Accuracy | **0** | 18 |
| Precision / Recall | 2 / 3 | 18 / 18 |
| F1 | 7 | 17 |
| FPR / FAR | 4 (C1, O9, O11, O12) | 3 (C4, C5, O8) |
| AUROC | 3 (C1, O11, L2) (+1: L4 VUS-ROC) | 3 (C7, O1, L3) |
| AUPRC | 1 (O11) | 0 |

#### How thresholds were chosen (31 papers, one category each)

| Rule | Count | Papers |
|---|---|---|
| Implicit softmax/sigmoid output; threshold never stated | 13 | C3, C4, C5, C6, C7, C9, C12, O1, O2, O3, O7, O8, L3 |
| Explicit argmax or LLM-generated label; QA answer string | 7 | C8, C11, C13, O4, O6, O10, O13 |
| Fixed cut-off, choice not explained | 2 | C10, O9 |
| Chosen on a validation or dev split | 4 | C2 (top-5 candidates, hyperparameters on validation), L1 (g, r on validation), O5 (dev slice, maximize F1), **O11 (95th percentile of benign validation scores)** |
| Analytic target false-alarm rate | 1 | O12 (χ² quantile) |
| Chosen on the test or evaluation data | **4** | L2 (explicit best F1 on test), L4 (adjusted best F1), O14 (τ* maximizing accuracy), C1 (operating point FPR = 0.5% read from the evaluation ROC; no validation split described) |
| *Also:* "best FL round" picked on test results | 2 | O9, L3 |

---

### 3. Notable patterns

1. **Supervised foundation-model IDS papers report Accuracy, Precision, Recall and F1, and little else.**
   - 18 of the 23 supervised, prompting or weak-label papers report Accuracy.
   - Only 3 of those 23 report FPR (LSF-IDM C4, Li & Fu C5, INERCIA O8).
   - Only 3 report AUROC (CC-IDPS C7, SecurityBERT O1, DP-FlogTinyLLM L3).
   - On Car-Hacking, many supervised CAN papers report values at or near 1.00 (CANBERT C3, LSF-IDM C4, CANBERT+ C12 on several logs). These metrics barely separate the methods.

2. **Normal-only (anomaly-score) papers never report Accuracy. They are much more likely to report FPR and AUROC.**
   - FPR appears in 4 of 8 normal-only papers (Bi-GPT C1, FL-TFlow O9, PLM-NIDS O11, TimesFM O12).
   - AUROC appears in 3 of 8 (C1, O11, LAnoBERT L2), and MOMENT reports VUS-ROC.
   - Two of the papers whose scoring this thesis borrows report only threshold-dependent metrics: CAN-BERT (C2) and LogBERT (L1) report F1 or P/R/F1 only. LAnoBERT (L2) adds AUROC and says this is because best-F1 depends on the threshold.

3. **AUPRC and MCC are almost absent.**
   - AUPRC appears once (PLM-NIDS O11).
   - MCC never appears in the 31 full-text papers.
   - Balanced accuracy appears once (Li & Fu C5, which uses it in place of accuracy).
   - Among CAN papers, only Bi-GPT (C1) and CC-IDPS (C7) report ROC-AUC, and none reports PR-AUC.

4. **Thresholds are rarely justified, and 4 of 31 papers set them on test data.**
   - In 13 papers the decision rule is an implicit softmax or sigmoid cut-off that is never stated.
   - Test-set thresholds:
     - LAnoBERT (L2) explicitly computes best F1 on the test set, because "the best F1 score threshold cannot be determined in advance" when training only on normal data.
     - MOMENT (L4) uses adjusted best F1.
     - Tri-LLM (O14) picks τ* to maximize accuracy.
     - Bi-GPT (C1) reports results at an FPR = 0.5% operating point read from the evaluation ROC.
   - FL-TFlow (O9) and DP-FlogTinyLLM (L3) also choose the "best round" from test results.
   - **Only PLM-NIDS (O11) uses a percentile of normal validation scores (the 95th).** TimesFM (O12) sets the threshold analytically for a target false-alarm rate. No CAN paper in this set sets its threshold from a percentile of normal scores.

5. **Latency is often reported but almost never on edge hardware. Energy is never measured.**
   - 11 papers report some timing, plus 5 partially. Most measure on GPUs or servers: V100S (C2), GTX 1080 Ti (C12), a laptop RTX 4060 (C11), RTX 3090 (O4), A100 (O11), Xeon (O8).
   - Only two measure on an edge device:
     - Fed-CALiBER (C9): 3–4 ms per sample on a Raspberry Pi 5.
     - Adjewa (O2): 0.45 s per sample on a Raspberry Pi 4.
   - KDBC (C6) was deployed on a real in-vehicle gateway but reports only detection metrics there, not latency.
   - CC-IDPS (C7) gives total test time on vehicles simulated as virtual machines.
   - No full-text paper reports energy or power.

6. **FL papers almost never measure communication cost. About half show convergence.**
   - Of the 7 FL papers (C9, O2, O3, O9, O10, O14, L3), only Fed-CALiBER (C9) gives a payload size (about 13 MB per update, the same as the model file).
   - FL-TFlow (O9) says communication is reduced but gives no numbers.
   - Per-round or convergence results appear in Adjewa (O2), FL-TFlow (O9), Tri-LLM (O14) and DP-FlogTinyLLM (L3).
   - Fed-CALiBER (C9) runs a fixed 10 rounds and has no convergence curve. Ahsan (O3) and HFL-FlowLLM (O10) show neither.

7. **The distillation papers evaluate a supervised teacher and student with the same Accuracy/P/R/F1 metrics, plus model size.**
   - LSF-IDM (C4) adds FPR and FNR, and reports the teacher-student difference per metric (Table 5).
   - KDBC (C6) reports sizes: teacher 417.64 MB vs students 1–2 MB.
   - CANMentor (C11) adds macro-F1, latency for teacher and student, and a privacy bit-error rate.
   - None distils *anomaly scores* from a teacher trained only on normal data. In all three, the teacher is a supervised classifier.
   - In this set, no CAN paper combines all of the following, which is the thesis's teacher setup (unconfirmed for the 2 abstract-only CAN papers, C14 and C15):
     - a public pretrained checkpoint,
     - MLM adaptation on normal CAN only,
     - an MLM anomaly score with no supervised fine-tuning.
   - The CAN papers that do use normal-only MLM pre-training (CANBERT C3, CC-IDPS C7, Fed-CALiBER C9, CANBERT+ C12) all follow it with supervised fine-tuning. The CAN papers that are purely normal-only (CAN-BERT C2, Bi-GPT C1) train from scratch.

8. **F1 averaging is usually not stated.**
   - Of the 24 papers that report F1, only 6 say whether it is macro, weighted or positive-class:
     - macro: CANMentor C11, Rehman O5, Sudasinghe O6, Lunderbye O13
     - macro and weighted: SecurityBERT O1, Sudasinghe O6
     - weighted: Fed-CALiBER C9
     - positive class: Rehman O5
   - CANBERT+ (C12) points out a related pitfall: on test logs with zero attacks, P/R/F1 are undefined, so it falls back to accuracy for those logs.

#### Implications for the thesis's evaluation design

These follow from the gaps above.
- **Threshold-free metrics:** report AUROC and AUPRC for both the teacher's and the student's anomaly scores. Precedents: Bi-GPT C1, LAnoBERT L2, PLM-NIDS O11.
- **Operating point:** report TPR and FPR at a threshold fixed on normal validation data, for example a percentile of normal scores as in PLM-NIDS O11. Do not use best-F1 on the test set as the main number; give it only as an upper bound, as LAnoBERT L2 and MOMENT L4 do.
- **Comparability:** for comparison with the supervised CAN foundation-model literature (C3–C9, C11–C12), also give per-attack P/R/F1 and say which averaging is used.
- **Distillation:** report the teacher-student gap per metric, following LSF-IDM C4 (Table 5).
- **Efficiency:** report student size and per-message latency **on the target edge device**, which only C9 and O2 do. Report FL communication bytes per round, which only C9 does, and convergence over rounds. Energy would be new in this literature.

---

### Appendix: per-paper metric matrix used for the counts

✓ = numeric values reported. ◐ = partial (explained in the notes). Blank = not reported. "–" = not applicable (not an FL paper).

| # | Acc | P | R/TPR | F1 | FPR | AUROC | AUPRC | MCC | BA | CM | Latency | Size | Energy | Comm | Rounds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 Bi-GPT |  |  | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  |  |  | – | – |
| C2 CAN-BERT |  |  |  | ✓ |  |  |  |  |  |  | ✓ GPU | ✓ |  | – | – |
| C3 CANBERT | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  |  |  |  |  | – | – |
| C4 LSF-IDM | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  |  |  |  | – | – |
| C5 Li & Fu |  | ✓ | ✓ | ✓ | ✓ |  |  |  | ✓ |  | ◐ relative | ✓ |  | – | – |
| C6 KDBC | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  | ✓ |  | ✓ |  | – | – |
| C7 CC-IDPS | ✓ | ✓ | ✓ | ✓ |  | ✓ |  |  |  |  | ◐ total test time |  |  | – | – |
| C8 PA-JJAMA | ✓ | ✓ | ✓ |  |  |  |  |  |  | ✓ |  | ◐ nominal |  | – | – |
| C9 Fed-CALiBER | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ RPi 5 | ✓ |  | ✓ | ◐ |
| C10 Bogdan |  | ✓ | ✓ |  |  |  |  |  |  |  |  | ◐ nominal |  | – | – |
| C11 CANMentor | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  | ✓ | ✓ laptop GPU | ✓ |  | – | – |
| C12 CANBERT+ | ◐ zero-attack logs only | ◐ ablation | ◐ ablation | ✓ |  |  |  |  |  |  | ✓ GPU | ✓ |  | – | – |
| C13 CAN-QA | ✓ QA |  |  |  |  |  |  |  |  |  |  |  |  | – | – |
| O1 SecurityBERT | ✓ | ✓ | ✓ | ✓ |  | ✓ |  |  |  | ✓ | ✓ server | ✓ |  | – | – |
| O2 Adjewa | ✓ |  |  |  |  |  |  |  |  | ◐ untrained model only | ✓ RPi 4 | ✓ |  |  | ✓ |
| O3 Ahsan | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  |  |  |  |  |  |  |
| O4 Houssel |  | ✓ | ✓ |  |  |  |  |  |  |  | ✓ GPU | ✓ |  | – | – |
| O5 Rehman | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  | ✓ | ◐ qualitative |  |  | – | – |
| O6 Sudasinghe | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  |  | ◐ undefined runtime | ✓ |  | – | – |
| O7 BERTector | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  |  | ◐ tokenizer only |  |  | – | – |
| O8 INERCIA | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |  |  | ◐ mentioned | ✓ CPU server |  |  | – | – |
| O9 FL-TFlow |  |  |  | ✓ | ✓ |  |  |  |  |  |  |  |  |  | ✓ |
| O10 HFL-FlowLLM | ✓ | ✓ | ✓ | ✓ |  |  |  |  |  |  |  | ✓ |  |  |  |
| O11 PLM-NIDS |  | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  | ✓ | ✓ throughput | ✓ |  | – | – |
| O12 TimesFM CPS |  |  |  |  | ✓ |  |  |  |  |  |  |  |  | – | – |
| O13 Lunderbye |  |  |  | ✓ |  |  |  |  |  |  | ✓ | ✓ |  | – | – |
| O14 Tri-LLM | ✓ |  |  |  |  |  |  |  |  |  | ✓ LLM latency |  |  |  | ✓ |
| L1 LogBERT |  | ✓ | ✓ | ✓ |  |  |  |  |  |  |  |  |  | – | – |
| L2 LAnoBERT |  |  |  | ✓ |  | ✓ |  |  |  |  |  |  |  | – | – |
| L3 DP-FlogTinyLLM | ✓ | ✓ | ✓ | ✓ |  | ✓ |  |  |  |  |  | ✓ |  |  | ✓ |
| L4 MOMENT |  |  |  | ✓ adjusted best F1 |  | ◐ VUS-ROC |  |  |  |  |  |  |  | – | – |

---

## 附錄 B：ROAD 的使用者（代理的完整表格，英文）

## Who uses the ROAD dataset, how, and does anyone detect both injection and masquerade? (survey 2026-11-16)

Scope: papers that **run experiments on ROAD** (Verma et al., PLOS ONE 19(1):e0296879, 2024; arXiv 2012.14600; Zenodo 10462796).
Sources: Semantic Scholar citations of the PLOS paper (102 citing records; the arXiv record returns the same 102), web searches, the existing note `lit-survey-20261107-road.md` (rows marked "11/07"), and the local paper library.

Verification levels
- **full text**: I (or the 11/07 survey) read the paper; section/table given.
- **full text (school-licensed)**: read from the local library; only short facts are recorded.
- **abstract only**: only the abstract (or a code README) was read. Treat the numbers as claims.
- "not stated" = the paper does not say. Nothing below is guessed; inferences are marked "(inferred)".

Abbreviations: fab = targeted-ID fabrication/injection captures (correlated_signal, max_engine_coolant_temp, max_speedometer, reverse_light_off, reverse_light_on); masq = their masquerade versions; amb = ambient captures; acc = accelerator captures; N-only = trained on normal traffic only.

---

### 1. Table A: papers verified from full text

| # | Paper | ROAD data used | Input | Labels | Split / threshold | Task, unit | Key ROAD numbers | Injection AND masquerade? | Verification |
|---|---|---|---|---|---|---|---|---|---|
| A1 | Blevins et al., *Time-Based CAN Intrusion Detection Benchmark*, AutoSec 2021 ([arXiv 2101.05781](https://arxiv.org/abs/2101.05781)) | Train: 10 dynamometer amb captures (2 road amb not used). Test: 16 logs = 3 fuzzing + 13 fab. masq and acc listed but not used | Raw frames, same-ID inter-arrival times only | N-only | By capture (amb train / attack test); threshold = best F1 on test | Binary, per message | Binning F1 0.990; AUC-PR 82.2-87.6% | **Injection only** | full text, Table I p.3, Table II p.5 (local copy + 11/07) |
| A2 | Moriano, Bridges, Iannacone, *Detecting CAN Masquerade Attacks with Signal Clustering Similarity*, AutoSec 2022 ([arXiv 2201.02665](https://arxiv.org/abs/2201.02665)) | amb for reference; 13 masq captures | Decoded signals (CAN-D) | N-only | By capture | Binary, one decision per capture | F1 89.9-93.6%, FPR 13.64% | **Masquerade only** | full text, Table III p.6 (11/07) |
| A3 | Shahriar et al., *CANShield*, IEEE IoT-J 2023 ([arXiv 2205.01306](https://arxiv.org/abs/2205.01306)) | "3 hours for training, 30 minutes for testing", 5 masq types | Decoded signals (CAN-D), only the attacked + correlated signals | N-only | By capture; per-signal thresholds = percentile of normal training loss | Binary, 50-step windows | AUROC ≈ 1.00 (figures only, no table) | **Masquerade only** | full text, §V-A p.8, Table II, p.12 |
| A4 | Rajapaksha et al., *CAN-ODTL: Improving IVN Intrusion Detection Using On-Device Transfer Learning*, VehicleSec 2023 ([PDF](https://www.ndss-symposium.org/wp-content/uploads/2023/02/vehiclesec2023-23088-paper.pdf)) | Train: amb (3 M frames initial + 2 M streaming retrain). Test 7 captures: fuzzing; max_speedometer, reverse_light_on, reverse_light_off **fab and masq**. Correlated-signal, coolant, acc not used | Raw frames, **CAN ID sequence only** (GRU + attention predicts centre ID) | N-only | By capture; both thresholds from a **separate benign set** (0.001 quantile per ID; window threshold 0.04) | Binary, 100 ms windows | Per file F1 / FP / FN: fuzzing 100/0/0; speedometer fab 100/0/0, masq 100/0/0; RL-on fab 99.8/0.1/0, masq 99.9/0/0; RL-off fab 100/0/0, masq 100/0/0 | **Yes, separately per capture** | full text, §IV-C, §V-A-B, Table II p.7 |
| A5 | Wang et al., *StatGraph*, arXiv 2311.07056 (IEEE TMC per Semantic Scholar) | 5 masq classes | Raw IDs + bytes, graph | Supervised | Per message, not split by capture | Multi-class, per message | F1 0.933-0.996 per class ("Best Test Results") | **Masquerade only** | full text, Table V p.10 (11/07) |
| A6 | Guerra et al., *AI-Driven IDS on the ROAD Dataset*, CSCS '24 ([arXiv 2408.17235](https://arxiv.org/abs/2408.17235)) | All 11 labelled classes: fuzzing, 5 fab, 5 masq (Table 1); acc excluded (no labels). Use of amb captures not stated | Raw frames: ID + 8 bytes (DLC unavailable) | Supervised; SMOTE to 100k per class on train | 80/20; random vs by capture not stated | (a) multi-class on all logs merged (RF, LightGBM, LCCDE, LSTM); (b) **one binary model per attack type** (DCNN, TAN, LSTM); per frame | (a) LSTM mean F1 0.5963; LCCDE 0.3212. (b) LSTM F1 1.0000 on every fab and masq file | **Yes, separately** (see §2) | full text, §3.1, §5.1, Tables 6-7 |
| A7 | Moriano et al., *Evaluating lightweight unsupervised online IDS for masquerade attacks in CAN*, JISA 98:104392, 2026 ([arXiv 2406.13778](https://arxiv.org/abs/2406.13778)) | 1 amb capture (~1 h) for training; 13 masq captures | Decoded signals, interpolated to 100 Hz | N-only | By capture; AUC inside each attack capture, averaged per class (threshold-free) | Binary, windows 0.5-4 s | Best method, grid mean / grid best AUC: correlated 0.35/0.60, coolant 0.66/1.00, speedometer 0.49/0.62, RL-off 0.61/0.75, RL-on 0.59/0.69 | **Masquerade only** | full text, Table 2 p.15 (11/07) |
| A8 | Marfo, Moriano et al., *Detecting Masquerade Attacks in CAN Using Graph ML*, IEEE TIFS 20, 2025 ([arXiv 2408.05427](https://arxiv.org/abs/2408.05427)) | 5 masq classes | ID-transition graph (node2vec) + decoded-signal statistics | Supervised + SMOTE | Stratified 5-fold over (overlapping) windows, not by capture | Binary per class, windows 2-15 s | Best point AUC 0.99 (3-8 s); grid mean 0.94-0.96 | **Masquerade only** | full text, arXiv v2 Tables III, VIII (11/07) |
| A9 | Koltai, Ács, Gazdag, *CAN We Trust Your Results? A Cross-Dataset Study of Automotive IDS Evaluation*, EuroS&PW 2026 per Semantic Scholar (11/07 note says ACSW'26) ([arXiv 2606.30430](https://arxiv.org/abs/2606.30430)) | ROAD injection captures (for 3 raw-frame methods) and ROAD message-modification = masquerade captures (for 2 signal methods) | Raw frames (MBA-OCSVM, AssocRules, FlowNGram); decoded signals (CANShield, CANet) | N-only ("training exclusively on benign CAN traffic") | Attack captures pooled for testing (11/07 note); which ROAD benign captures feed training is not stated; **threshold = best-F1 point on the test set** | Binary, 1 s windows (attack if ≥1 attack frame) | Balanced acc / F1 / MCC (%). Injection: MBA-OCSVM 96.49/96.32/93.28, AssocRules 57.75/68.12/26.96, FlowNGram 55.60/63.30/11.61. Masquerade: CANShield 76.24/65.69/50.15, CANet 69.65/15.57/17.18 | **Yes, but with different methods for each** (see §2) | full text, §4.2, Table 3, Appendix (local copy) |
| A10 | Hegde et al., *PIRD: Behavioral Residualization for Unsupervised Intrusion Detection in Automotive CAN*, [arXiv 2608.05548](https://arxiv.org/abs/2608.05548) | 16 injection captures (fuzzing + fab); no masq | Raw frames → 14 per-ID statistics, residualised | N-only | Each capture calibrated on its own pre-injection normal segment | Per ID, windows of 30 frames | Recall 0.997-1.000 but FPR 0.020-0.053; F1 0.27-0.90; ROAD fuzzing F1 0.27 | **Injection only** | full text, Table VI (11/07) |
| A11 | Liu et al., *CANMentor*, [arXiv 2611.07853](https://arxiv.org/abs/2611.07853) | Fuzzing + 5 targeted classes "use the masquerade setting"; fab not reported; acc excluded | Messages as ID + payload + inter-arrival time | Supervised (LLM teacher, distilled to BiLSTM) | Disjoint temporal blocks ≈ 1/3 train, test, online; not by capture; Dirichlet α=0.5 non-IID over 5 vehicles | Multi-class, 64-message windows | Vehicle V4 macro-F1 0.778 → 0.969-0.972; V3 coolant F1 0.012 → 0.837-0.933 | **Masquerade only** (+ fuzzing) | full text, §V-A, V-B, Tables II, IV-VII |
| A12 | Hao et al., *MOO-IDS*, Sci. Rep. 16:27229, 2026 ([DOI](https://doi.org/10.1038/s41598-026-68795-x)) | Fuzzing, 5 fab, 5 masq + "Normal (attack free)" 24.1 M frames (Table 1); acc excluded (no labels) | Raw frames → [Δt, ID, DLC, IDF (same-ID count in 100 ms), D0-D7] + IDC (byte deviation from per-ID normal statistics) | Supervised; RBM data augmentation | Stratified random 80/20, then 8:2 train/val, 5-fold; per message | 4-class (normal / fuzzy / fab / masq), per message | Weighted F1 0.9907. Table 7 (augmented data): fab F1 0.9678, masq 0.9627, fuzzy 1.0. Table 6: fab 0.9982, masq 0.9848; **without IDF/IDC: fab 0.3633, masq 0.3376** | **Yes, separately** | full text, Eqs. 1-2, Datasets section, Tables 1, 5-7 |
| A13 | Hossain & Moriano, *Evaluating False Alarm and Missing Attacks in CAN IDS*, IEEE CSR 2026 ([arXiv 2602.02781](https://arxiv.org/abs/2602.02781)) | Fuzzing + 5 fab; benign = 1.50 M frames listed per attack type (Table I); masq and acc not used; use of amb captures not stated | Raw frames, 8 data bytes | Supervised | Random 70/30 per frame, class-stratified | Binary, per frame; adversarial FGSM/BIM/PGD | Clean MCC ≈ 0.908 (DT, RF, XGB), 0.907 ET, 0.845 DNN; e.g. PGD ε=5 FN-ASR on max-speedometer 0.19-0.53 | **Injection only** | full text, §III-D, III-E, IV-A, Tables I-VI |
| A14 | Balasubramanian et al., *CANLP*, IEEE TDSC 22(6), 2025 | ROAD: 218,756 normal + 18,080 masq frames; no fuzzing, no fab (Table II) | Raw frames: ID + char n-gram TF-IDF of payload | Supervised | Duplicates removed, classes undersampled, random 80/20 (+80:20 val) | Per frame classification | ROAD F1: DNN 0.997; SVM 0.982, RF 0.995, GNB 0.934 | **Masquerade only** | full text (school-licensed), Tables II, IV |
| A15 | Zhang et al., *LiPar*, IEEE T-ITS 26(12), 2025 (arXiv 2311.08000) | ROAD as second dataset; which captures not stated | not stated for ROAD | not stated for ROAD (supervised on Car-Hacking) | not stated; replayed on Jetson Orin Nano | not stated | ParNet P 84.12, R 82.10, F1 82.82, Acc 83.99, AUC 91.29 (%) | **unclear** | full text (school-licensed), §IV-F, Table VIII |
| A16 | Aljabri, Hamid, Mosli, *Lightweight and Adaptive Data-Driven IDS for Autonomous Vehicles*, IEEE T-ITS 26(2), 2025 | Fuzzing excluded; classes = benign + correlated signal, max speedometer, max coolant, reverse light (Fig. 5); fab vs masq not distinguished | not stated for ROAD | Supervised; random oversampling / SMOTE | 70/15/15 + k-fold; random vs by capture not stated | Multi-class; unit not stated | FPR 0.0003; other ROAD numbers only in a confusion-matrix figure | **unclear** (masquerade mentioned in text, not separated) | full text (school-licensed), §IV, Fig. 5 |
| A17 | Pasandi et al., *CANDOR*, J. Adv. Comput. Netw. 14(2), 2026 ([PDF](https://www.jacn.net/vol14/JACN-V14N2-300.pdf)) | Sample of 25,000 benign / 4,000 attack frames; which captures not stated (Table 1 lists fuzzing, fab, acc, masq as "in the release") | Raw frames: ID, Δt, payload (two branches) | Supervised | not stated | Multi-class per frame; payload-only PGD attack | Clean F1 0.657 (LSTM-IDS 0.632); 96.4% retained under PGD; **masquerade class F1 0.281** (LSTM-IDS 0.467, RF 0.473) | masq reported separately; fab not separately → **partial** | full text, §V-A, Tables 1-3, §V-G |
| A18 | Diez et al., *Event-Native Symbolic-Temporal Spike Encoding*, [arXiv 2609.15772](https://arxiv.org/abs/2609.15772) | "28 runs", 25.8 M messages, 3.06% attacks; which captures not stated | Raw frames (11-bit ID, 8-byte payload) | Labelled attack intervals used to fit the threshold on the training split | Run-level 60/10/30 (general method; ROAD-specific not stated) | Per message, rolling 50-message decision | J_hybrid 0.985, attack detection rate 1.000, FPR_event 0.015 | **unclear** | full text, §IV, §VI-A, Tables V, VII |
| A19 | Marfo et al., federated-learning client-selection papers (4): [arXiv 2501.15038](https://arxiv.org/abs/2501.15038) (ICNC 2025), [2503.15448](https://arxiv.org/abs/2503.15448) (CCGridW 2025), 2502.00036 and 2503.05700 (CCNC 2025) | "Correlated signal masquerade" only; "3 hours training, 30 minutes testing" | not stated | not stated | not stated | Generic MLP anomaly detection; ROAD used as a second dataset next to UNSW-NB15 | 2501.15038: acc 90.3%, AUC 0.88 (Table I); 2503.15448: acc 91.4% | **Masquerade only** | full text for 2501.15038 §V-A, Table I and 2503.15448 §V-A; abstract only for the two CCNC papers |
| — | Verma et al., PLOS ONE 2024 (the dataset paper) | — | — | — | — | — | No benchmark (p.25: out of scope) | — | full text (11/07) |

### 2. Table B: ROAD use confirmed only from abstract or code (not verified in full text)

| # | Paper | What the abstract / source says about ROAD | Labels | Key ROAD numbers | Injection AND masquerade? | Verification |
|---|---|---|---|---|---|---|
| B1 | Xiang, Yang, So, *Target-Adaptive CAN IDS ... Empirical Block-Rank Calibration*, Electronics 15(20):4865, 2026 ([DOI](https://doi.org/10.3390/electronics15204865)) | 12-dim residual features + Isolation Forest + block-level calibration on "trusted target-normal commissioning data"; ROAD used to repeat the procedure with new target-specific models | N-only | AUPRC 0.503; split-level recall 0-0.571 | not stated | abstract only (publisher page blocked) |
| B2 | Peng et al., *TEV-IDS*, VTC2026-Spring ([DOI](https://doi.org/10.1109/VTC2026-Spring68026.2026.11757317)) | Trained on CAN-MIRGU (file-level splits); ROAD = cross-domain test with few-shot target calibration | Supervised + few-shot labelled calibration | macro-AUC > 0.924 | not stated | abstract only |
| B3 | Gong et al., *TCT-IDS*, ICCET 2026 ([DOI](https://doi.org/10.1109/ICCET70051.2026.11659001)) | Evaluated on Car-Hacking and ROAD; threat model names replay, fabrication, masquerade | Supervised (inferred: classifier) | No ROAD number in the abstract | not stated | abstract only |
| B4 | Agbo et al., *Hybrid-CNN IDS*, IEEE IoT-J 2025 ([DOI](https://doi.org/10.1109/JIOT.2025.3582118)) | "physically validated fuzzing and targeted CAN ID attacks" | Supervised (inferred: classifier) | Acc 99.73%, MCC 0.9401, FPR ≤ 0.00045, FNR ≤ 0.00047; 0.535 ms per frame | masq not mentioned | abstract only |
| B5 | Agbo et al., *Optimized DL-based IDS for Connected Vehicles*, SAT-CPS@CODASPY 2025 ([DOI](https://doi.org/10.1145/3716816.3727970)) | ROAD; class weighting for "rare attack categories"; 307,838 test samples | Supervised (inferred) | Acc 97.85%, **MCC 0.6973**, avg FPR 0.0036 | not stated | abstract only (ACM blocked) |
| B6 | Al-Jarrah et al., *Comparative Evaluation of ML-Based CAN IDS*, ICICS 2023 ([DOI](https://doi.org/10.1109/ICICS60529.2023.10330534)) | GaussianNB, KNN, DT, RF, LSTM, CNN on ROAD; fuzzing, targeted ID and masquerade attacks | Supervised (inferred from model list) | "high accuracy" (no number) | possibly yes; separate reporting unknown | abstract only |
| B7 | Le et al., *Multi-classification IVN IDS ... time-embedded transformer with autoencoder*, Knowl.-Based Syst. 299:112091, 2024 ([code](https://github.com/d41sys/CAN-AE-Transformer-IDS)) | README: separate pipelines for `road_fab` and `road_mas`, window 15, stride 15 | Supervised multi-class (folder names "multi") | not obtained | likely both, as separate experiments; numbers not seen | code README only |
| B8 | Rajapaksha et al., *CAN-CID* (CyCon 2022, [DOI](https://doi.org/10.23919/CyCon55549.2022.9811048)) | Same ID-context model family as A4 | N-only | As re-run in CAN-ODTL Table II: F1 99.1-100% on the 7 files, incl. 3 masq | Yes (per CAN-ODTL Table II) | own paper not read; numbers secondary |
| B9 | Cheng et al., *MKF-ADS*, IEEE TVT 2025 | ROAD only as prediction-curve figures | — | No numbers | — | full text (school-licensed), Fig. 14 (11/07) |

**Not added (ROAD use unconfirmed)**: Sharmin et al. ICSCA 2023 (repository abstract says 4 statistical + 2 ML IDS on ROAD; full text not reachable); DESC-IDS FGCS 2023; Alqahtani & Kumar 2022 "IDS-IVN" (search snippet only); Khreasat & Villarrubia González, Sensors 26(10):2964, 2026 (graph-topology features, Car-Hacking + ROAD per search snippet; MDPI blocked); Guang et al. IEEE IoT-J 2026 ("two public datasets", not named in abstract); Swessi & Idoudi AINA 2022 (fuzzing, per a table in Sharmin 2024); KG-ID, XIPHOS, King BigData 2024, ACHILLES, Shortcut-learning (Array 2026), MSTE-CAN (datasets not named in reachable sources).

**Checked and excluded (no ROAD experiments)**: TAN (Nguyen et al., IEEE Access 2023, Car-Hacking only); Rai et al. Sci. Rep. 2025; Hespeler et al. arXiv 2506.12183 (ROAD only in related work); can-sleuth (Kidmose); Kim et al. Sensors 2025; Li et al. Sensors 2025; CITA, TISIC, CAN-SAFE, EDESC-IDS, the eSmarTA paper (other datasets in their abstracts).

---

### 3. Who detects BOTH injection (fabrication) and masquerade attacks?

Only four papers report **separate** numbers for ROAD fabrication and masquerade from full text. A fifth, CAN-CID, has numbers only as a baseline inside CAN-ODTL. Two of them train on normal traffic only.

| Paper | Setting | Injection result | Masquerade result | Caveats |
|---|---|---|---|---|
| **CAN-ODTL** (A4), VehicleSec 2023 | N-only (ambient); **thresholds from a separate benign set**, not from test labels; by capture; 100 ms windows; ID sequence only | F1 99.8-100%, FP 0-0.1% (speedometer, RL-on, RL-off fab; fuzzing 100%) | F1 99.9-100%, FP 0% (same 3 targets, masq) | Only 3 of 5 targets (no correlated-signal, no coolant). An ID-only model catches masquerade; the authors attribute it to "time synchronization mismatch" (p.7), i.e. the post-processing artifact of ROAD masquerade |
| CAN-CID (B8), CyCon 2022 | Same as above (baseline in CAN-ODTL) | F1 99.4-100% | F1 99.1-100% | Numbers secondary (CAN-ODTL Table II) |
| **Koltai et al.** (A9), 2026 | N-only; **threshold = best F1 on the test set**; 1 s windows; test captures pooled | MBA-OCSVM F1 96.32 (raw frames); AssocRules 68.12; FlowNGram 63.30 | CANShield F1 65.69 (AUC 75.3% per 11/07); CANet 15.57 (signals) | **Different methods for each attack family**; no single detector is scored on both. Table 4 per-family numbers are pooled across datasets, not ROAD-only |
| **Guerra et al.** (A6), CSCS '24 | Supervised + SMOTE; 80/20 (random vs by capture not stated); per frame | Multi-class LSTM F1: corr 0.668, coolant 0.000, speedo 0.103, RL-off 0.320, RL-on 0.566. Binary LSTM: 1.000 for all 5 | Multi-class LSTM F1: corr 0.000, coolant 0.857, speedo 0.647, RL-off 0.369, RL-on 0.207. Binary LSTM: 1.000 for all 5 | Binary models are trained per attack type (one model per file group); multi-class collapses. Shows that the setting decides the number |
| **MOO-IDS** (A12), Sci. Rep. 2026 | Supervised; stratified random 80/20 per message; RBM augmentation | F1 0.968 (Table 7) / 0.998 (Table 6) | F1 0.963 (Table 7) / 0.985 (Table 6) | Without its IDF (same-ID count in 100 ms) and IDC features: fab 0.363, masq 0.338. A frequency feature lifting masquerade fits the ROAD masquerade timing artifact; the paper does not discuss this |

Partial or unclear:
- CANDOR (A17): masquerade F1 0.281 is reported alone; fabrication not separated; supervised; split not stated.
- Le et al. KBS 2024 (B7): separate fab and masq pipelines in the code; numbers not seen.
- Al-Jarrah ICICS 2023 (B6): abstract names fuzzing, targeted ID and masquerade; separate reporting unknown.
- Aljabri T-ITS 2025 (A16): classes are per target signal; fab vs masq not distinguished.

**Bottom line for the thesis.** No paper trains on ambient data only, picks its threshold without test labels, uses payload and timing, and reports all 5 fab + all 5 masq targets separately. CAN-ODTL comes closest. It is N-only with a benign-set threshold and reports fab and masq separately, but it covers only 3 targets and uses IDs only. Koltai is N-only but uses a test-set threshold and different methods per family. Guerra and MOO-IDS report both, but they are supervised with per-frame random splits.

---

### 4. Patterns (Table A, 19 study rows; the 4 Marfo FL papers counted as one row)

| Question | Count | Papers |
|---|---|---|
| Use masquerade captures | 13 | A2, A3, A4, A5, A6, A7, A8, A9, A11, A12, A14, A17, A19 |
| Use targeted-ID fabrication captures | 7 | A1, A4, A6, A9, A10, A12, A13 (A16 unclear) |
| Use fuzzing | 8 | A1, A4, A6, A10, A11, A12, A13; A9 probably, via its injection set |
| Masquerade only | 8 | A2, A3, A5, A7, A8, A11, A14, A19 |
| Injection only | 3 | A1, A10, A13 |
| Both, reported separately | 4 | A4, A6, A9 (different methods), A12 |
| Decoded signals (CAN-D) | 5 | A2, A3, A7, A8 (with ID graph), A9 (signal methods only) |
| Raw frames | 12 | A1, A4, A5, A6, A9, A10, A11, A12, A13, A14, A17, A18 (A15, A16, A19 not stated) |
| Normal-only training | 7 | A1, A2, A3, A4, A7, A9, A10 |
| Supervised | 9 | A5, A6, A8, A11, A12, A13, A14, A16, A17 (A18 uses labels for the threshold; A15, A19 not stated) |
| Train/test separated by capture | 6 (+1) | A1, A2, A3, A4, A7, A10 (A10 also calibrates on each test capture); A9 is N-only but its ROAD benign source is not stated. So every by-capture paper is normal-only. **No supervised paper splits by capture**: they use random or stratified per frame/window (A5, A6, A12, A13, A14, A16), CV over windows (A8) or temporal blocks (A11) |
| Threshold chosen on the test set | 2 | A1, A9 (best F1); A10 calibrates on each test capture's own pre-attack segment |
| Threshold from separate benign data | 2 | A4 (separate benign set), A3 (percentile of normal training loss) |
| Use accelerator captures | **0** | A1 lists them but tests only the 16 fabrication logs; A6, A11, A12 state they are excluded for lack of labels; A17 lists them in its dataset table, use not stated |

Other observations
- Every supervised per-frame paper reports high F1 on masquerade (StatGraph 0.93-1.00, Guerra binary 1.00, MOO-IDS 0.96-0.98, CANLP 0.997). The N-only, by-capture signal methods score far lower (Moriano 2026 grid-mean AUC 0.35-0.66; Koltai's CANShield F1 65.7). The two exceptions are CANShield's own AUROC ≈ 1.00 (figures only) and CAN-ODTL's ID-only model at about 100%. That model's success is attributed to the post-processing timing artifact, so the 11/07 recommendation to add a "no inter-arrival field" ablation still stands. MOO-IDS's jump from 0.34 to 0.98 masquerade F1 after adding a 100 ms same-ID frequency feature is a second pointer in the same direction (my inference, not stated by the authors).
- 2025-2026 growth comes mostly from supervised, per-frame, random-split papers (MOO-IDS, Hossain & Moriano, CANLP, CANDOR, LiPar, Aljabri, Agbo ×2, TCT-IDS). N-only work on ROAD in 2025-2026: Moriano JISA, Koltai, PIRD, Xiang.
- MCC or F1 below about 0.7 shows up whenever ROAD is evaluated as one multi-class problem: Guerra multi-class 0.596, Agbo SAT-CPS MCC 0.697, CANDOR F1 0.657, Koltai CANShield F1 0.657.
