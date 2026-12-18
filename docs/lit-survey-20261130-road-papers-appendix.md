# 附錄：代理逐篇筆記（2026-11-30）

這是 [lit-survey-20261130-road-papers.md](lit-survey-20261130-road-papers.md) 的附錄。5 個代理分頭讀 ROAD 相關論文的原始筆記，英文，照原樣保留（只加了這段說明）。

- 代理 1：從引用句確認有用 ROAD 的 9 篇（ARGUS、XIPHOS、KG-ID、EDESC-IDS 等）
- 代理 2：預印本和原本只看摘要的 11 篇（PhantoMasq、CANBERT+、CAN-CID、Xiang 等）
- 代理 3：2022–2025 年引用 ROAD 的 12 篇，判斷有沒有用
- 代理 4：2026 年引用 ROAD 的 13 篇，判斷有沒有用（ACHILLES）
- 代理 5：沒確認的舊候選，以及沒引用 PLOS ONE 版的論文（MIDS、MR-TCN、ATHENA、Baldini 等）
- 最後一節（12/18 主對話補上，中文）：知識蒸餾的做法比較，CAN 入侵偵測、異常偵測、語言模型壓縮共 16 篇

筆記裡的 pdfs\... 路徑在主機一的 `C:\Users\tim\.kiro\sessions\road-cites\`，不進 repo。主對話核對過哪些數字，看主文件的「核對」欄。


---

<!-- agent1.md -->

# ROAD usage check: agent1 batch (9 papers)

Sources tried for every paper: OpenAlex (abstract, OA links, full-text flag), Semantic Scholar Graph API (OA PDF, external IDs), Crossref (reference lists, publisher links), Unpaywall, arXiv API and web search for preprints, GitHub for code. IEEE Xplore returned HTTP 502 to scripts (stampPDF, ielam AAM), TechRxiv and Authorea returned 403, the University of Pisa repository (IRIS) returned a Cloudflare 403 page, and Springer served a JavaScript challenge. The Semantic Scholar snippet search returned HTTP 429 for the whole session (one query was retried 40 times over about 19 minutes, and earlier attempts also failed), so no Semantic Scholar full-text snippets could be used. "S2 citation context" below means the context quoted in the task brief, which came from Semantic Scholar.

ROAD reference used for checking claims: Verma et al., PLOS ONE 19(1):e0296879, https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0296879 (Appendix 6.2: candump-format logs on can0 plus per-capture JSON metadata; Appendix 6.3: CAN-D DBCs generated from the 10 dynamometer ambient captures).

---

### ARGUS — Khan et al., IEEE Internet of Things Journal 2026
- Link: https://doi.org/10.1109/JIOT.2026.3732757 (IEEE Xplore article 11688056; pp. 57082–57103 per Crossref)
- Uses ROAD in its own experiments: yes. The abstract reports a detection AUROC "of 0.9998 (ROAD)" on three benchmarks "under leakage-free, group-disjoint splits" (abstract, via OpenAlex https://api.openalex.org/works/https://doi.org/10.1109/JIOT.2026.3732757). Crossref reference ref53 is the ROAD PLOS ONE paper.
- Verification: abstract only. Closed access (OpenAlex/Unpaywall), no arXiv preprint found. The abstract says the protocol code is public, but GitHub repository search found no repository.
- Other datasets in the paper: CIC-IoV2024 and the VeReMi extension (V2X). For VeReMi the abstract says a calibrated tabular ensemble is used instead of the sequence model.
- ROAD data used: not stated in the abstract (no information on which captures, attack types, or whether masquerade files are included).
- Method: a windowed sequence transformer with an energy head gives a calibrated score σ(E) in [0, 1]. A split-conformal Neyman–Pearson threshold on that score picks an action from a six-tier response ladder, so that the expected false-disrupt rate on benign windows stays ≤ a budget α. The detector is compressed with 2:4 sparsity plus INT8 and hardened by population-based adversarial co-training. The input representation (which CAN fields go into a window) is not stated in the abstract.
- Labels: not stated in the abstract. It compares against "the strongest deep and tree baselines", which hints at a labelled setup, but this is unconfirmed.
- Split and threshold: "leakage-free, group-disjoint splits" (abstract); the grouping key is not given. The response threshold comes from split-conformal calibration (by construction a held-out calibration split; the abstract does not describe it further), and the guarantee covers the benign-window false-disrupt rate under exchangeable traffic (abstract). The authors also say they "document and correct exact-duplicate leakage in a widely used CAN benchmark that inflates reported accuracy to 1.0" (benchmark not named in the abstract).
- Task and evaluation unit: window-level detection (AUROC) plus window-level response decisions (benign-window false-disrupt rate, attack-window miss rate) on replayed traffic.
- Key ROAD results: AUROC = 0.9998 (abstract). The abstract's other numbers (realised disruption 0.0100 at α = 0.01, miss rate 0.0009, 99.94% of attack windows suppressed or acted on, simulated collateral ≈ 0.066 of traffic) refer to "replayed traffic" without naming the dataset, so they cannot be attributed to ROAD.
- Efficiency / federated-learning details: about 0.80 ms per window on a commodity host (Apple M-series), roughly 17× the bus rate (abstract). No physical CAN bus or hardware-in-the-loop test, and no power or thermal measurement on an automotive MCU (abstract).
- Caveats: abstract-only evidence. The ROAD subset is unknown, and it is unknown whether injection and masquerade are separated. AUROC is threshold-free and says nothing about the operating point. The response-stage results come from an offline simulated effect model (the abstract states this), not from prevention on hardware.

### Stealthy-CAN (traffic prediction + weighted entropy) — Guang et al., IEEE Internet of Things Journal 2026
- Link: https://doi.org/10.1109/JIOT.2026.3717431 (IEEE Xplore article 11626112; pp. 46563–46591 per Crossref)
- Uses ROAD in its own experiments: yes (moderate confidence). The S2 citation context names the open-source datasets "Car-Hacking (CHK) dataset and the ROAD dataset". The abstract says the method is validated "through simulations on two public datasets and a real-vehicle experiment" (OpenAlex abstract). The Crossref reference list cites both the ROAD arXiv version (ref13) and the PLOS ONE version (ref30).
- Verification: abstract only (plus the S2 citation context). Closed access, no preprint found.
- Other datasets in the paper: Car-Hacking (CHK), plus the authors' own real-vehicle experiment.
- ROAD data used: not stated. The abstract targets "low-volume, stealthy targeted-identifier (ID) attacks", which matches ROAD's targeted-ID captures, but it does not say which targets or whether masquerade files are used.
- Method: a Transformer with modified attention predicts upcoming CAN data frames. Reconstruction-error outliers are turned into ID-wise entropy values, which are aggregated with ID weights into an anomaly score and combined with kernel density estimation (KDE) to decide on attacks (abstract). Input: CAN data frames (exact fields not stated).
- Labels: trained on normal traffic only ("requiring no prior knowledge of attack samples"; "Without any attack samples", abstract).
- Split and threshold: not stated; the decision uses KDE on the entropy score (abstract).
- Task and evaluation unit: not stated (the score is aggregated over IDs, which suggests windows of frames).
- Key ROAD results: none attributable to ROAD. Abstract (all datasets pooled, none named): 100% recall for non-stealthy attacks and over 99.98% precision for stealthy targeted-ID attacks.
- Efficiency / federated-learning details: none in the abstract.
- Caveats: the headline numbers mix datasets and are split by attack class (recall for one group, precision for the other), so neither is a full ROAD result. Recall for stealthy attacks is not given in the abstract.

### PMC-SPOR (open-set IDS) — Shao et al., IEEE SMC 2026
- Link: https://doi.org/10.1109/SMC63593.2026.11789135 (IEEE Xplore article 11789135; pp. 5834–5840)
- Uses ROAD in its own experiments: yes (moderate confidence). The S2 citation context says CHD is used for baseline evaluation and ROAD "to validate robustness under long-tailed and complex conditions". The abstract says PMC-SPOR does best "especially on long-tailed and complex in-vehicle datasets" (OpenAlex abstract). Crossref reference ref23 is the ROAD PLOS ONE paper.
- Verification: abstract only (plus the S2 citation context). Closed access, no preprint or code found.
- Other datasets in the paper: Car-Hacking (CHD).
- ROAD data used: not stated.
- Method: open-set recognition with Proto-Mahalanobis contrastive learning. Dual-stream mixed-sample routing builds soft-label supervision and pseudo-OOD samples without external outlier data, and a multi-scale chunked spatio-temporal attention module models local CAN patterns and long-range dependencies (abstract). Input representation not stated.
- Labels: supervised on the known classes; unknown (zero-day) attack classes are held out and must be rejected (open-set protocol, abstract).
- Split and threshold: not stated (which ROAD classes are "known" vs "unknown", and how the rejection threshold is set, are unknown).
- Task and evaluation unit: multi-class classification of known attacks plus rejection of unknown ones; the unit is not stated.
- Key ROAD results: none available.
- Efficiency / federated-learning details: none in the abstract.
- Caveats: no ROAD numbers can be extracted. Open-set results depend strongly on which classes are held out.

### Federated temporal-aware lightweight IDS — Alqahtani & Kumar, Multimedia Tools and Applications 2026
- Link: https://doi.org/10.1007/s11042-026-21937-9
- Uses ROAD in its own experiments: yes (low-to-moderate confidence). The S2 citation context names three benchmarks (HCRL Car Hacking, ROAD, CAN-MIRGU). The Crossref reference list includes the ROAD PLOS ONE paper (ref key 21937_CR31).
- Verification: snippet only. The publisher withheld the abstract from OpenAlex, Semantic Scholar and Crossref, the Springer page sits behind a JavaScript challenge, and no preprint was found.
- Other datasets in the paper: HCRL Car Hacking, CAN-MIRGU (citation context).
- ROAD data used: unknown.
- Method: from the title only, a hybrid deep-learning, temporal-aware, lightweight IDS trained with federated learning and privacy-preserving mechanisms. Input representation unknown.
- Labels: unknown.
- Split and threshold: unknown.
- Task and evaluation unit: unknown.
- Key ROAD results: none available.
- Efficiency / federated-learning details: not available. The number of clients, IID/non-IID split, aggregation rule, rounds and communication cost could not be checked.
- Caveats: everything beyond "uses ROAD" is unverified.

### XIPHOS — Jiang et al., IEEE Transactions on Information Forensics and Security 2025
- Link: https://doi.org/10.1109/TIFS.2025.3616624 (IEEE Xplore article 11187312; pp. 10419–10433). Code: https://github.com/wangkai-tech23/XIPHOS
- Uses ROAD in its own experiments: yes. The S2 citation context says it is evaluated on Car Hacking and ROAD. The authors' repository has a full ROAD pipeline: `dataset-IVN/ROAD-DEAL/` (preprocessed ROAD CSVs and graph-generation scripts), `GCL-master/graph-ROAD/`, `DHC-master/example_clear_ROAD_upgrade.py` with `results/results-ROAD.csv`, and ROAD versions of the baselines (DAGMM-ROAD, MSFlow-ROAD, MTGFlow-ROAD). Crossref reference ref18 is the ROAD PLOS ONE paper.
- Verification: code only (plus the abstract). The paper is closed and no preprint was found. The same group's STATGRAPH preprint (arXiv 2311.07056) uses ROAD masquerade, but its details are not carried over here.
- Other datasets in the paper: Car Hacking (CHD).
- ROAD data used (code): only the 13 masquerade captures, i.e. all five targets: `Deal_correlated_signal_attack_{1,2,3}_masquerade.csv`, `Deal_max_speedometer_attack_{1,2,3}_masquerade.csv`, `Deal_reverse_light_off_attack_{1,2,3}_masquerade.csv`, `Deal_reverse_light_on_attack_{1,2,3}_masquerade.csv`, `Deal_max_engine_coolant_temp_attack_masquerade.csv` (repo folder `dataset-IVN/ROAD-DEAL/ROAD_raw/`). The repo has no ambient, fuzzing, accelerator or non-masquerade targeted-ID files. "Normal" samples are the attack-free windows inside these captures (script `!generate ROAD nodes 400_5.py`).
- Method: each window of 400 consecutive messages becomes a directed graph. Nodes are arbitration IDs and edges link consecutive IDs (edge weight = transition count). A node vector is ID + 8 data bytes + 3 graph attributes: edge count, maximum edge weight (the script comment calls it "maximum degree") and node count (script header comment and code). Graph contrastive learning (mutual-information maximisation, abstract) is trained self-supervised on the training-split graphs (`load_data(dataset,'train')` in `GCL-master/graph-ROAD/graph_train_ROAD-upgrade.py`) and produces 64-d graph embeddings. A KitNET/Kitsune autoencoder ensemble then scores the embeddings by RMSE (`DHC-master`). Input: raw frames (ID, payload, ID order); the preprocessed CSVs have no timestamp column.
- Labels: unsupervised. The anomaly detector is fitted on embeddings of normal windows ("trained with the normally generated graph representations", `DHC-master/readme.txt`). Labels are used only for scoring.
- Split and threshold (code): for each target, recordings 1 and 2 go to train and recording 3 goes to test. The single coolant capture is split 80/20 in time order (`Slice = ['','train','train','test']` and the tag-5 block of the nodes script). A window counts as an attack if any of its 400 messages is an attack. In `example_clear_ROAD_upgrade.py` and `FeatureExtractor.py`, the normal-graph embedding file (`ROAD_64_embeds_400test0.csv`) is concatenated with the test embedding file and min-max scaled over the combined data. The first 143 rows are the KitNET grace period. The Gaussian threshold (mean + |Φ⁻¹(α)|·std, α = 0.13) is fitted on the RMSEs of the remaining normal-file rows, and those same rows are also part of the evaluated predictions. A second "single gauss" path (α = 0.01) fits per-feature thresholds on all but the last 1,498 rows and evaluates on the last 1,498 rows. How the α values were chosen is not documented.
- Task and evaluation unit: binary detection per 400-message window (graph).
- Key ROAD results: not available (paper closed). The code computes accuracy, macro-averaged precision and recall (`average='macro'`), F1 from macro P and macro R, and ROC-AUC on binary predictions.
- Efficiency / federated-learning details: the detection script profiles memory (`memory_profiler`, psutil), but no numbers are available.
- Caveats: masquerade-only (no fuzzing or injection captures). The 400-message windows are coarse, and windows are labelled attack if any message is an attack. Metrics are macro averages over the two classes. The graph split is by recording, which is good, but coolant uses a within-capture temporal split. In the released detection script the main threshold is fitted on normal-window scores that are also evaluated, and the min-max scaling uses test data. All details come from the code and may differ from the published paper.

### KG-ID — Sun et al., IEEE Transactions on Intelligent Transportation Systems 2025
- Link: https://doi.org/10.1109/TITS.2025.3530155 (IEEE Xplore article 10855355; pp. 4988–5000). Code: https://github.com/jingzhuwang/KG-ID
- Uses ROAD in its own experiments: yes. The S2 citation context says experiments are on X-CANIDS and ROAD. The Crossref reference list cites ROAD (ref41). The released training code reads `data/ambient/capture_metadata.json` and the listed `data/ambient/<capture>.log` candump files (`src/train/extractInfo.py`, `main()`), which is the ROAD release layout (ROAD paper, Appendix 6.2). It also decodes signals with a DBC (`data/DBC/anonymized.dbc`), consistent with ROAD's CAN-D DBCs (ROAD paper, Appendix 6.3).
- Verification: code only (plus the abstract).
- Other datasets in the paper: X-CANIDS (citation context); real-vehicle timing test on an XPeng car (abstract).
- ROAD data used: the code builds the knowledge graph from all ambient captures listed in the metadata file and runs detection on every file in `data/attacks_with_label/` (labelled candump lines). Which attack captures were used is not stated. The abstract reports detection of "fabrication, masquerade, and fuzzy attacks", which matches ROAD's targeted-ID injection, masquerade and fuzzing groups, but the paper text could not be checked.
- Method: an ontology-based knowledge graph (saved as Turtle) stores per-ID knowledge learned from normal traffic: DLC, constant bit patterns, DBC-decoded signal ranges and maximum change rates, signal correlations, and period/jitter. Detection checks each frame against these rules: unknown ID, DLC mismatch, bit-pattern violation, signal out of range, change-rate violation, correlation-direction violation, and inter-arrival time outside period ± 5% ± jitter (`alpha = 0.05` in `src/detect/detect.py`). Input: raw frames (ID, DLC, payload, timestamp) plus DBC-decoded signals.
- Labels: trained on normal traffic only (knowledge extracted from ambient captures; code).
- Split and threshold: training uses the ambient captures and testing uses the attack captures (code). Rule tolerances are fixed in code (timing α = 0.05; correlation support `MIN_SUPPORT` = 0.96 in `main()`, but the `extract_relation()` call is commented out in the released `main()`).
- Task and evaluation unit: per-frame (message-level) detection (`detect.py` flags each message).
- Key ROAD results: not available (paper closed).
- Efficiency / federated-learning details: detection time overhead of 0.031 ms in a real vehicle supported by XPeng (abstract). A C implementation of detection is in `src/detect/detect_c/`.
- Caveats: depends on a DBC. For ROAD this is the CAN-D reverse-engineered DBC, not an OEM file (inferred from the file name). The released code may not match the paper's configuration.

### CAN-GraphiT — Hasan et al., IEEE Access 2025
- Link: https://doi.org/10.1109/ACCESS.2025.3590241 (IEEE Xplore article 11083615; vol. 13, pp. 130015–130028; gold OA, CC BY)
- Uses ROAD in its own experiments: unclear (likely yes). The S2 citation context says it is evaluated on Car-Hacking, ROAD, CAN-MIRGU and CrySyS. The paper text could not be read to confirm. Its Crossref reference list includes the ROAD paper (ref38, DOI 10.1371/journal.pone.0296879), which shows that ROAD is cited but not how it is used.
- Verification: abstract only (OpenAlex abstract, plus the abstract and keywords from an archived copy of the IEEE page: http://web.archive.org/web/20260812100919/https://ieeexplore.ieee.org/document/11083615/). The full text was unreachable (IEEE 502; no Wayback copy of the PDF; no preprint or code found).
- Other datasets in the paper: Car-Hacking, CAN-MIRGU, CrySyS (citation context).
- ROAD data used: unknown.
- Method: graph features (from CAN ID sequences) and temporal features are fed to a transformer-based attention network (TAN) instead of an RNN (abstract). IEEE's auto-generated index terms on the archived page include "Directed Graph", "Clustering Coefficient", "Positional Encoding" and "Multi-head Attention Mechanism", which hints at directed ID graphs with graph statistics such as clustering coefficients. These terms are machine-generated, so treat them as hints.
- Labels: not stated in the abstract (IEEE index terms mention "Denial Of Service", "Spoofing Attacks" and "Types Of Attacks", which suggests a supervised attack classifier, unconfirmed).
- Split and threshold: unknown.
- Task and evaluation unit: unknown.
- Key ROAD results: none available. The abstract's headline "achieving 98.45% accuracy" does not say which dataset it is for.
- Efficiency / federated-learning details: none in the abstract.
- Caveats: the 98.45% cannot be assigned to ROAD.

### EDESC-IDS — Tan et al., Computers, Materials & Continua 2026
- Link: https://doi.org/10.32604/cmc.2026.075959 (CMC 87(2):42; PDF https://cdn.techscience.press/files/cmc/2026/TSP_CMC-87-2/TSP_CMC_75959/TSP_CMC_75959.pdf, CC BY)
- Uses ROAD in its own experiments: yes, as a secondary check. Section 5.3 (p. 19) says "similar experiments are conducted on the ORNL dataset [37], as shown in Table 6". Reference [37] (p. 24) is Verma et al., "A comprehensive guide to CAN IDS data and introduction of the ROAD dataset", PLoS One 2024;19(1):e0296879. So "ORNL dataset" = ROAD.
- Verification: full text (PDF above).
- Other datasets in the paper: HCRL Car-Hacking (DoS, Fuzzy, Spoofing Gear, Spoofing RPM), which is the main evaluation (Tables 2, 3, 5).
- ROAD data used: Table 6 (p. 19) has three rows: "reverse light on attack" (targeted-ID injection), "reverse light on attack masquerad[e]" (masquerade) and "reverse light off attack" (targeted-ID injection). The paper does not say which of the three recordings per target were used. No fuzzing, correlated-signal, speedometer, coolant, reverse-light-off masquerade or accelerator results. No ROAD preprocessing, sampling, sizes or split are described. Injection and masquerade are reported as separate rows.
- Method: a frame builder stacks tsl consecutive messages into a 2-D frame of width 11 (Sec. 4.3, p. 9). The HCRL entries are timestamp, CAN ID, DLC and 8 data bytes; the timestamp is replaced by a local average inter-arrival time Diff_i (Eq. 1), hex is converted to decimal and missing bytes are filled with "00" (Sec. 4.2, pp. 8–9). Frames are z-score normalised and fed to an extended convolutional autoencoder (dilated convolutions, adaptive hybrid pooling) jointly optimised with efficient deep embedded subspace clustering (EDESC) losses (Secs. 4.4–4.5). Input: raw frame fields plus a timing feature.
- Labels: no labels used in training. The ECAE is first trained on normal data by reconstruction, then the EDESC clustering stage is optimised on features of the attack datasets, which contain both normal and injected traffic (Algorithm 1, p. 8). The paper does not say how clusters are mapped to normal/attack.
- Split and threshold: HCRL uses a sequential sample of about 200k messages per attack file (Table 3) with an 80/20 train/test split, plus time-series cross-validation inside the training set (Sec. 5.1, p. 17). Normalisation is described as happening before the train/validation/test partition (Sec. 4.1, p. 8). For ROAD the paper only says "similar experiments", with no split, sample size or file list. There is no score threshold (cluster assignment). Hyperparameters were chosen by Bayesian optimisation (BAHO, Sec. 5.2, Table 4); the data used for tuning is not stated.
- Task and evaluation unit: binary detection per 2-D frame (window of tsl messages). A frame is labelled attack if any message in it is an attack (Eq. 5, p. 10). The value of tsl is not reported.
- Key ROAD results (Table 6, p. 19; no baselines on ROAD):
  - reverse light on (injection): ER = 4.00%, FNR = 4.00%, P = 96.34%, R = 96.00%, F1 = 96.02%
  - reverse light on (masquerade): ER = 1.10%, FNR = 1.30%, P = 98.70%, R = 98.7%, F1 = 98.70%
  - reverse light off (injection): ER = 2.20%, FNR = 2.00%, P = 98.10%, R = 98.00%, F1 = 98.10%
- Efficiency / federated-learning details: the ECAE has about 4,800 parameters (≈19 KB as float32) (Sec. 4.6, p. 15). Per-batch training and inference times against AttGRU and ConvGRU appear only as a figure, on HCRL (Fig. 10, Sec. 5.4). Federated learning is listed as future work only (Sec. 6).
- Caveats: only 3 ROAD cases (2 targets, 1 masquerade), with no protocol details, so the ROAD result cannot be reproduced or compared. Windows are labelled attack if any message is an attack. The clustering stage sees attack-containing captures during training. The test split is temporal within captures (HCRL), and ROAD's split is unknown. Eq. 28 defines FNR as FN/(TP+FN+FP), but the Table 6 values equal 1 − recall. The abstract's "above 97.79%" claim refers to HCRL only.

### CANini — Canino et al., IEEE Access 2025
- Link: https://doi.org/10.1109/ACCESS.2025.3561591 (IEEE Xplore article 10966837; vol. 13, pp. 73236–73260; preprint https://doi.org/10.36227/techrxiv.173747741.11174299/v1)
- Uses ROAD in its own experiments: unclear, probably no. The abstract describes analysis and a Decision-Tree IDS only on CANini, an augmentation of CAN-MIRGU, and the S2 citation context only describes ROAD. Weak extra evidence: OpenAlex's full-text index for this paper matches "ROAD", "Verma", "masquerade", "fuzzing" and "speedometer", but none of "dynamometer", "ORNL", "correlated", "coolant" or "ambient". Those words would normally appear if ROAD's captures were used. The index answers single-word presence only (multi-word probes behaved like word matches), so this is indirect.
- Verification: abstract only (plus OpenAlex full-text word probes). The full text was unreachable: IEEE 502; TechRxiv and the Pisa repository (https://hdl.handle.net/11568/1309792) returned 403.
- Other datasets in the paper: CANini (augmented CAN-MIRGU, real vehicle, several driving scenarios; abstract). The full text also mentions Car-Hacking and X-CANIDS (OpenAlex word probes), but in what role is unknown.
- ROAD data used: none found.
- Method: traffic characterisation (inter-frame arrival times and data-byte patterns) feeding a multiclass Decision Tree anomaly-based IDS, followed by a robustness analysis in which properties of the CAN traffic are manipulated (abstract).
- Labels: supervised multiclass Decision Tree (abstract).
- Split and threshold: unknown.
- Task and evaluation unit: unknown.
- Key ROAD results: none.
- Efficiency / federated-learning details: none in the abstract.
- Caveats: the ROAD-usage verdict rests on the abstract and indirect index probes. Confirm from the PDF if it becomes reachable.

---

## Other ROAD-using papers seen during the search (not in this batch)
- STATGRAPH: Effective In-vehicle Intrusion Detection via Multi-view Statistical Graph Learning (Wang, Jiang, Wang, Wu, Zhang), IEEE Transactions on Mobile Computing 2025, https://doi.org/10.1109/TMC.2025.3636517, preprint https://arxiv.org/abs/2311.07056. Uses ROAD masquerade attacks (arXiv HTML, Table V "Best Test Results of each method for different attacks in ROAD Dataset").
- CANMentor: A Large-Small Model Collaboration Framework for CAN Bus Intrusion Detection (Liu et al., incl. Heng Sun of KG-ID), arXiv preprint 2026, https://arxiv.org/abs/2611.07853. Uses ROAD fuzzing plus the masquerade versions of all five targets and excludes the accelerator captures (Sec. V-A1), with non-IID Dirichlet partitions over 5 vehicles.
- PIRD: Behavioral Residualization for Unsupervised Intrusion Detection in Automotive CAN Networks, arXiv preprint 2026, https://arxiv.org/abs/2608.05548. Evaluates on HCRL and ROAD (abstract).
- AI-Driven Intrusion Detection Systems (IDS) on the ROAD Dataset: A Comparative Analysis for Automotive Controller Area Network (CAN) (Guerra et al.), CSCS '24 (ACM Cyber Security in CarS Workshop), https://doi.org/10.1145/3689936.3694696. Identified from the code repository https://github.com/lorenzo9uerra/CAN-IDSs-on-the-ROAD.
- Transformer-based CAN IDS comparison on ROAD (encoder-only, decoder-only, encoder-decoder), described as an "FTC 2026 paper"; the title is not given. Code: https://github.com/Mohamedsaied8/Paper_FTC2026. Per the README it uses non-masquerade attacks, excludes accelerator, uses 64-frame windows and a stratified random 70/15/15 window split.

## Summary

| Paper | Uses ROAD? | Verification | Headline ROAD number |
|---|---|---|---|
| ARGUS (Khan et al., IoT-J 2026) | yes | abstract only | AUROC 0.9998 (abstract; ROAD subset unknown) |
| Stealthy-CAN entropy (Guang et al., IoT-J 2026) | yes (citation context + "two public datasets") | abstract only | none ROAD-specific; abstract pools datasets: 100% recall (non-stealthy), >99.98% precision (stealthy targeted-ID) |
| PMC-SPOR open-set (Shao et al., SMC 2026) | yes (citation context) | abstract only | none |
| Federated temporal-aware IDS (Alqahtani & Kumar, MTA 2026) | yes (citation context; ROAD in reference list) | snippet only | none |
| XIPHOS (Jiang et al., TIFS 2025) | yes (ROAD masquerade, all 5 targets, per code) | code only | none (paper closed) |
| KG-ID (Sun et al., T-ITS 2025) | yes (ROAD ambient logs + DBC in code) | code only | none (paper closed) |
| CAN-GraphiT (Hasan et al., IEEE Access 2025) | unclear (citation context says yes) | abstract only | none; the 98.45% accuracy headline is not tied to a dataset |
| EDESC-IDS (Tan et al., CMC 2026) | yes (secondary check, Table 6) | full text | F1 = 96.02% / 98.70% / 98.10% for reverse-light-on injection / reverse-light-on masquerade / reverse-light-off injection (Table 6, p. 19) |
| CANini (Canino et al., IEEE Access 2025) | unclear, probably no | abstract only (+ OpenAlex full-text word probes) | none |


---

<!-- agent2.md -->

# ROAD dataset usage: papers checked by agent 2

Scope: the 11 papers assigned in the task. "Injection" below means the ROAD targeted-ID injection captures (the dataset paper's "fabrication"/targeted ID attacks); "masquerade" means the 13 masquerade captures. Quotes are at most 30 words; everything else is paraphrased. All PDFs/HTML used are saved in `C:\Users\tim\.kiro\sessions\road-cites\pdfs\`. The Semantic Scholar snippet search returned HTTP 429 (rate limit) for the whole session, so it contributed nothing.

### PhantoMasq — Ameen et al., arXiv preprint 2026
- Link: https://arxiv.org/abs/2611.26094 (HTML https://arxiv.org/html/2611.26094, PDF https://arxiv.org/pdf/2611.26094); code https://github.com/nehal-vcu/PhantoMasq (ref. [24])
- Uses ROAD in its own experiments: yes. ROAD is the only dataset; §VI-B: "We use all ROAD masquerade captures" (13 captures), and §VIII states the evaluation "is restricted to the ROAD dataset".
- Verification: full text (arXiv v1 PDF, 19 Nov 2026, https://arxiv.org/pdf/2611.26094)
- Other datasets in the paper: none.
- ROAD data used: masquerade only. All 13 masquerade captures (correlated_signal ×3, max_speedometer ×3, reverse_light_off ×3, reverse_light_on ×3, max_engine_coolant_temp ×1). Benign windows come from a single ambient capture, the dyno drive (winter) capture, plus the before-attack and after-attack parts of each attack capture (§V-B, §VI-B). Fuzzing, targeted-ID injection and accelerator captures are not used. Signals are decoded with CAN-D (§V-C).
- Method: Each sliding window of ω frames becomes a message-sequence graph. Nodes are CAN IDs and directed edges are ID-to-ID transitions, weighted by how often the transition occurs in the window. Each node carries the mean and std of every decoded signal of that ID within the window, zero-padded to a common width (§V-B to §V-D). A 2-layer GCN (hidden size 64) with global mean pooling and a linear 2-class head classifies the graph (§VI-A).
- Labels: supervised (cross-entropy). Windows inside the published injection interval are labelled malicious. Windows from the benign-before and benign-after regions and from the ambient capture are labelled benign (§V-E).
- Split and threshold: The ambient capture and each of the three regions of every attack capture are split in time, first 70% of frames for training and last 30% for testing, before windowing. No frame appears in both sets (§VI-A). There is no validation set. Hyperparameters were fixed beforehand, training runs 30 epochs (Adam, lr 0.01, batch 64) and the final-epoch model is tested once (§VI-A). The metrics are threshold-free: AUC-ROC (primary) and AUC-PR (average precision). No operating threshold, F1, precision or recall is reported for PhantoMasq; F1 appears only in the related-work Table I. Grid: ω ∈ {50…400} frames, δ ∈ {50…ω}, 36 configurations per capture, 468 experiments, 5 seeds each, mean over seeds (§VII intro).
- Task and evaluation unit: binary (benign vs masquerade). The 468 capture × configuration experiments imply one model per capture and window configuration. Evaluation is per sliding window (graph-level). Per-type results average over that type's captures (§VI-B).
- Key ROAD results (mean AUC-ROC over the 36 configurations, §VII-A): correlated signal = 0.999, max speedometer = 0.988, reverse lights off = 0.913, reverse lights on = 0.888, max engine coolant = 0.831. This confirms the values given in the task.
  - AUC-PR (§VII-A): coolant = 0.218 against chance 0.054; correlated = 0.995 against chance 0.244.
  - AUC-ROC spread across configurations (§VII-A): correlated 0.006, speedometer 0.038, RL-off 0.073, RL-on 0.138, coolant 0.162.
  - Best configuration per attack, chosen retrospectively (Table III, AUC-ROC / AUC-PR / prevalence): correlated (ω 250, δ 100) 1.000 / 1.000 / 0.244; speedometer (150, 50) 0.999 / 0.997 / 0.310; coolant (400, 150) 0.889 / 0.299 / 0.053; RL-off (50, 50) 0.949 / 0.794 / 0.196; RL-on (250, 100) 0.936 / 0.808 / 0.237. The gain over the median configuration is +0.001 to +0.057 (§VII-B).
  - Comparison baseline (Table V, §VII-C): Marfo et al., IEEE TIFS 20 (2025), node2vec embeddings plus ensemble classifiers.
    - Correction to the task's premise: the baseline numbers were not re-run by the PhantoMasq authors. They are the sample-based results already contained in Marfo et al.'s released artifacts, on the same (ω, δ) grid.
    - AUC-ROC ranges, PhantoMasq vs Marfo: correlated 0.994–1.000 vs 0.600–0.840; speedometer 0.961–0.999 vs 0.520–0.700; coolant 0.727–0.889 vs 0.240–0.970; RL-off 0.877–0.949 vs 0.580–0.810; RL-on 0.798–0.936 vs 0.520–0.720.
    - On coolant the baseline's best configuration (0.97) beats PhantoMasq's best (0.889). Marfo's own primary time-window results are 0.86–0.99 AUC-ROC (Table V footnote).
    - The abstract states a margin of 0.13–0.36 AUC-ROC on all five types. That margin presumably compares grid means, but the paper does not say so explicitly.
    - No other baselines.
- Efficiency / federated-learning details: Window-processing time per window (graph construction, annotation and inference, batch size 1) is 2.33–5.94 ms on an Apple M4 CPU, mean 4.68 ms. Model-only time is 0.148–0.380 ms. Throughput is 168–429 windows/s (§VII-B, Table IV). ROAD traffic needs about 45 windows/s at δ = 50 (§VIII). No federated learning.
- Caveats: supervised, masquerade-only, single ROAD vehicle. Train and test are earlier and later parts of the same captures, and benign traffic comes from one ambient capture (§VIII limitations). Windows that cross attack boundaries are excluded (§VIII). Models are per capture, so there is no cross-capture or cross-attack generalization. Headline values are means over the grid; Table III values are best-of-grid. Marfo's sample-based baseline used random window splits with overlap leakage plus SMOTE on training data, so the comparison mixes protocols (§VII-C). The authors note that ROAD's extreme-value masquerades may overstate performance against plausible-value attacks (§VIII).

### CANBERT+ — Won et al., USENIX VehicleSec 2026
- Link: https://www.usenix.org/conference/vehiclesec26/presentation/won ; PDF https://www.usenix.org/system/files/vehiclesec26-won.pdf (pp. 97–115); code https://github.com/OSUSecLab/CanBERTplus ; artifact https://zenodo.org/records/20380113
- Uses ROAD in its own experiments: yes. Table 2 lists "Road [18]" with 29 logs, 3,203,951 benign and 62,513 attack messages. Table 5 gives "F1 Score on Road Dataset" and Table 12 "Accuracy on Road Dataset". Ref. [18] is the ROAD dataset (0xsam.com/road).
- Verification: full text (USENIX open-access PDF) plus code (GitHub `can_finetune.py`, `config.py`, `model/CanTokenizer.py`).
- Other datasets in the paper: 2019 Challenge (HCRL car-hacking challenge), CanML, CSU, Hacking (HCRL Car-Hacking), Mcan, Bcan, Survival (Table 2). There are 258 logs in total.
- ROAD data used:
  - 29 ROAD logs (Table 2). This count matches the 3 fuzzing + 13 injection + 13 masquerade captures, i.e. no accelerator captures.
  - The benign count (about 3.2 M messages) fits the benign frames inside attack captures, so the ambient captures do not appear to be fine-tuning logs. This is an inference.
  - Logs named `_spoof` are evidently the masquerade versions, but the paper does not define its log names.
  - Results are reported separately for injection and masquerade logs.
  - Only 27 logs appear in Tables 5 and 12. The only fuzzing log shown is fuzzy_1, so two logs are not reported in any table.
- Method: Each CAN message becomes one token. Separate embeddings for the ID, the DLC and each of the 8 bytes (byte-position-prefixed, e.g. "D1x") are summed with a positional embedding. Timestamps are removed (§5.1–5.2). BERT has 6 layers, 12 heads and hidden size 768 (Table 3). Inputs are sequences of 64 consecutive messages (`max_len=64` in code). MLM pre-training masks 15% of CAN IDs on benign traffic. One common pre-trained model is then fine-tuned per log with a binary per-message head (BCE) (§5.2–5.3, §6.2). Compact variants are S-CANBERT+ (1.6 M parameters) and T-CANBERT+ (315 K) (Tables 8–9).
- Labels: self-supervised pre-training on benign messages, then supervised per-message fine-tuning (each message labelled 0/1, §5.1). The pre-training corpus is not identified by dataset in the paper.
- Split and threshold: 80/20 train/test split per log (§6.1). The code takes the first 80% of the 64-message sequences for training and the last 20% for testing, without shuffling (`Subset(range(train_size))` in `can_finetune.py`), so the split is chronological within each capture. The decision is the argmax of a 2-class output, equivalent to a 0.5 threshold. There is no validation set. Early stopping is on training loss (the paper says patience 10, the code uses 5). Max epochs 200.
- Task and evaluation unit: binary, per message, one fine-tuned model per log.
- Key ROAD results (Table 5, CANBERT+ "OUR" column, F1):
  - correlated signal injection signal_1/2/3 = 0.99/1.00/1.00; correlated masquerade signal_spoof_1/2/3 = 0.99/1.00/1.00.
  - coolant injection (engine) = 0.62; coolant masquerade (engine_spoof) = 0.18. These rise to 0.83 and 0.77 with a 1,000-epoch training limit (§6.2 text), still below RF/SVM/B2, which reach 1.00 on both.
  - speedometer injection speed_3 = 0.99; masquerade speed_spoof_3 = 0.99.
  - reverse-light-off injection light_off_1/2 = 0.99/0.99; masquerade light_off_spoof_1/2 = 0.99/0.99.
  - The 13 other logs had no attack messages in their test 20%, so only accuracy is given (Table 12, Appendix A "Accuracy on the Rest Dataset"; §6.1 calls it "Appendix B.5"): fuzzy_1, speed_1/2, speed_spoof_1/2, light_off_3, light_off_spoof_3, light_on_1–3, light_on_spoof_1–3. CANBERT+ = 1.00 accuracy on all of them, which is not informative.
  - No reverse-light-on F1 and no fuzzing F1 exist for ROAD.
  - Baselines in Table 5: SVM, RF, XGB, logistic regression, LSTM, B1 (CAN-BERT), B2 (CANBERT). RF reaches 0.99–1.00 on all 14 logs.
- Efficiency / federated-learning details: Latency is 0.227 ms/message for CANBERT+, 0.199 ms for S-CANBERT+ and 0.192 ms for T-CANBERT+. Peak test memory is about 703 MB vs about 275–282 MB (Table 9), on a GTX 1080 Ti. These figures are not ROAD-specific. No federated learning.
- Caveats:
  - Fine-tuning is supervised and uses the same capture that is tested.
  - The chronological 80/20 split puts the attack-free tail of many ROAD captures into the test set, so 13 of the 27 shown ROAD logs have no attack frames in test. Reverse-light-on and fuzzing therefore have no F1 at all.
  - Single run per log, with no seeds or variance reported.
  - Per-log F1 is not averaged; no macro or weighted average for ROAD is given.
  - Code note: `calculate_accuracy` swaps the FP and FN counters. F1 is unaffected because it is symmetric in FP and FN, but the precision and recall printed by the code would be swapped.

### "Do CAN Intrusion Detectors Travel?" — Obafemi (sole author), WJARR 2026
- Link: https://wjarr.com/content/do-can-intrusion-detectors-travel-cross-dataset-and-zero-day-study-identifier-agnostic ; DOI 10.30574/wjarr.2026.31.3.2509 ; PDF https://wjarr.com/sites/default/files/fulltext_pdf/WJARR-2026-2509.pdf (WJARR 31(03):1882–1889, CC BY 4.0). The author is Akinwole Obafemi (Edinburgh Napier University); there are no co-authors.
- Uses ROAD in its own experiments: yes. ROAD is one of four corpora; the abstract lists "(OTIDS, Car-Hacking, ROAD, SynCAN)". Table 1 gives ROAD 7,871,335 frames (7,776,571 benign, 94,764 attack), 662 IDs, families "benign, fuzzing, injection".
- Verification: full text (WJARR PDF). Figure 2 values were read from the rendered PDF page (p. 1886).
- Other datasets in the paper: OTIDS, HCRL Car-Hacking, SynCAN.
- ROAD data used: fuzzing and injection families only (Table 1). Masquerade is not listed as a family, and the paper never names the ROAD captures, ambient files or accelerator files used. Labels are derived from each capture's metadata injection ID (§3.1). For non-metadata frames the author uses heuristics that "might misclassify benign behavior" (§6). Masquerade and injection results are not separated, and there are no per-target ROAD results.
- Method: Per-frame tabular features fed to tree models: RF, Extra Trees, HistGradientBoosting and a soft-voting ensemble of the three (§3.3). Rep-A uses per-frame statistics plus a 64-way hashed one-hot CAN ID. Rep-B (proposed) drops ID identity. It uses robust z-scores of log inter-arrival time and payload Hamming distance against per-ID median/MAD, a trailing-rate ratio, a novel-ID flag, payload entropy and byte statistics. The calibration values come from an unlabelled benign prefix of the target vehicle (15% of the benign capture, at most a few minutes) (§3.2).
- Labels: supervised on the labelled source corpus. On the target corpus, only unlabelled benign traffic is used, for calibration.
- Split and threshold: In-domain uses a temporal 60/40 split. Cross-dataset trains on all benign and attack frames of one corpus and tests on another. Zero-day leaves one family out of training (§3.4). Frames are capped: 400k benign train, 200k benign eval, 250k attack per family per corpus (§4). The decision threshold is not specified. §5.5 says only that thresholds are set from the vehicle's own benign statistics.
- Task and evaluation unit: binary per-frame detection. Per-family recall is used for zero-day. Metrics: F1, recall, precision, benign alarm rate, false alarms per hour.
- Key ROAD results:
  - In-domain F1 (Table 2, temporal split): RF = 0.882, ET = 0.885, HGB = 0.867, Ensemble = 0.881. The table does not say which representation was used.
  - Cross-dataset F1, ensemble (Figure 2). ROAD as source: →OTIDS = 0.98, →Car-Hacking = 0.70, →SynCAN = 0.00. ROAD as target: OTIDS→ROAD = 0.02, Car-Hacking→ROAD = 0.14, SynCAN→ROAD = 0.48.
  - Cross-dataset F1, RF, Rep-A → Rep-B (Table 4): ROAD→OTIDS 0.000 → 0.989; ROAD→Car-Hacking 0.000 → 0.400; ROAD→SynCAN 0.000 → 0.000; OTIDS→ROAD 0.000 → 0.012; Car-Hacking→ROAD 0.000 → 0.000; SynCAN→ROAD 0.492 → 0.511.
  - No ROAD-specific zero-day numbers. Figure 4 shows only DoS (about 0.32) and fuzzy (about 0), averaged over targets.
- Efficiency / federated-learning details: CPU-only scikit-learn models; no latency figures; no federated learning.
- Caveats:
  - The ROAD capture subset is not documented, and masquerade is not included.
  - ROAD labels are partly heuristic (§6).
  - Representation and threshold for the in-domain table are unstated.
  - The summary claims are internally inconsistent. The abstract and §5.2 call in-domain F1 near-perfect (0.99 or more; §1 says "1.000"), but Table 2 gives 0.88 for ROAD and 0.45–0.56 for SynCAN and Car-Hacking.
  - The mean cross-dataset RF F1 is 0.345 in Table 3 but 0.335 for Rep-B in §5.3.
  - Single author. The PDF gives no code link despite mentioning a "results bundle".

### CAN-CID — Rajapaksha et al., CyCon 2022
- Link: DOI 10.23919/CyCon55549.2022.9811048 ("Keep the Moving Vehicle Secure: Context-Aware Intrusion Detection System for In-Vehicle CAN Bus Security", CyCon 2022, pp. 309–330). Open copy: CCDCOE proceedings book https://ccdcoe.org/uploads/2022/06/CyCon_2022_book.pdf (paper starts at p. 309). Code: https://github.com/sampathrajapaksha/CAN-ID-based-model (`road_attacks.py`).
- Uses ROAD in its own experiments: yes, as the primary dataset. §4A: "we used the ROAD [10] dataset to test the proposed model". Tables II and III are ROAD results. Ref. [10] is the 2020 arXiv version of the ROAD paper.
- Verification: full text (CyCon 2022 book PDF, pp. 309–330) plus code.
- Other datasets in the paper: HCRL Car-Hacking (DoS, fuzzy, gear and RPM spoofing) and HCRL Survival Analysis (KIA Soul: flooding, fuzzy, malfunction), used to test generalization (Tables IV–V).
- ROAD data used:
  - Ambient: 10 ambient captures for training and 2 for estimating the ID-based threshold (§5A).
  - Attacks (Table I): fuzzing; injection on correlated signal (0x6E0), max speedometer, reverse light on and reverse light off (0x0D0); and the masquerade versions of the four targeted attacks.
  - Max engine coolant (injection and masquerade) and the accelerator captures are not reported.
  - The paper does not say which recording number was used. The released code loads only recording 1 of each attack (e.g. `correlated_signal_attack_1.log`, `..._1_masquerade.log`) (code only).
  - Injection and masquerade results are reported separately (Table II vs Table III).
- Method: Ensemble of two benign-only models over the CAN ID stream, with no payload. (1) A GRU (embedding 50, 32 units, dropout 0.2) predicts the centre ID from the 10 IDs on each side, CBOW-style. A frame is a "weak anomaly" if the softmax probability of the true ID is below a per-ID threshold. (2) A time model flags a frame whose per-ID inter-arrival time falls outside the benign min/max. The two flags are OR-combined. A 100 ms window (about 250 IDs) is called an attack if the fraction of weak anomalies exceeds the anomaly threshold, 0.01 for ROAD (§4C–§5A).
- Labels: trained on normal only. The GRU, the per-ID probability thresholds and the inter-arrival thresholds use benign data only (§4D, abstract).
- Split and threshold: Benign captures are split by capture (10 train, 2 threshold estimation). Attack captures are used for testing only. Per-ID thresholds are the minimum softmax probability and the min/max inter-arrival time seen in benign data. The anomaly threshold (0.01 for ROAD) and the hyperparameters were picked by grid search (§5A). The paper does not say which data the grid search was scored on; if attack captures were used, this is threshold tuning on test data.
- Task and evaluation unit: binary per 100 ms window. Ground truth is defined per window (Eq. 5; the equation did not survive text extraction).
- Key ROAD results (CAN-CID F1 / FPR / FNR):
  - Injection (Table II): fuzzing = 100% / 0% / 0%; correlated signal = 91% / 2% / 12%; max speedometer = 100% / 0% / 0%; reverse light on = 100% / 0% / 0%; reverse light off = 100% / 0% / 0%.
  - Masquerade (Table III): correlated signal = 89% / 4% / 10%; max speedometer = 100% / 0% / 0%; reverse light on = 99% / 0% / 1%; reverse light off = 100% / 0% / 0%.
  - Baselines in Tables II–III: transition matrix [19], N-gram [18] and the CAN-NID variant (next-ID GRU). For example, correlated-signal injection F1 is 90% (transition matrix), 27% (N-gram), 78% (CAN-NID).
  - Figures 10–11 show that the time-based model alone misses masquerades while the GRU detects both types. Those values exist only in the figures.
- Efficiency / federated-learning details: Average detection latency for a 100 ms window (Table VI): CAN-CID 10 ms, CAN-NID 12 ms, transition matrix 36 ms, N-gram 452 ms. Hardware: MacBook Pro i7 2.2 GHz, 16 GB (§5A). No federated learning.
- Caveats:
  - Window-level labels (100 ms) make high F1 easier than per-frame labels.
  - There is apparently one recording per attack (code), with no repeats or variance.
  - Coolant and accelerator are omitted.
  - The anomaly threshold was chosen by grid search on unstated data.
  - Several baseline rows in Table III (masquerade) are identical to the matching rows of Table II (e.g. transition matrix speedometer 79%/27%/0%; N-gram RL-on 87%/0%/29%), which may be a copy error. The paper does not explain it.

### Time-embedded Transformer + AE (CAN-AE-Transformer-IDS) — Le et al., Knowledge-Based Systems 2024
- Link: DOI 10.1016/j.knosys.2024.112091 (KBS 299:112091; authors Tien-Dat Le, Hoang Bao Huy Truong, Van Phu Pham, Daehee Kim). Code: https://github.com/d41sys/CAN-AE-Transformer-IDS
- Uses ROAD in its own experiments: yes, according to the code. The README has separate "ROAD Fabrication dataset" and "ROAD Masquerade dataset" pipelines (`--attack_type=road_fab` / `road_mas`). `notebooks/road_process.ipynb` converts the ROAD attack captures. The paper text itself could not be checked.
- Verification: code only. No arXiv or other preprint was found (arXiv API title/abstract/author searches, web search). OpenAlex and Semantic Scholar list the paper as closed with no abstract. ScienceDirect and ACM DL returned 403.
- Other datasets in the paper: HCRL Car-Hacking, per the code: DoS, Fuzzy, gear, RPM; window 29.
- ROAD data used (code only):
  - `road_fab` has 6 attack classes plus normal: fuzzing (3 captures) and targeted-ID injection on coolant (1), speedometer (3), reverse-light on (3), reverse-light off (3) and correlated signal (3).
  - `road_mas` has the 5 masquerade types (13 captures) plus normal.
  - Accelerator captures are skipped explicitly. The ambient-capture loading is commented out, so the "Normal" class is the non-attack windows of the attack captures.
  - Labels come from `capture_metadata.json` (injection interval and injection ID).
  - Injection ("fabrication") and masquerade are separate experiments.
- Method (code + title): The model reads non-overlapping windows of 15 consecutive frames (stride 15; 29 for Car-Hacking). Each frame contributes its timestamp, the CAN ID as 4 hex nibbles and the 8 payload bytes. A Transformer with a time embedding (`--tse=True`) is combined with an autoencoder (`--mode cb` or `ae`) for multi-class classification. The title says it uses "packet- and sequence-level characteristics".
- Labels: supervised multi-class. A window takes the capture's attack class if any of its frames is an attack frame (`splitDataIntoSession.py`).
- Split and threshold (code only): For each class file, `trainTestSplit.py` shuffles the windows (`tf.data` shuffle buffer 50,000) and takes 80% for train and 20% for "val", which serves as the test set. This is a random window-level split inside the same captures. Code-reading note, not verified by running: `tf.data` reshuffles on every iteration by default, and `take()` and `skip()` are iterated separately. The train and val files can therefore share windows, which would leak test data into training. The decision rule is the class argmax.
- Task and evaluation unit: multi-class (attack type) classification per 15-frame window.
- Key ROAD results: not obtainable from open sources; no numbers recorded. The first author's homepage (https://d41sy.com/) describes this project as reaching "classification accuracy = 1.0 on benchmark datasets" and "accuracy 0.9918". It does not say which dataset, so neither number can be attributed to ROAD.
- Efficiency / federated-learning details: unknown (paper not accessible).
- Caveats: supervised, with a random window split within captures and possible train/test overlap in the released split code. Normal windows come only from attack captures. Masquerade and fabrication are evaluated as separate closed-world multi-class problems. All of this is from the code; the paper may describe a different protocol.

### ML comparative evaluation on ROAD — Al-Jarrah et al., ICICS 2023
- Link: DOI 10.1109/ICICS60529.2023.10330534 (IEEE Xplore document 10330534). Authors: Omar Al-Jarrah, Omar A. Ramadan, Baha A. Alsaify, Suboh M. Alkhushayni.
- Uses ROAD in its own experiments: yes, per the abstract. The six algorithms are evaluated "using seven evaluation metrics on the real ORNL automotive dynamometer (ROAD) dataset" (OpenAlex abstract).
- Verification: abstract only (OpenAlex record https://api.openalex.org/works/https://doi.org/10.1109/ICICS60529.2023.10330534). IEEE Xplore returned an empty page to the script. OpenAlex reports the paper as closed with no repository copy, and no arXiv or author copy was found.
- Other datasets in the paper: none mentioned in the abstract.
- ROAD data used: the abstract names fuzzing, targeted ID and masquerade attacks as examples. Which captures, targets, ambient files or accelerator files were used is unknown.
- Method: benchmark of GaussianNB, KNN, decision tree, random forest, LSTM and CNN (abstract). The input representation is not stated in the abstract.
- Labels: supervised classifiers (inferred from the model list; protocol not visible).
- Split and threshold: unknown.
- Task and evaluation unit: unknown (seven metrics, not named in the abstract).
- Key ROAD results: no numbers in the abstract. Qualitatively, KNN, DT, RF, LSTM and CNN detect the ROAD attack types "with high accuracy", and DT/RF are favoured for computational and time efficiency (abstract).
- Efficiency / federated-learning details: the abstract says only that tree-based models are more time-efficient. No federated learning mentioned.
- Caveats: none can be assessed without the full text. The headline is qualitative only.

### Hybrid-CNN (1D-CNN + BiLSTM) — Agbo et al., IEEE Internet of Things Journal 2025
- Link: DOI 10.1109/JIOT.2025.3582118 (IEEE Xplore document 11048555). Authors: Obinna Agbo, Mohamed Hefeida, Amr S. El-Wakeel.
- Uses ROAD in its own experiments: yes, per the abstract. The model was trained and evaluated on "the high-fidelity ORNL ROAD dataset, which includes physically validated fuzzing and targeted CAN ID attacks" (OpenAlex abstract).
- Verification: abstract only (OpenAlex). Closed access; the IEEE Xplore page returned empty to the script.
  - Related open source, abstract only: Agbo's WVU MS thesis, "Machine Learning Based Intrusion Detection Framework for CAN Bus Vulnerabilities in Modern Vehicles" (Fall 2024), https://researchrepository.wvu.edu/etd/12709/ (DOI 10.33915/etd.12709). The thesis PDF download returned 403 (Cloudflare).
- Other datasets in the paper: only ROAD is named in the abstract. The thesis also used HCRL in its first (1D-CNN) phase.
- ROAD data used: fuzzing and targeted-ID injection (abstract). Masquerade is not mentioned. The captures and targets used are unknown.
- Method: 1D-CNN layers followed by BiLSTM layers on CAN traffic, with a "time-aware design" meant to catch attacks confined to parts of the payload (abstract). The thesis abstract adds class weighting, systematic hyperparameter tuning and dropout.
- Labels: supervised. The input/label unit appears to be per CAN frame, since latency is quoted per frame.
- Split and threshold: unknown.
- Task and evaluation unit: per frame, binary or multi-class unknown. "Average" FPR/FNR suggests per-class averaging.
- Key ROAD results (abstract): accuracy = 99.73%, MCC = 0.9401, average FPR ≤ 0.00045, average FNR ≤ 0.00047. The thesis abstract reports 99.64% accuracy for the hybrid model on ROAD. That is a different version of the work and should not be merged with the journal numbers.
- Efficiency / federated-learning details: average prediction latency of 0.535 ms per CAN frame (abstract); hardware unknown. No federated learning mentioned.
- Caveats: Per-frame accuracy on heavily imbalanced ROAD data is inflated by the benign majority; MCC 0.94 is the more informative figure. Masquerade is apparently not evaluated. The split protocol (random frame split or capture/time split) cannot be checked.

### Optimized DL IDS for connected vehicles — Agbo et al., SaT-CPS @ ACM CODASPY 2025
- Link: DOI 10.1145/3716816.3727970 (Proceedings of the 2025 ACM Workshop on Secure and Trustworthy Cyber-Physical Systems). OpenAlex and Semantic Scholar list it as open access (CC BY, ACM hybrid).
- Uses ROAD in its own experiments: yes, per the abstract: "Using the ROAD dataset, our model achieved 97.85 % accuracy with an MCC of 0.6973."
- Verification: abstract only (OpenAlex). Although the paper is open access, dl.acm.org returned 403 to both the script and web_fetch, and no other copy was found.
- Other datasets in the paper: HCRL (the abstract quotes prediction time for HCRL test samples).
- ROAD data used: unknown. The abstract mentions class imbalance and "rare attack categories", so attack classes are separate, but the families are not named.
- Method: a deep-learning IDS with class weighting and random-search hyperparameter tuning (abstract). The architecture is not named in the abstract. Agbo's thesis describes a first-phase 1D-CNN evaluated on ROAD and HCRL that "struggled" on ROAD. This paper is probably that model, but that is not confirmed.
- Labels: supervised (multi-class implied).
- Split and threshold: unknown. There are 307,838 ROAD test samples (abstract).
- Task and evaluation unit: per sample (probably per frame); multi-class implied.
- Key ROAD results (abstract): accuracy = 97.85%, MCC = 0.6973, average FPR = 0.0036.
- Efficiency / federated-learning details: Prediction took 13.26 s for 307,838 ROAD test samples, about 0.043 ms per sample (my arithmetic), and 71.50 s for the HCRL test set (abstract). Hardware unknown. No federated learning.
- Caveats: The 97.85% accuracy is driven by the benign majority; MCC 0.70 shows much weaker minority-class detection. Hyperparameters were tuned by random search, and it is unknown whether a held-out validation set was used. The ROAD attack subset is unknown.

### TEV-IDS — Peng et al., IEEE VTC2026-Spring
- Link: DOI 10.1109/VTC2026-Spring68026.2026.11757317. Authors: Shuo Peng, Zhihe Zhang, Go Tsuruoka, Tatsuya Mori (Waseda NSL). Lab announcement: https://nsl.cs.waseda.ac.jp/a-paper-got-accepted-34/
- Uses ROAD in its own experiments: yes, as a cross-domain target. Abstract: "Cross-domain evaluation on the ROAD dataset yields a macro-AUC above 0.924 with limited calibration data".
- Verification: abstract only (OpenAlex; the Waseda NSL post repeats the abstract). Closed access: IEEE Xplore document 11757317 returned an empty page to the script, and no arXiv or author PDF was found.
- Other datasets in the paper: CAN-MIRGU, the source domain, with 17-class attack classification under file-level splits.
- ROAD data used: unknown captures and attack families. A small ROAD calibration subset is used through a "stratified few-shot adaptation protocol" (abstract).
- Method: The features ignore CAN ID semantics: message inter-arrival intervals, payload entropy and bit-level variation form a 3-D Temporal–Entropy–Variation (TEV) distribution. A Tri-Perspective View projection turns it into 2-D feature maps for a lightweight ML classifier (abstract).
- Labels: supervised multi-class on CAN-MIRGU, plus few-shot target-domain calibration on ROAD. "Stratified" implies labelled target samples, but the abstract does not say so explicitly.
- Split and threshold: CAN-MIRGU uses strict file-level splits (abstract). The ROAD calibration and test partitioning is unknown.
- Task and evaluation unit: multi-class attack-type recognition; the unit (window or frame) is unknown.
- Key ROAD results (abstract): macro-AUC > 0.924 with limited calibration data. No per-attack values available.
- Efficiency / federated-learning details: "real-time CPU inference latency" (abstract, no number). No federated learning mentioned.
- Caveats: The ROAD figure is a lower bound ("above 0.924") of a class-averaged AUC after few-shot target calibration, so it is not zero-shot transfer. AUC is threshold-free and says nothing about operating-point false alarms. The attack set is unknown.

### TCT-IDS — Gong et al., ICCET 2026
- Link: DOI 10.1109/ICCET70051.2026.11659001 ("TCT-IDS: A Temporal-Convolutional and Transformer-Based Intrusion Detection System for in-Vehicle CAN Networks"). Authors: Yujing Gong, Feng Li, Yanzi Wang, Hongyun Xu.
- Uses ROAD in its own experiments: yes, per the abstract: "We evaluate TCT-IDS on two public CAN datasets: Car-Hacking and ROAD."
- Verification: abstract only (OpenAlex). Closed IEEE access, with no preprint or author copy found.
- Other datasets in the paper: HCRL Car-Hacking.
- ROAD data used: unknown. The abstract frames the threat model as replay, fabrication and masquerade.
- Method: A TCN extracts global temporal features and an MLP extracts local patterns. A time-embedded Transformer fuses them, with R-Drop regularization (abstract). The input representation is not stated.
- Labels: supervised (classification with FNR reported).
- Split and threshold: unknown.
- Task and evaluation unit: unknown.
- Key ROAD results: none in the abstract. The abstract's numbers are Car-Hacking FNR = 0% and an inference-latency reduction of about 26.68% (baseline not stated).
- Efficiency / federated-learning details: latency reduced by about 26.68% (abstract). No federated learning mentioned.
- Caveats: There is no ROAD number to cite. The abstract claims it "outperforms existing methods across multiple key metrics" without saying on which dataset.

### Target-adaptive residual IF + EBR calibration — Xiang et al., Electronics 2026
- Link: DOI 10.3390/electronics15204865 (Electronics 15(20):4865; authors Tengfei Xiang, Aixi Yang, Gilja So; CC BY). PDF used: https://mdpi-res.com/d_attachment/electronics/electronics-15-04865/article_deploy/electronics-15-04865.pdf (www.mdpi.com and preprints.org returned an Akamai bot challenge); preprint DOI 10.20944/preprints202609.1557.v1
- Uses ROAD in its own experiments: yes, as a secondary "workflow replication". §2.4: ROAD repeated the same features, detector and alarm levels with new detectors "fitted to ROAD normal traffic [28]". Results are in §3.4, Table 3, Figures 11–14 and Tables A1–A2.
- Verification: full text (MDPI PDF).
- Other datasets in the paper: can-train-and-test (Lampe & Meng 2024), four official source/target vehicle scenarios. This is the primary benchmark.
- ROAD data used:
  - Ambient: the 10 dynamometer ambient files (drive_basic_long/short, drive_extended_long/short, drive_winter, drive_radio_infotainment, drive_benign_anomaly, exercise_all_bits, idle_radio_infotainment, reverse). Each of 5 seeded file splits assigns 5 files to adaptation, 2 to calibration and 3 to benign testing (Table A1).
  - The 2 highway/street ambient files are a road-driving stress test.
  - Attack evaluation uses fuzzing, targeted fabrication (injection) and masquerade, with family-level results only (Fig. 13b). The individual attack files are not listed.
  - The 4 accelerator captures are profiled separately (Fig. 12).
- Method: Traffic is cut into non-overlapping 0.05 s windows (at least 8 frames). Each window gets a 12-dimensional residual vector measured against target-normal references: unseen-ID and rare-ID ratios, payload-byte robust z-scores (mean, 90th percentile, max), inter-arrival robust z-scores (mean, 90th percentile), transition surprise and ID surprise (mean, 90th percentile), and the total-variation distance of the ID distribution (§2.2, Eq. 7). An Isolation Forest (100 trees, 256 samples) scores the windows. Scores are max-pooled into 48-window (2.4 s) blocks, and empirical block-rank (EBR) calibration gives alarms at α = 0.05 (§2.3).
- Labels: trained on normal only. References, detector and threshold use only normal traffic; attack labels are used only for evaluation (§2.1).
- Split and threshold: File-disjoint roles within each ROAD split, but the five splits reuse the same files (overlapping resamples on one vehicle, §2.4). The threshold comes from separate normal calibration files via EBR at α = 0.05, so it is not tuned on test data. Block length (48 windows) comes from the autocorrelation of adaptation scores.
- Task and evaluation unit: binary per 2.4 s block. A block is positive if any window overlaps a labelled attack interval (§2.3). AUROC and AUPRC are computed on block-maximum scores; MCC, recall and FPR use α = 0.05 decisions.
- Key ROAD results (residual IF, mean (SD) over 5 splits, Table 3): AUROC = 0.793 (0.087), AUPRC = 0.503 (0.203), MCC = 0.064 (0.136), attack-block recall = 0.117 (0.254), block FPR = 0.052 (0.110). This confirms the abstract's AUPRC 0.503.
  - Per split (Table A2): splits 1–3 raised no alarms at all (TP = FP = 0). Split 4: recall 0.014, FPR 0.011. Split 5: recall 0.571, FPR 0.249, MCC 0.307. Per-split AUROC/AUPRC ranged from 0.683/0.246 (split 1) to 0.903/0.760 (split 5) (§3.4).
  - Attack-block prevalence is 0.285–0.482 (§3.4), so the chance level of AUPRC is roughly 0.29–0.48.
  - Per family (Fig. 13b, values approximate from text): fuzzing AUPRC and recall about 0.4; targeted fabrication and masquerade below about 0.12.
  - Accelerator (Fig. 12): median standardized score / positive-block fraction were A1 3.21/0.184, A2 2.64/0.129, A4 3.87/0.231, A3 1.42/0.041, against ambient-control means of 0.61/0.018.
  - Baselines on ROAD (Table 3, AUROC/AUPRC): source-only role IF 0.519/0.270, target-adapted role IF 0.522/0.282, hybrid 0.666/0.381.
  - Held-out dyno and road ambient FPRs were both slightly above 0.05 (Fig. 14b).
- Efficiency / federated-learning details: Batch software throughput is 9,222 frames/s (§3.2, for the can-train-and-test runs, not ROAD-specific). §4 notes this is batch throughput, not on-ECU latency. No federated learning.
- Caveats:
  - ROAD is a single-vehicle replication with overlapping resampled splits, and results swing widely by split.
  - At the default α, 3 of 5 splits detect nothing, so the mean recall of 0.117 is the operational picture.
  - AUPRC 0.503 is only modestly above the 0.29–0.48 prevalence.
  - Block labels (any overlap within 2.4 s) make positives coarse.
  - Injection and masquerade have no separate numeric results; they appear only as approximate bar values.

## Summary table

| Paper | Uses ROAD? | Verification | Headline ROAD number |
|---|---|---|---|
| PhantoMasq (Ameen et al., arXiv 2611.26094, 2026) | Yes. All 13 masquerade captures + 1 ambient | Full text | Mean AUC-ROC over 36 window configs: correlated 0.999, speedometer 0.988, RL-off 0.913, RL-on 0.888, coolant 0.831 (§VII-A). Coolant AUC-PR 0.218 vs chance 0.054 |
| CANBERT+ (Won et al., VehicleSec 2026) | Yes. 29 logs (fuzzing + injection + masquerade), per-log fine-tuning | Full text + code | Per-log F1 (Table 5): 0.99–1.00 for correlated ×3, speedometer #3, RL-off #1–2 (injection and masquerade alike). Coolant 0.62 (injection) / 0.18 (masquerade). 13 logs have no attack frames in test (accuracy only) |
| Do CAN Intrusion Detectors Travel? (Obafemi, WJARR 2026) | Yes. Fuzzing + injection families | Full text | In-domain F1 0.881 (ensemble, Table 2). Cross-dataset ensemble F1: ROAD→OTIDS 0.98, ROAD→Car-Hacking 0.70, SynCAN→ROAD 0.48 (Fig. 2) |
| CAN-CID (Rajapaksha et al., CyCon 2022) | Yes. Fuzzing, 4 targeted injections and their 4 masquerades; 12 ambient for training/thresholds | Full text + code | Window-level F1 100% on 6 of 9 ROAD attacks. Correlated signal 91% (injection) / 89% (masquerade), RL-on masquerade 99% (Tables II–III) |
| Le et al. (KBS 2024, time-embedded Transformer + AE) | Yes, per code (`road_fab`, `road_mas`) | Code only | None obtainable (paper closed; no preprint) |
| Al-Jarrah et al. (ICICS 2023) | Yes (abstract) | Abstract only | No number in abstract; qualitative "high accuracy" for KNN/DT/RF/LSTM/CNN |
| Hybrid-CNN (Agbo et al., IEEE IoT-J 2025) | Yes. Fuzzing + targeted ID (abstract) | Abstract only | Accuracy 99.73%, MCC 0.9401, FPR ≤ 0.00045, 0.535 ms/frame |
| Optimized DL IDS (Agbo et al., SaT-CPS 2025) | Yes (abstract) | Abstract only | Accuracy 97.85%, MCC 0.6973, FPR 0.0036 |
| TEV-IDS (Peng et al., VTC2026-Spring) | Yes. Cross-domain target after training on CAN-MIRGU | Abstract only | Macro-AUC > 0.924 with few-shot ROAD calibration |
| TCT-IDS (Gong et al., ICCET 2026) | Yes (abstract) | Abstract only | No ROAD number in abstract |
| Xiang et al. (Electronics 2026) | Yes. Secondary replication; ambient + all attack families + accelerator profile | Full text | Block-level AUPRC 0.503 (SD 0.203), AUROC 0.793, recall 0.117 at α = 0.05 (Table 3). Prevalence 0.285–0.482 |

## Other ROAD-using papers encountered (not in the assigned list)

- Marfo, Moriano, Tosh, Moore, "Detecting Masquerade Attacks in Controller Area Networks Using Graph Machine Learning", IEEE TIFS 20:13127–13142 (2025); arXiv https://arxiv.org/abs/2408.05427. ROAD masquerade; it is the PhantoMasq baseline (PhantoMasq §IV-A, §VII-C).
- Jiang et al., "Xiphos: Adaptive In-Vehicle Intrusion Detection via Unsupervised Graph Contrastive Learning", IEEE TIFS 20:10419–10433 (2025). PhantoMasq Table I lists Car Hacking + ROAD, and §IV-A says it reached 75% AUC on ROAD. No link found.
- Hasan, Ghose, Roy, "CAN-GraphiT: A Graph-Based IDS for CAN Networks Using Transformer", IEEE Access (2025). PhantoMasq Table I lists Car Hacking, ROAD, CAN-MIRGU, CrySys. No link found.
- Guerra et al., "AI-Driven Intrusion Detection Systems (IDS) on the ROAD Dataset: A Comparative Analysis for Automotive Controller Area Network (CAN)", arXiv 2024, https://arxiv.org/abs/2408.17235
- Blevins et al., "Time-Based CAN Intrusion Detection Benchmark", AutoSec @ NDSS 2021, https://arxiv.org/abs/2101.05781 (four time-based IDSs benchmarked on ROAD).
- Moriano, Hespeler, Li, Bridges, "Benchmarking Unsupervised Online IDS for Masquerade Attacks in CAN", arXiv, https://arxiv.org/abs/2406.13778 (replays ROAD masquerade attacks).
- "Evaluating False Alarm and Missing Attacks in CAN IDS", IEEE CSR 2026 (DOI 10.1109/CSR69374.2026.11759798), https://arxiv.org/abs/2602.02781 (adversarial evaluation on ROAD).
- Koltai, Ács, Gazdag, "CAN We Trust Your Results? A Cross-Dataset Study of Automotive IDS Evaluation", ACSW'26 Workshop on Automotive Cyber Security, https://arxiv.org/abs/2606.30430 (ROAD is one of seven datasets; Tables V–VI give grid searches on ROAD).
- Agbo, "Machine Learning Based Intrusion Detection Framework for CAN Bus Vulnerabilities in Modern Vehicles", MS thesis, West Virginia University (2024), https://researchrepository.wvu.edu/etd/12709/ (abstract: 1D-CNN and 1D-CNN+BiLSTM on ROAD, 99.64% accuracy).


---

<!-- agent3.md -->

# ROAD citers, batch 3 (agent3): triage of 12 papers

Checked on 2026-11-30. None of the 12 papers is confirmed to run its own experiments on ROAD.

- **No (full text read):** papers 1, 8, 9, 10.
- **No (abstract plus the Semantic Scholar citation context):** papers 3, 4, 11. The full text was unreachable, but each abstract names a different dataset and ROAD is cited only for background.
- **Unclear:** papers 2, 5, 6, 7, 12. Paper 12 is the only one that cites ROAD as the source of its experimental data, and that data (20,000 samples, 4 classes) does not match any documented ROAD release.

Because no paper has confirmed ROAD use, every entry below uses the short format.

## How the evidence was gathered

- **Full texts:** open-access PDFs from MDPI, DergiPark, IJSRNSC and IJAM, saved under `pdfs\a3_*.pdf` and `pdfs\a3_*.txt`.
- **Blocked sources:**
  - IEEE Xplore returned HTTP 502 for the stamp and PDF URLs. I tried once, for paper 12.
  - ScienceDirect returned 403 to both the script and web_fetch.
  - The Newcastle (figshare) copy of paper 7 is behind a bot challenge (HTTP 202/403).
  - The Semantic Scholar (S2) snippet search returned 429 all session. Several agents share this IP.
- **Citation contexts:** from the S2 citations endpoint for the ROAD paper, https://api.semanticscholar.org/graph/v1/paper/DOI:10.1371/journal.pone.0296879/citations?fields=title,externalIds,contexts,intents&limit=500 (saved as `a3_road_citations.json`). These count as "snippet" evidence.
- **Reference positions:** from the Crossref reference lists (`https://api.crossref.org/works/<DOI>`). IEEE and these Elsevier journals number references by first citation, so a reference's position hints at which section first cites it. This is weak evidence.
- **IEEE keywords:** IEEE "Index Terms" come from the archived IEEE landing pages on the Wayback Machine. IEEE generates these terms automatically from the full text, so they are also weak evidence.

---

### 1. Using Deep Learning Networks to Identify Cyber Attacks on Intrusion Detection for In-Vehicle Networks — Lin et al., Electronics 2022
- **Link:** https://doi.org/10.3390/electronics11142180 (PDF: https://www.mdpi.com/2079-9292/11/14/2180/pdf?version=1657615839)
- **Verdict:** no.
- **Evidence:**
  - All experiments use HCRL data: DoS, fuzzy, gear-spoofing and RPM-spoofing attacks (Section 3, "Step 1. Data Preprocessing", p. 9 of 18; Table 3, p. 11).
  - The arXiv version of the ROAD paper is reference [40] (p. 18). It is cited only as one of the studies that used HCRL data: "the HCRL Car-Hacking dataset, the latter of which were used in several other CAN IDS case studies [39,40]" (p. 9).
- **Verification:** full text (MDPI PDF).

### 2. Intrusion Detection of Accelerator Pedal Sensor Using a Scalable Data-Based Diagnostic Concept — Schmitz et al., IEEE SENSORS 2024
- **Link:** https://doi.org/10.1109/SENSORS60989.2024.10784540 (IEEE document 10784540)
- **Verdict:** unclear. The paper could use ROAD's accelerator captures, but I could not confirm it.
- **Evidence:**
  - The abstract names no dataset. It describes intrusion detection for the accelerator pedal sensor that combines fault diagnosis with intrusion detection (OpenAlex abstract).
  - Crossref lists the ROAD paper as reference [1], the first reference cited. Where it is cited is unknown.
  - IEEE's index terms (archived page http://web.archive.org/web/20250429214812/https://ieeexplore.ieee.org/document/10784540/) include "Normal Dataset", "Real Vehicle", "Kernel Principal Component Analysis", "Long Short-term Memory" and "Deep Convolutional Neural Network". The author keywords include KPCA and edge bundling.
  - The same authors' earlier papers on this diagnostic concept analysed their own real-vehicle data, using only normal (fault-free) data (OpenAlex abstracts):
    - ASPCON 2023, https://doi.org/10.1109/ASPCON59071.2023.10396634
    - IFAC-PapersOnLine 2024, https://doi.org/10.1016/j.ifacol.2024.07.224
  - The data could therefore be ROAD's accelerator captures or the authors' own vehicle.
- **Verification:** abstract only, plus the Crossref reference list (https://api.crossref.org/works/10.1109/SENSORS60989.2024.10784540) and the archived IEEE keywords. IEEE returned 502. I found no preprint or author copy.

### 3. Self-Attention Bottleneck Network for Self-Supervised Anomaly Detection in CAN Data — Drake et al., IECON 2024
- **Link:** https://doi.org/10.1109/IECON55916.2024.10905819
- **Verdict:** no (based on the abstract and the citation context).
- **Evidence:**
  - The abstract says the model was evaluated on "a publicly available CAN bus car hacking dataset", with accuracy above 99%.
  - The only ROAD citation context in S2 cites ROAD for a limitation of the HCRL data: "As noted in [21], it has been observed that the attack datasets in the HCRL Car Hacking Dataset were recorded while the vehicle was stationary."
- **Verification:** abstract plus the S2 citation context (snippet). The full text was unreachable (IEEE 502, no preprint).

### 4. PE-Detector: Intrusion Detection of Periodic and Event Message Attacks on Controller Area Networks — Kim et al., IEEE TVT 2024
- **Link:** https://doi.org/10.1109/TVT.2024.3438929
- **Verdict:** no (based on the abstract and the citation context).
- **Evidence:**
  - PE-Detector is a hardware IDS based on an acceptance filter, built as a dongle-type ECU board. Its proof of concept was validated in a real vehicle (abstract).
  - S2 citation context: ROAD is one of the datasets used by other DNN-based IDSs. The authors say "their dataset [38], [39] used for deep learning does not include attack data using PE type messages".
  - The archived IEEE index terms include "Real Vehicle" and "Laboratory Environment".
- **Verification:** abstract plus the S2 citation context (snippet). The full text was unreachable.

### 5. STC-GraphFormer: Graph spatial-temporal correlation transformer for in-vehicle network intrusion detection system — Al-Absi et al., Vehicular Communications 2024
- **Link:** https://doi.org/10.1016/j.vehcom.2024.100865 (ScienceDirect PII S2214209624001402)
- **Verdict:** unclear.
- **Evidence:**
  - No abstract is available from OpenAlex, S2 or Crossref. ScienceDirect returned 403, and I found no preprint.
  - In the Crossref reference list, ROAD (Verma) is reference 59 of 61. It sits in a closing run of references that are mostly datasets:
    - 57: OTIDS (Lee 2017)
    - 58: Sami 2020
    - 59: ROAD
    - 60: Kang, the Car Hacking: Attack & Defense Challenge 2020 dataset
    - 61: can-train-and-test (Lampe 2024)
  - That pattern fits a dataset paragraph or a dataset comparison table. It does not show which datasets the paper ran experiments on.
- **Verification:** metadata only (Crossref reference list, https://api.crossref.org/works/10.1016/j.vehcom.2024.100865).

### 6. Fine-grained Graph-based Anomaly Detection on Vehicle Controller Area Networks — King et al., IEEE BigData 2024
- **Link:** https://doi.org/10.1109/BigData62323.2024.10825928
- **Verdict:** unclear, leaning no.
- **Evidence:**
  - The abstract describes a graph-kernel plus byte-analysis detector that needs under 100 KB of memory. It says the detector works "in both moving and stationary vehicles" but names no dataset.
  - In the Crossref reference list, the HCRL "Car hacking: Attack & defense challenge 2020 dataset" is reference [16], cited early. ROAD is reference [42] of 47, between CANAuth [41] and an OBD-II dongle vulnerability paper [43]. That position looks like a related-work or discussion citation.
  - The challenge dataset has stationary and driving recordings, with flooding, spoofing, replay and fuzzing attacks (https://sites.google.com/a/hksecurity.net/ocslab/datasets/datachallenge2020). This matches "moving and stationary" in the abstract.
  - The IEEE index terms "DoS Attacks" and "Replay Attacks" also point to the challenge dataset, because ROAD has no DoS or replay captures.
- **Verification:** abstract, plus the Crossref reference list and the archived IEEE keywords (http://web.archive.org/web/20250723160202/https://ieeexplore.ieee.org/document/10825928). The full text was unreachable.

### 7. Seeing the unseen: Intrusion attack detection in connected autonomous vehicles — Huraysi et al., High-Confidence Computing 2025
- **Link:** https://doi.org/10.1016/j.hcc.2025.100375 (gold open access, CC BY-NC-ND; repository record https://doi.org/10.25405/ncl.34551768)
- **Verdict:** unclear, leaning no.
- **Evidence:**
  - The abstract describes an autoencoder with one-byte payload fragmentation for detecting unknown attacks. It reports attack accuracy of 99.88% and sub-attack accuracy of 99.98%.
  - That two-level attack/sub-attack labelling matches the HCRL Car Hacking: Attack & Defense Challenge 2020 dataset. Its CSV files have a Class column (Normal or Attack) and a SubClass column (attack type) (HCRL page above).
  - Crossref lists that dataset (reference 15) and the challenge paper (reference 9). ROAD is reference 18. S2 has no ROAD citation context for this paper.
- **Verification:** abstract plus the Crossref reference list. An open-access full text exists, but ScienceDirect returned 403 and the figshare file sits behind a bot challenge.

### 8. Performance comparison of machine learning models on a novel in-vehicle controller area network dataset — Gül & Ertam, IAREJ 2025
- **Link:** https://doi.org/10.35860/iarej.1607108 (PDF: https://dergipark.org.tr/en/download/article-file/4466191)
- **Verdict:** no.
- **Evidence:**
  - ROAD is described only in the dataset review (Section 4.5, p. 082).
  - The experiments use the authors' own dataset, simulated with ICSim and SavvyCAN. It has three attack classes (fuzzy, DoS, speedometer spoofing) plus normal traffic (Sections 5.1–5.2, pp. 083–084; Table 2, p. 084).
  - The data is classified with XGBoost, LightGBM, Random Forest and Decision Tree on an 80/20 split.
- **Verification:** full text.

### 9. Real-Time Intrusion Detection in Controller Area Networks: An Evaluation of Current Methods and Future Directions — Sreelekshmi & Aji, IJSRNSC 2025
- **Link:** https://doi.org/10.26438/ijsrnsc.v13i2.266 (PDF: https://ijsrnsc.org/index.php/j/article/download/266/265)
- **Verdict:** no. This is a review article with no experiments of its own ("Data Availability - None", p. 32).
- **Evidence:**
  - ROAD appears only as a row of Table 7, "Commonly Available Datasets for CAN Intrusion Detection" (pp. 29–30). The row lists fuzzing, targeted-ID and accelerator attacks.
  - That row points to reference [41], which is CANnolo. The ROAD paper itself is reference [56] (p. 33).
- **Verification:** full text.

### 10. Designing Attack-Resistant and Intelligent Trust Management Using Deep Neural Networks — Pasalkar, International Journal of Applied Mathematics 2025
- **Link:** https://doi.org/10.12732/ijam.v38i7s.480 (PDF: https://ijamjournal.org/ijam/publication/index.php/ijam/article/download/480/440)
- **Verdict:** no.
- **Evidence:**
  - The "CAN Dataset [26]" (Section C-B, p. 278; also p. 291 with Figure 12) is KIA Soul OBD-II traffic. Its attacks are DoS with ID 0x000, fuzzy, and impersonation of ID 0x164. That is the HCRL CAN-intrusion (OTIDS) dataset.
  - The ROAD paper is reference [25] (p. 310). In the text, [25] is attached to the "CICIoT dataset" heading (p. 277), and [26] in the reference list is CICIoT2023. So the citation numbers are shifted by one, and no ROAD data is used.
- **Verification:** full text.

### 11. Anomaly Detection for In-Vehicle Communication Using Transformers (CAN-Former) — Cobilean et al., IECON 2023
- **Link:** https://doi.org/10.1109/IECON51785.2023.10311788
- **Verdict:** no (based on the abstract and the citation context).
- **Evidence:**
  - The abstract describes a self-supervised transformer that predicts the next sequence of CAN IDs and payloads. It was evaluated on the HCRL survival-analysis dataset from three cars.
  - S2 classifies the ROAD citation as "background". The citation context reads: "The authors of [9] are describing five feature categories that can be used for determining attacks on CAN bus communication".
- **Verification:** abstract plus the S2 citation context (snippet). The full text was unreachable.

### 12. Optimizing Security Protocol: A Synergy of Bio-Inspired Planet Optimization Algorithm With Ensemble Learning-Based Attack Detection for Connected and Autonomous Vehicles — Alrayes et al., IEEE Access 2024
- **Link:** https://doi.org/10.1109/ACCESS.2024.3481070 (IEEE Access 12:173209–173222, open access)
- **Verdict:** unclear. The paper cites ROAD as the source of its "CAN-BUS dataset", but I could not see what the data contains.
- **Evidence on whether [26] is ROAD:**
  - The S2 citation context reads: "Next, the CAN-BUS dataset [26] includes 20000 samples with 4 class labels, as represented in Table 1."
  - S2's reference list for this paper links that context to the ROAD paper (arXiv 2012.14600 / PLOS ONE 19(1):e0296879): https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/ACCESS.2024.3481070/references?fields=title,externalIds,contexts,year&limit=200
  - So [26] is ROAD, not some other dataset.
- **Evidence on whether the data is really ROAD:**
  - ROAD is released as 45 raw captures (12 ambient, 33 attack), not as a 20,000-sample, 4-class table. This must be an undocumented subsample or relabelling, and Table 1 (the class names) could not be read.
  - The paper compares its "CAN-BUS database" results against references [27]–[29]. One of these, arXiv 2408.08433 (Vehicular Communications 2024), evaluates on HCRL Car-Hacking. HCRL's four attack types (DoS, fuzzy, gear, RPM) would also fit "4 class labels". A mis-cited HCRL subset is therefore possible.
- **Other paper details:**
  - The second dataset is CICIDS-2017 (S2 contexts).
  - The method (from the abstract) is supervised. It uses linear-scaling normalization, planet-optimization feature selection, an ensemble of LSTM, convolutional autoencoder and kernel ELM, and multi-verse-optimizer hyperparameter tuning.
  - No ROAD numbers are available. IEEE's own abstract metadata stops before the results.
- **Verification:** snippet only (S2 citation context and reference resolution) plus the abstract. IEEE returned 502. The Wayback Machine has the landing page (http://web.archive.org/web/20250429212208/https://ieeexplore.ieee.org/document/10718285/) and the PDF frame, but not the PDF.

---

## Summary table

| # | Paper | Uses ROAD? | Verification | Headline ROAD number |
|---|---|---|---|---|
| 1 | Lin et al., Electronics 2022 (VGG16/XGBoost) | no | full text | — |
| 2 | Schmitz et al., IEEE SENSORS 2024 (accelerator pedal) | unclear | abstract + Crossref refs + IEEE keywords | — |
| 3 | Drake et al., IECON 2024 (self-attention bottleneck) | no | abstract + S2 citation context | — |
| 4 | Kim et al., IEEE TVT 2024 (PE-Detector) | no | abstract + S2 citation context | — |
| 5 | Al-Absi et al., Veh. Commun. 2024 (STC-GraphFormer) | unclear | metadata only (Crossref refs) | — |
| 6 | King et al., IEEE BigData 2024 (graph kernels) | unclear, leaning no | abstract + Crossref refs + IEEE keywords | — |
| 7 | Huraysi et al., High-Confidence Computing 2025 | unclear, leaning no | abstract + Crossref refs | — |
| 8 | Gül & Ertam, IAREJ 2025 | no (own ICSim dataset) | full text | — |
| 9 | Sreelekshmi & Aji, IJSRNSC 2025 | no (review) | full text | — |
| 10 | Pasalkar, IJAM 2025 | no (HCRL OTIDS) | full text | — |
| 11 | Cobilean et al., IECON 2023 (CAN-Former) | no | abstract + S2 citation context | — |
| 12 | Alrayes et al., IEEE Access 2024 (POADEL-ID) | unclear: cites ROAD [26] as the source of its 20,000-sample, 4-class "CAN-BUS dataset" | snippet only | none available (results unreachable) |

## Other ROAD-using papers found along the way (not in this batch)

- **Detecting Masquerade Attacks in Controller Area Networks Using Graph Machine Learning.**
  - IEEE TIFS vol. 20 (2025), pp. 13127–13142, DOI 10.1109/TIFS.2025.3636019. arXiv: https://arxiv.org/abs/2408.05427.
  - Its arXiv abstract reports experiments on ROAD masquerade attacks.
- **AI-Driven Intrusion Detection Systems (IDS) on the ROAD Dataset: A Comparative Analysis for Automotive Controller Area Network (CAN).**
  - ACM, DOI 10.1145/3689936.3694696. arXiv: https://arxiv.org/abs/2408.17235. Code: https://github.com/lorenzo9uerra/CAN-IDSs-on-the-ROAD.
- **Phantom of the Masquerade: Graph Neural Network-Based Detection of Masquerade Attacks in Controller Area Networks (PhantoMasq).**
  - arXiv preprint: https://arxiv.org/abs/2611.26094. Code: https://github.com/nehal-vcu/PhantoMasq.
  - Its abstract reports five ROAD masquerade types, mean AUC-ROC 0.831–0.999, and a split that keeps overlapping windows from spanning train and test.
- **Relational Modeling for Automotive Cybersecurity: Structural Transition and Graph Topology-Based CAN Intrusion Detection.**
  - Preprints.org 202603.1899: https://www.preprints.org/manuscript/202603.1899.
  - A search snippet says it uses HCRL Car-Hacking and ROAD. I have not checked it further.
- **Etrlnx/Vaahan (code project, not a paper):** https://github.com/Etrlnx/pjt_1.
  - Its README reports zero-day detection results on ROAD with 6-fold capture rotation.


---

<!-- agent4.md -->

# ROAD citation triage — batch 4 (13 papers)

Compiled 2026-11-30. Sources tried for every paper: OpenAlex (abstract, OA links, keywords), Semantic Scholar paper API, Crossref (reference lists), publisher pages, arXiv API, web search. Blocked or unavailable here: ScienceDirect (HTTP 403 for HTML and PDF, including the gold-OA Array and NET papers), IEEE Xplore (HTTP 502), SSRN (403), TechRxiv (403), IIUM repository (connection timeout), Elsevier API (needs a key), CORE (429), Semantic Scholar snippet search (429 throughout, because the endpoint was saturated). Semantic Scholar has no citation contexts for papers 1, 10 and 11 (reference lists only), and no reference data for papers 2, 3, 4 and 13. No paywall bypass was used.

Wording conventions: "ORNL" is the name ACHILLES uses for ROAD. Quotes are at most 30 words. "Abstract only" means OpenAlex or Semantic Scholar abstract text; "Crossref refs" means the publisher-deposited reference list at api.crossref.org/works/<DOI>.

---

## Papers that use ROAD in their own experiments

### ACHILLES — Mowla et al., IEEE T-ITS 2026
- Link: https://doi.org/10.1109/TITS.2026.3688299 (IEEE, CC BY). Full text read from the Mid Sweden University DiVA copy, which is the published layout: https://miun.diva-portal.org/smash/get/diva2:2073473/FULLTEXT02.pdf (record: http://urn.kb.se/resolve?urn=urn:nbn:se:miun:diva-57652). Vol. 27, no. 7, pp. 7475–7490.
- Uses ROAD in its own experiments: yes. Section IV-A (p. 7480) says "We evaluate on four public in-vehicle CAN datasets" and lists "Real ORNL Automotive Dynamometer Dataset (ORNL) [50]: Physically verified CAN attacks (e.g., fuzzing, fabrication, masquerade) and two advanced non-fabrication attacks." Ref. [50] is the ROAD arXiv paper (2012.14600). Tables II–IV (pp. 7481–7482) report ORNL rows.
- Verification: full text (DiVA PDF above). Tables II–IV are images in the PDF; I read them from 220-dpi page renders.
- Other datasets in the paper: HCRL Survival Analysis Dataset ("SAD", ref. [49]); "CAN-IDS", which is HCRL OTIDS (ref. [51], DoS/fuzzy/impersonation); "CAR-HACK", described in the text as the Car Hacking: Attack & Defense Challenge 2020 data but cited as Song et al. 2020, the HCRL Car-Hacking paper (ref. [52]). The text and the citation disagree on which dataset this is.
- ROAD data used: not specified. Section IV-A gives only the generic ROAD description (fuzzing, fabrication, masquerade, two "advanced non-fabrication" attacks; on-road and dynamometer logs). No list of captures and no per-attack breakdown. Accelerator captures are not mentioned.
- Method: windows of n = 10 consecutive frames with stride 1 (Section III-A, p. 7477). Each window becomes a feature vector of raw timestamp, D0–D7, IDs, payloads, inter-arrival times, per-ID time gaps, counts of the most/least frequent ID and payload, unique-ID and unique-payload counts, and mean inter-frame gap (Table I, p. 7480). Classifiers are a baseline DNN from Zhang et al. 2019 (ref. [53]) and a DNN (256-128-64-2) and Random Forest (100 trees) selected by an evolutionary meta-learning search (Alg. 1–2). SHAP is used for explanations. "Original" means the plain CAN fields; "proposed" adds the engineered features.
- Labels: supervised binary. "Each window is labeled as attack or normal based on the presence of malicious messages, yielding a supervised learning dataset." (Section III-A, p. 7477)
- Split and threshold: "We tested the models with a training size of 0.2, i.e., 20% of the data, and a test size of 0.8" (Section IV-B, p. 7481). The paper does not say whether the split is random, by capture, or by time. Class balancing happens in preprocessing ("cleaning, balancing, and scaling", Section III-A). The paper never says whether that happens before or after the 20/80 split; Section III-C (pp. 7478–7479) describes a "typical" pipeline with balancing listed before partitioning. No decision threshold is described (the DNN has a 2-neuron output). The meta-learning search selects configurations by a fitness on accuracy/precision (Alg. 1, line 24). A "validation accuracy" curve appears (p. 7484, Fig. 3 discussion), but the validation data are never defined.
- Task and evaluation unit: binary attack-vs-normal per 10-frame window. Within-dataset tests (ORNL→ORNL) and cross-dataset tests. In the tables, ROAD is crossed only with SAD.
- Key ROAD results (accuracy unless noted; source: DiVA PDF above):
  - Baseline NN, Table II (p. 7481): ORNL→ORNL acc 0.9980, precision 0.9970, recall 0.9990, F1 0.9980, ROC AUC 0.9980. ORNL_proposed→ORNL_proposed acc 0.9800 but F1 / kappa / AUC 1.0000, which is internally inconsistent. Cross-dataset: ORNL→SAD 0.4835 (F1 0.0866), SAD→ORNL 0.5480 (F1 0.4471). With proposed features: ORNL→SAD 0.8049 (F1 0.7946), SAD→ORNL 0.7471 (F1 0.7219).
  - Meta-learned DNN, Table III (p. 7481): ORNL→ORNL acc 0.998, F1 0.998, AUC 0.998. Proposed→proposed acc 0.9997, precision 1.0000, recall 0.9995, F1 0.9998, AUC 0.9998. Cross: ORNL→SAD 0.491 (F1 0.130), SAD→ORNL 0.522 (F1 0.427). Proposed cross: ORNL→SAD 0.708 (F1 0.637), SAD→ORNL 0.719 (F1 0.713).
  - Meta-learned RF, Table IV (p. 7482): ORNL→ORNL acc 0.9982, precision 0.9965, recall 1.0000, F1 0.9982, AUC 0.9983. Proposed→proposed acc 0.9997, F1 0.9998, AUC 0.9998. Cross: ORNL→SAD 0.5048 with precision, recall and F1 all 0.0000 and AUC 0.5000, so it predicts all-normal. SAD→ORNL 0.5807 (F1 0.5751). Proposed cross: ORNL→SAD 0.7991 (F1 0.7509), SAD→ORNL 0.7531 (F1 0.7100).
  - Per-attack results: none reported.
- Efficiency / federated-learning details: the "Time" column is described as average inference time per model over the test set (Section IV-B, p. 7481). For the within-ORNL rows it is 4.23 / 4.26 s (baseline, original / proposed features), 4.50 / 4.54 s (DNN) and 0.04 / 0.03 s (RF). The Discussion (Section V, p. 7488) restates the RF figure as ~0.03–0.04 s, about 40 ms, per 10-frame window and argues this suits gateway ECUs. No on-device measurement was made; the hardware was an i7-6850K with 128 GB RAM and 2× TITAN X (Section IV-B). The design is centralized training with on-vehicle inference. Federated learning appears only as future work (Section VI).
- Caveats:
  - Supervised training on attack labels, not normal-only training.
  - Overlapping stride-1 windows plus an unspecified 20/80 split. If the split is random, neighbouring windows that share 9 of 10 frames end up on both sides, which inflates within-ROAD scores.
  - The raw timestamp "t" is listed as an input feature (Table I). ROAD attacks occupy specific time intervals inside each capture, so a random split lets the timestamp act as a shortcut.
  - Balancing is part of preprocessing and may come before the split. The method (over- or undersampling) is not named.
  - Configurations come from a search scored on accuracy/precision, and no held-out validation set is described. Best-of-search reporting is possible.
  - The ROAD attack types used are not identified. Injection (fabrication) and masquerade are not reported separately.
  - Text/table inconsistencies: Table II ORNL_proposed (acc 0.98 vs F1/kappa 1.0); the p. 7483 text calls 0.7991 "proposed SAD to proposed ORNL", but Table IV puts 0.7991 on ORNL_proposed→SAD_proposed. Cross-dataset accuracies near 0.5 with AUC ≈ 0.5 suggest balanced test sets.

---

## Papers that do not use ROAD, or where use is unclear

### Shortcut learning and identifier/composition stress testing in frame-level CAN intrusion detection — Heydari, Nyarko, Alam, Array 2026
- Link: https://doi.org/10.1016/j.array.2026.101112 (gold OA, but ScienceDirect returned 403)
- Verdict: no.
- Evidence: the abstract names only two corpora: "This study audits that issue on corrected CAR-Hacking and Survival reconstructions using row-level labels and explicit hexadecimal parsing." Cross-corpus tests are CAR→Survival and Survival→CAR. In the Crossref refs, ROAD is ref. 16 of 17, next to OTIDS (ref. 17).
- Verification: abstract only (OpenAlex) plus Crossref refs.

### MSTE-CAN — Jia et al., Computers & Security 2026
- Link: https://doi.org/10.1016/j.cose.2026.105133 (preprint DOI 10.2139/ssrn.6721325; SSRN returned 403)
- Verdict: unclear.
- Evidence: no abstract is available from OpenAlex, Semantic Scholar or Crossref. OpenAlex keywords include "Car-Hacking dataset", "cross-platform transferability" and "spoofing attacks"; these are a hint, not a source. The Crossref refs (42, alphabetical, so position says nothing) include ROAD (Verma 2024), the HCRL Survival dataset and CANet/SynCAN. Nothing seen confirms ROAD experiments.
- Verification: metadata only (keywords + Crossref refs).

### A diffusion-based anomaly detection framework for securing in-vehicle CAN networks — Nahannu et al., Journal of Systems Architecture 2026
- Link: https://doi.org/10.1016/j.sysarc.2026.103985 (closed)
- Verdict: unclear. This is the most likely ROAD user among the unresolved papers, but nothing confirms it.
- Evidence: no abstract available. OpenAlex keywords include "masquerade attacks", "message injection attacks" and "denoising diffusion probabilistic models"; masquerade-labelled captures are ROAD's distinguishing feature, though CAN-MIRGU also has them. In the numbered Crossref refs, ROAD is ref. 14, in the introduction range. Later refs include CANShield (refs. 5 and 35), which evaluated on SynCAN and ROAD; X-CANIDS and its dataset (36, 40); opendbc (37); and CANet/SynCAN (41). That pattern fits a signal-level evaluation.
- Verification: metadata only.

### HMLF-ADS (Heterogeneous Multilink Fusion-Enabled Anomaly Detection for Centralized IVN Architectures) — Yin et al., IEEE IoT-J 2026
- Link: https://doi.org/10.1109/JIOT.2026.3706825 (IEEE document 11577139, closed; Xplore returned 502)
- Verdict: unclear, probably no.
- Evidence: the method needs several heterogeneous network links in a centralized IVN architecture. ROAD is a single CAN bus. The abstract gives no dataset name and reports "Real-world experiments … achieving a 6.10% improvement in detection accuracy over state-of-the-art (SOTA) methods for highly stealthy tampering attacks."
- Verification: abstract only.

### CAN-SAFE — Wang et al., IEEE BDAI 2026
- Link: https://doi.org/10.1109/BDAI70753.2026.11655098 (closed)
- Verdict: no.
- Evidence: the abstract reports results only on CIC-IoV2024: "On CIC-IoV2024, under a strict adjacent validation-test protocol across ten folds, CAN-SAFE achieves 95.46% accuracy". Its "153 processed CAN features" also refer to that pipeline.
- Verification: abstract only.

### Real-Time, Reconfigurable CAN IDS for EV Powertrain Networks — Subaşı & Mercimek, Electronics 2026
- Link: https://doi.org/10.3390/electronics15091788 (full text: https://www.mdpi.com/2079-9292/15/9/1788/pdf?version=1776872604)
- Verdict: no.
- Evidence: ROAD appears only in the introduction (p. 2: "Public datasets such as the Real ORNL Automotive Dynamometer (ROAD) [7] … have demonstrated comparability for classifier accuracy") and in the related-work Table 1 (p. 5). The experiments use the authors' own four-ECU test-bench capture (abstract; profiles in Table 5, p. 14).
- Verification: full text (MDPI PDF).

### CAN-BiGRUBERT — Sharmin et al., Computer Networks 2026
- Link: https://doi.org/10.1016/j.comnet.2025.111963 (hybrid OA; ScienceDirect blocked; the IIUM accepted-version PDF, http://irep.iium.edu.my/126756/7/126756_CAN%20BiGRUBERT.pdf, timed out)
- Verdict: no.
- Evidence: the abstract says the authors "comprehensively reviewed current CAN intrusion datasets to select the HCRL Attack & Defense dataset" and used it for training and evaluation. In the Crossref refs, ROAD is ref. 5, between can-train-and-test (4) and the Car Hacking competition (6), which fits a dataset review.
- Verification: abstract only plus Crossref refs.

### XAI-HybriNet Revisited — Sakr et al., Computers (MDPI) 2026
- Link: https://doi.org/10.3390/computers15110863 (full text: https://www.mdpi.com/2073-431X/15/11/863/pdf)
- Verdict: no.
- Evidence: the experiments use CICIoV2024, Car-Hacking, Edge-IIoTset and UNSW-NB15 (abstract; Section 5.1, p. 8). ROAD is discussed in Section 2.2 (p. 4), the Table 1 positioning (p. 5) and Section 9 (p. 22). Section 10, Threats to Validity (p. 23), says "Stealthier CAN datasets such as ROAD [6] … are the natural next step."
- Verification: full text (MDPI PDF).

### CANCLLA (An unsupervised anomaly detection method for CAN in nuclear industrial control system) — Wu et al., Nuclear Engineering and Technology 2026
- Link: https://doi.org/10.1016/j.net.2026.104685 (gold OA, but ScienceDirect returned 403)
- Verdict: unclear.
- Evidence: the abstract says "Extensive experiments on VNCAN and public CAN datasets demonstrate that CANCLLA achieves highly competitive detection performance against both standard and stealthy attacks" and does not name the public datasets. In the Crossref refs, ROAD is ref. 20, alongside Song 2020 Car-Hacking (11) and CANet/SynCAN (12). The Semantic Scholar reference list also includes CANShield and X-CANIDS, which are signal-level works; CANShield evaluated on ROAD. The method is an unsupervised autoencoder (CNN+BiLSTM).
- Verification: abstract only plus Crossref refs.

### ETRHM (Endogenous Threat Recognition and Hazard Mitigation framework for ICVs) — Lu et al., Ad Hoc Networks 2026
- Link: https://doi.org/10.1016/j.adhoc.2026.104362 (hybrid OA CC BY, but ScienceDirect returned 403)
- Verdict: unclear (possible).
- Evidence: the abstract says "Experiments conducted on an NXP S32G399A ASIL-D automotive controller using real vehicle network traffic demonstrate an AUC of 0.953", with no dataset named. The model fuses CAN, V2X and application telemetry. In the numbered Crossref refs, the last two are Song 2020 Car-Hacking (44) and ROAD (45). That placement fits a dataset description in the experiments section, but it is not proof.
- Verification: abstract only plus Crossref refs.

### Cross-Session Memory Poisoning of AI Agents in Connected-Vehicle Security — Uddin et al., Information (MDPI) 2026
- Link: https://doi.org/10.3390/info17111125 (full text: https://www.mdpi.com/2078-2489/17/11/1125/pdf)
- Verdict: no.
- Evidence: Section 5.1 (p. 12) says "All results are computed on can-train-and-test, a curated corpus of 193,241,081 CAN frames captured from four production vehicles". ROAD [39] is cited only in a remark about reproducibility and comparability.
- Verification: full text (MDPI PDF).

### Generative AI-based intrusion detection systems for intra-vehicle networks — Asaouer & Boubiche, Ad Hoc Networks 2026 (vol. 180)
- Link: https://doi.org/10.1016/j.adhoc.2025.104031 (closed)
- Verdict: unclear, very likely a survey with no own ROAD experiments.
- Evidence: no abstract available. The Crossref list has 153 refs, including ROAD (ref. 115) and a separate dataset entry "ROAD dataset for CAN bus intrusion detection" (ref. 120) next to HCRL dataset entries (117–118). That pattern fits a survey's dataset table. OpenAlex keywords (generative AI, zero-day attacks, federated learning, security datasets) also fit a survey.
- Verification: metadata only.

---

## Other ROAD-using papers seen during this batch (not in the list)
- CANShield: Deep Learning-Based Intrusion Detection Framework for Controller Area Networks at the Signal-Level — Shahriar et al., IEEE Internet of Things Journal 2023, https://doi.org/10.1109/JIOT.2023.3303271 (arXiv https://arxiv.org/abs/2205.01306). Verified on ar5iv: Section V-A says "We implement CANShield on both the SynCAN dataset and ROAD dataset." (Cited by the diffusion paper, refs. 5 and 35.)
- Keep the Moving Vehicle Secure: Context-Aware Intrusion Detection System for In-Vehicle CAN Bus Security — Rajapaksha et al., CyCon 2022 (14th Int. Conf. on Cyber Conflict). The Electronics EV-powertrain paper's Table 1 (p. 5) lists it as using "ROAD, HCRL CH/SA". I did not check this myself.
- AI-Driven Intrusion Detection Systems (IDS) on the ROAD Dataset: A Comparative Analysis for Automotive Controller Area Network (CAN) — arXiv 2408.17235, https://arxiv.org/abs/2408.17235. ROAD use is in the title; I did not open it.

---

## Summary

| Paper | Uses ROAD? | Verification | Headline ROAD number |
|---|---|---|---|
| 1. Shortcut learning / stress testing (Array) | No | Abstract + Crossref refs | — |
| 2. MSTE-CAN (C&S) | Unclear | Metadata only | — |
| 3. Diffusion-based AD (JSA) | Unclear (keyword hints) | Metadata only | — |
| 4. HMLF-ADS (IoT-J) | Unclear, probably no | Abstract only | — |
| 5. ACHILLES (T-ITS) | **Yes** | Full text (DiVA) | ORNL→ORNL window accuracy 0.9982 (RF, Table IV); 0.9997 with proposed features (DNN, Table III); ORNL↔SAD cross-dataset 0.48–0.80 |
| 6. CAN-SAFE (BDAI) | No | Abstract only | — |
| 7. EV powertrain spec-based IDS (Electronics) | No | Full text | — |
| 8. CAN-BiGRUBERT (Comput. Netw.) | No | Abstract + Crossref refs | — |
| 9. XAI-HybriNet Revisited (Computers) | No | Full text | — |
| 10. CANCLLA nuclear CAN AD (NET) | Unclear | Abstract + Crossref refs | — |
| 11. ETRHM (Ad Hoc Netw.) | Unclear (possible) | Abstract + Crossref refs | — |
| 12. Memory poisoning (Information) | No | Full text | — |
| 13. GenAI IDS for intra-vehicle networks (Ad Hoc Netw.) | Unclear, likely survey | Metadata only | — |

Unresolved: papers 2, 3, 10, 11 and 13 need ScienceDirect full text, and paper 4 needs IEEE full text. Papers 10 and 11 are open access, so anyone with a normal browser can check them quickly.


---

<!-- agent5.md -->

# Agent 5: ROAD candidate check (part A) and open search (part B)

Prepared 2026-11-30. All facts below come from the source named in each entry. Quotes are short; everything else is paraphrased. "Full text" means I read the paper body; "abstract only" means the abstract was the only text I could reach; "reference list" means I could only see the deposited Crossref/OpenAlex reference list; "code only" means a repository README or Zenodo description.

How I searched:
- OpenAlex: every work citing the ROAD record (W4391097714; OpenAlex merges the PLOS ONE, arXiv 2012.14600 and Zenodo 10462796 records into this one work), 174 citers on the query date. I also ran an OpenAlex full-text search for "Real ORNL Automotive Dynamometer" (53 hits). 87 works from these two queries are not in `citations_all.csv`; they are listed in `a5_oa_new.txt`, with full results in `a5_oa_citers.json`. A "ROAD dataset" full-text search returned mostly road-imaging papers and was not useful.
- arXiv API metadata searches (ROAD/ORNL/masquerade combined with CAN), the GitHub repository search API, web search, Europe PMC full text (Sensors), Crossref reference lists, and a Semantic Scholar batch lookup (`a5_items_s2_s2.json`). The S2 snippet search returned HTTP 429 every time.
- Blocked: IEEE Xplore (HTTP 502), ScienceDirect and ACM DL (403), Springer (JavaScript challenge), polimi IRIS (Cloudflare), HAL (Anubis), and the IIUM repository (connection timeout). I did not try to get around any of these blocks.
- Working files are named `a5_*` and `pdfs/a5*`.

---

## Part A: unconfirmed candidates

### A1. CANtropy (Shahriar, Lou, Hou; VehicleSec 2023): **no**
- Evidence: Sec. IV-A ("Dataset and Attacks") says CANtropy is implemented on the SynCAN dataset. The abstract and conclusion report SynCAN results only, and the text does not mention ROAD/ORNL.
- Verification: full text, https://www.ndss-symposium.org/wp-content/uploads/2023/02/vehiclesec2023-23090-paper.pdf
- Note: the authors' code repository (https://github.com/shahriar0651/CANTropy) has `config/road.yaml` and `download_road_dataset.sh`, so the code supports ROAD, but the paper reports no ROAD results (code only).

### A2. Islam et al. graph-based IDS (IEEE T-ITS, DOI 10.1109/TITS.2020.3025685); GGNB (Islam et al., Vehicular Communications 2021/22, DOI 10.1016/j.vehcom.2021.100442); Refat et al. 2021 (IntelliSys, LNNS, DOI 10.1007/978-3-030-82199-9_49): **no for all three**
- Islam T-ITS: the experimental section uses a real-vehicle dataset from HCRL [30] (DoS, fuzzy, spoofing, replay). ROAD/ORNL never appears. Full text: arXiv 2009.11440v2.
- GGNB: the abstract reports results on the "real rawCAN data set [1]" (Lee et al. 2017, HCRL), with no ROAD mention in the full text (arXiv 2108.10908). Crossref reference list (42 refs): no ROAD entry. Full text plus reference list.
- Refat 2021: closed. The Crossref reference list (45 refs) has no ROAD/ORNL/Verma entry. Verdict "no" from the reference list only.

### A3. NovelADS (Agrawal et al., IEEE T-ITS 2022, DOI 10.1109/TITS.2022.3146024): **no**
- Evidence: the abstract lists DoS, fuzzy, RPM-spoofing and gear-spoofing attacks, which is the HCRL Car-Hacking attack set. The OpenAlex/Crossref reference lists contain no ROAD entry.
- Verification: abstract and reference list. The HAL copy is behind a bot wall.

### A4. CANova (Nichelini et al., Computers & Security 128:103166, 2023): **no (high confidence)**
- Evidence: the abstract mentions "synthetic and real attacks in real-world CAN datasets" without naming them. The Crossref reference list (42 refs) cites ReCAN (Zago 2020), HCRL work (Song/Seo) and CANet/SynCAN (Hanselmann), but not ROAD or Verma et al.
- Verification: abstract and reference list. The polimi PDF is behind Cloudflare and Elsevier returned 403.

### A5. Pollicino, Stabili, Marchetti, ACM TCPS 2023/24 (arXiv 2307.04561): **no**
- Evidence: the evaluation uses the authors' own data: a clean dataset of 7 CAN traces (more than 8 million messages, about 90 min) plus the labelled attack datasets the authors release. The full text never mentions ROAD/ORNL. arXiv has only v1, and it carries the TCPS reference block.
- Verification: full text, https://arxiv.org/html/2307.04561

### A6. CANdito (Longari et al., CSCML 2023, LNCS; arXiv 2208.06628): **no**
- Evidence: arXiv v1 builds and evaluates CANdito on ReCAN with synthetic attacks injected by the authors' tool (Sec. 6.1). The final version's abstract says "synthetic and real attacks in real-world CAN datasets", but its Crossref reference list (39 refs) has no ROAD entry. It cites ReCAN, HCRL papers, CANnolo and CAN-ADF.
- Verification: full text of v1 plus the reference list of the final version. The final PDF on polimi is blocked.

### A7. Sharmin et al., ICSCA 2023: **yes (abstract only)**

### Comparative evaluation of anomaly-based CAN IDS — Sharmin et al., ICSCA 2023
- Link: https://doi.org/10.1145/3587828.3587861 ("Comparative Evaluation of Anomaly-Based Controller Area Network IDS"; Sharmin, Mansor, Abdul Kadir, Abdul Aziz). OpenAlex lists OA copies at the ACM DL and at http://irep.iium.edu.my/105306/, but both were unreachable from here.
- Uses ROAD in its own experiments: yes. The abstract says four statistical and two ML-based CAN IDS were evaluated "against the Real ORNL Automotive Dynamometer (ROAD) CAN intrusion dataset" (abstract).
- Verification: abstract only (OpenAlex abstract; the OpenAlex reference list includes ROAD).
- Other datasets in the paper: none mentioned in the abstract.
- ROAD data used: the abstract mentions targeted-ID fabrication attacks (the stealthiest version) and masquerade attacks. Which captures were used is not stated.
- Method: re-implemented benchmark of 4 statistical and 2 ML CAN IDS. The abstract names entropy- and frequency-based detectors.
- Labels: not stated in the abstract.
- Split and threshold: not stated.
- Task and evaluation unit: binary detection. Reported metrics are accuracy, precision, recall, F1, balanced accuracy, informedness, markedness and MCC, plus training and testing times.
- Key ROAD results: the abstract gives no numbers. Its qualitative finding is that entropy- and frequency-based IDS did relatively better, especially on fabrication, while the other algorithms had low MCC.
- Efficiency / FL: training and testing times are reported (values not available to me).
- Caveats: full text not checked, so the split, threshold and per-attack reporting are unknown.

### A8. DESC-IDS (Cheng, Han, Liu; Future Generation Computer Systems, DOI 10.1016/j.future.2022.10.020): **unclear, likely yes**
- Evidence: the Crossref reference list (42 refs) includes "Verma … 2022" (the ROAD paper). I could not retrieve the abstract: OpenAlex, Crossref and Semantic Scholar have none, and ScienceDirect returned 403. So I could not independently confirm the "ORNL accuracy 98.80%" statement from your note.
- Context: EDESC-IDS (CMC 2026, a known-list paper by a different group) also calls ROAD "the ORNL dataset". Its Table 6 reports results on "the ORNL dataset [37]", where [37] is the ROAD PLOS ONE paper. So the "ORNL" in your DESC-IDS note probably means ROAD, but I could not confirm it.
- Verification: reference list only.

### A9. Alqahtani & Kumar 2022, "IDS-IVN": **unclear**
- Identified as "A deep learning-based intrusion detection system for in-vehicle networks", Computers & Electrical Engineering 104:108447, DOI 10.1016/j.compeleceng.2022.108447.
- Evidence: the Crossref reference list (28 refs) includes "Verma … 2020" (ROAD arXiv v1). No abstract or full text was reachable (Elsevier, closed). A related paper by the same group (Lo, Alqahtani, Thakur, Almadhor, Chander, Kumar, Veh. Commun. 35:100471, 2022) does not cite ROAD in its Crossref references.
- Verification: reference list only.

### A10. Khreasat & Villarrubia González, Sensors 26(10):2964, 2026: **yes**

### Relational modelling (structural transition + graph topology) — Khreasat et al., Sensors 2026
- Link: https://doi.org/10.3390/s26102964 ; full text via Europe PMC PMC13210679 (https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13210679/fullTextXML); preprint at https://www.preprints.org/manuscript/202603.1899
- Uses ROAD in its own experiments: yes. Sec. 5.1 says two public datasets are used, HCRL Car-Hacking and ROAD. Sec. 5.4 says models trained on HCRL are tested on ROAD.
- Verification: full text (Europe PMC).
- Other datasets in the paper: HCRL Car-Hacking (DoS, fuzzy, gear, RPM).
- ROAD data used: fuzzing, correlated-signal and "speedometer" attacks (Table 1). Table 2 gives frames and attack frames: fuzzing 561,890/24,200 (4.31%), correlated 527,478/8,461 (1.60%), speedometer 574,220/12,000 (2.09%). The paper does not say whether the injection or masquerade variants were used, or which capture numbers. ROAD normal traffic is used for calibration.
- Method: 200-frame sliding windows (Sec. 4.1). Each window gives 17 features: 8 statistical, 5 identifier-transition ("structural") and 4 graph-topology (degree statistics, transition entropy). The classifiers are LR, SVM, DT, KNN, RF and GB (scikit-learn defaults). Cross-dataset scoring uses a Mahalanobis anomaly model (Sec. 6.3).
- Labels: the cross-attack experiments are supervised (normal plus one attack type). The cross-dataset experiment trains the Mahalanobis model on HCRL normal traffic, with the threshold calibrated on ROAD normal traffic (Sec. 6.3, Table 9).
- Split and threshold: temporal 80/20 split by timestamp (Sec. 5.4). Cross-dataset: train on HCRL, test on ROAD. Threshold calibrated with 0–100% of ROAD normal traffic; the 100% setting reproduces Table 8.
- Task and evaluation unit: window-level binary detection. A window counts as malicious if it contains at least one attack frame (Sec. 4.1).
- Key ROAD results (ROC-AUC, Table 8, HCRL→ROAD; statistical / structural / graph+hybrid):
  - fuzzing 0.62 / 0.62 / 0.63
  - correlated 0.39 / 0.81 / 0.83
  - speedometer 0.49 / 0.41 / 0.43
  - Table 9 (graph+hybrid, by calibration fraction): with 0% ROAD calibration, fuzzing 0.6259, correlated 0.7922, speedometer 0.6531. With 10% or more, 0.6251, 0.8295 and 0.4255.
  - No within-ROAD training was done.
- Efficiency: 0.55 ms feature extraction per 200-frame window. Total time is 0.57 ms for LR and 3.05 ms for KNN, on an Intel i7 with 16 GB (Table 11). The paper also reports about 20 KB runtime memory for the LR pipeline (Sec. 4.5). No federated learning.
- Caveats:
  - ROAD is used only as a cross-vehicle test set.
  - The paper describes ROAD attacks as injected during on-road driving, and speedometer attacks as payload-only without new frames. That matches a masquerade capture, so the variant actually used is unclear.
  - Calibrating on ROAD normal traffic changes the ROC-AUC (Table 9), so the calibration is more than a threshold choice. Whether the calibration normal windows overlap the test normal windows is not stated.
  - The "at least one attack frame" window rule inflates the positive class.

### A11. Guang et al., IEEE IoT-J 2026 ("two public datasets"): **already on your known list**
- This is Haoran Guang et al., "A Novel Stealthy CAN Attack Detection Method for the Internet of Vehicles via Traffic Prediction and Reconstruction-Error-Based Weighted Entropy", DOI 10.1109/JIOT.2026.3717431. It is the known-list "stealthy-attack weighted-entropy paper (IoT-J 2026)", and agent 1's `a1_openalex.json` already covers it. The abstract says the method is validated on two public datasets and a real vehicle, and the OpenAlex reference list includes ROAD. Skip as a duplicate.

### A12. Swessi & Idoudi, AINA 2022: **unclear**
- Identified as "Comparative Study of Ensemble Learning Techniques for Fuzzy Attack Detection in In-Vehicle Networks", LNNS (AINA 2022), DOI 10.1007/978-3-030-99587-4_51.
- Evidence: the Crossref reference list (16 refs) includes the ROAD arXiv paper (Verma et al.), alongside OTIDS (Lee 2017) and GIDS (Seo 2018). No abstract is available from OpenAlex, Crossref, S2 or Springer, and the full text is closed. ROAD's three fuzzing captures would fit the topic, but I could not confirm their use.
- Verification: reference list only.

---

## Part B: other papers with ROAD experiments not on the known list

### MIDS (Bi-Mamba) — Liu et al., arXiv 2026
- Link: https://arxiv.org/abs/2606.18599 (v1, 17 Jun 2026). Code: https://github.com/vrmei/MIDS
- Uses ROAD in its own experiments: yes. Sec. VI-A1 says ROAD and CrySyS are incorporated to evaluate masquerade threats. ROAD has its own rows in Tables V and VI.
- Verification: full text (https://arxiv.org/html/2606.18599).
- Other datasets in the paper: the authors' Tesla Model 3 tampering dataset, CrySyS, OTIDS, CT&T (can-train-and-test).
- ROAD data used: the ROAD captures are not listed. Table V labels ROAD as "Tampering". Note that the paper cites the 2021 NDSS poster version of ROAD (Hollifield et al.), not the PLOS or arXiv paper.
- Method: non-overlapping windows of 100 frames, each frame being the ID plus 8 payload bytes. A dual stream combines an ID embedding with Bi-Mamba and a 1D-CNN over the payload, followed by weighted fusion and a 4-class head (Sec. V).
- Labels: supervised, multi-class, with class-weighted loss (Sec. VI-B).
- Split and threshold: unified 5-fold protocol. The data is cut into five contiguous temporal blocks with shuffle=False, stride equals window length (100), and a buffer of 100 frames separates train and test blocks (Sec. VI-A5). For the authors' own dataset, chunks of 1000 windows from different recordings are shuffled before folding. Whether ROAD got the same treatment is not stated. No separate threshold; argmax.
- Task and evaluation unit: window-level classification. Macro precision, recall, F1 and accuracy are averaged over folds.
- Key ROAD results:
  - Table V: precision 98.63%, recall 99.80%, F1 99.21%, accuracy 99.83%, FPR 0.17%, FNR 0.20%.
  - Table VI F1 on ROAD for the authors' re-trained baselines: DCNN 85.27 ± 10.29, CanTransformer 72.10 ± 8.18, CNN 66.19 ± 15.14, CANShield (simplified) 53.10 ± 4.59, MLP 20.76 ± 2.11.
  - The ROAD results are not split by attack.
- Efficiency: 4.121 M parameters and 1.147 ms single-window latency on an RTX 4090 at batch 1 (Table VII, not ROAD-specific). No FL.
- Caveats:
  - Table VI is captioned "cross-dataset", but it reports within-dataset 5-fold results.
  - The ROAD subset and the window-labelling rule for ROAD are not described.
  - The CANShield baseline was simplified, which the authors acknowledge.

### FluxGraph — Xiong et al., Research Square preprint 2026
- Link: https://doi.org/10.21203/rs.3.rs-9967125/v1 (PDF: https://www.researchsquare.com/article/rs-9967125/latest.pdf). It uses the Scientific Reports template and appears to be under review.
- Uses ROAD in its own experiments: yes. Table 5 is titled "ROAD dataset node classification results under StatGraph protocol".
- Verification: full text (preprint PDF).
- Other datasets in the paper: SMD, HAI and Car-Hacking (LiPar protocol).
- ROAD data used: the masquerade versions of max_speedometer, reverse_light_off and reverse_light_on (Table 5).
- Method: dynamic graph attention plus "flux memory" for time-series anomaly detection. For ROAD, the StatGraph graph construction is reused, with 12 input features, 32 hidden units and 6 output classes (Sec. 2.3.2).
- Labels: supervised node classification on ROAD (cross-entropy, 6 classes), even though the framework is pitched as unsupervised.
- Split and threshold: the StatGraph protocol, which the paper does not restate. The best validation-accuracy checkpoint over 200 epochs is kept (Sec. 2.3.2).
- Task and evaluation unit: graph node classification. Accuracy, precision, recall and F1 are reported per attack.
- Key ROAD results (Table 5, FluxGraph / StatGraph / ALoRa; the paper does not say whether the baseline numbers were re-run or copied):
  - F1: max-speedometer masquerade 0.6528 / 0.6206 / 0.3233; reverse-light-off masquerade 0.5751 / 0.1065 / 0.0562; reverse-light-on masquerade 0.4943 / 0.2104 / 0.2828.
  - Accuracy is about 0.98 for every method, which reflects the class imbalance.
- Efficiency / FL: none reported for ROAD.
- Caveats:
  - Preprint, not peer reviewed.
  - The origin of the baseline numbers is unclear.
  - The ROAD split is inherited from StatGraph rather than described.

### CA-QIRL (quantum-inspired RL for V2X/IoV) — Anwer et al., arXiv 2026
- Link: https://arxiv.org/abs/2606.07804 (v2)
- Uses ROAD in its own experiments: yes. ROAD is one of four IoV datasets (Table 2), with its own row in Tables 3, 8 and 9.
- Verification: full text (https://arxiv.org/html/2606.07804).
- Other datasets in the paper: CICIDS2017, UNSW-NB15, Car-Hacking, VeReMi, CAN-MIRGU, plus a V2X simulation.
- ROAD data used: all ambient and attack CSVs from the signal-extraction (decoded) directory, covering fabrication, masquerade and fuzzing. Signals with more than 60% missing values are dropped. A stratified sample of 150,000 rows with a 0.2% attack rate is used (Sec. 7.4.2).
- Method: a cost-sensitive DQN-style reinforcement-learning agent with quantum-inspired encoding and rewards. Per-row features are CAN ID, six signal values, inter-arrival time, signal differences and ID frequency.
- Labels: supervised (ROAD's Label column, 0/1).
- Split and threshold: stratified random row-level partitioning with SMOTE applied to the training part only. The ratio is stated as about 70/10/20 for CICIDS2017, and ROAD is described as following the same principles.
- Task and evaluation unit: per-row (frame) binary detection.
- Key ROAD results:
  - Table 3: accuracy 0.9779, F1 0.1662, recall 0.9851, TSS 0.9630, AUC 0.9962. DQN gets F1 0.2692 and TSS 0.9290; the ensemble gets F1 0.4806 and TSS 0.9211.
  - Table 8 (10 seeds): recall 0.9851 ± 0.0000 and TSS 0.9629 ± 0.0019.
- Efficiency: 52.7 µs inference latency on ROAD, versus 2257.8 µs for the ensemble (Table 3). No FL.
- Caveats:
  - Random per-row split of a 150k-row sample mixed across captures.
  - The low F1 shows that precision is very low.
  - The DQN TSS differs between Table 3 (0.9290) and Table 8 (0.9412).
  - The paper's leave-one-attack-out test reports near-random TSS on unseen attack types (stated as a general finding).

### Lightweight CNN-LSTM with payload splitting and label matching — Singh et al., IEEE Access 2026
- Link: https://doi.org/10.1109/ACCESS.2026.3675250 (Xplore document 11441352)
- Uses ROAD in its own experiments: yes. The abstract says evaluation is on "HCRL car-hacking and ORNL ROAD, in both multiclass and binary attack-detection settings".
- Verification: abstract only (Xplore returned 502).
- Other datasets in the paper: HCRL Car-Hacking.
- ROAD data used: masquerade and fabrication attacks, plus "combined attack scenarios".
- Method: feature engineering, payload splitting and "label matching" feeding a supervised CNN-LSTM detector.
- Labels: supervised.
- Split and threshold: not available.
- Task and evaluation unit: multiclass and binary detection. The unit is not stated in the abstract.
- Key ROAD results (abstract): F1 0.9976 for masquerade and 0.9578 for fabrication.
- Efficiency: parameter counts as low as 8.4% of transformer-based models (abstract). No FL.
- Caveats: the split and windowing are unknown, so the numbers cannot be compared yet.

### Toward a Real-Time IDS for Modern IVNs (MR-TCN) — Hellemans et al., IEEE T-ITS 2025
- Link: https://doi.org/10.1109/TITS.2025.3590301. Full text from a Leiden University repository copy: https://scholarlypublications.universiteitleiden.nl/download/1887/4303522/1?col=81522199340002711
- Uses ROAD in its own experiments: yes. Sec. IV says HCRL-CH and ROAD are used for CAN CC. The paper cites the arXiv version of ROAD.
- Verification: full text.
- Other datasets in the paper: TOW-IDS (automotive Ethernet), HCRL Car-Hacking, CAN FD (HCRL).
- ROAD data used: fuzzing, fabrication and masquerade. The Accelerator captures are excluded for lack of proper labels (footnote 6).
- Method: multi-resolution TCN on raw bytes. Each input is 64 consecutive frames, with a 4-byte ID and 8 data bytes per frame, giving a 12×64 matrix. The authors also build quantized FPGA accelerators (FINN).
- Labels: supervised.
- Split and threshold:
  - Windows are cut per trace (window 64, step 64, so no overlap for CAN), then pooled per class, then split 60/20/20 per class (Sec. IV).
  - The split is not described as chronological or by capture.
  - Decision threshold 0.5 (Sec. V-A.2).
- Task and evaluation unit: window-level classification.
- Key ROAD results: F1 99.7455% (Sec. V-A.2 text; Table V is an image in the PDF). The text also says a comparison model "fails to generalize on the ROAD dataset"; the page break cuts off the subject, which is probably the DWS baseline. No per-attack ROAD numbers in the text.
- Efficiency: real-time FPGA accelerators. Hardware results are given per protocol, but I did not extract ROAD-specific hardware F1. No FL.
- Caveats: windows from the same class are pooled across traces before the split, so windows from one capture can fall in both train and test.

### ATHENA (vehicle–cloud rule mining with physical knowledge) — Wang et al., arXiv 2025
- Link: https://arxiv.org/abs/2503.17067
- Uses ROAD in its own experiments: yes. The abstract reports comparative experiments on ROAD, and Tables II–IV are all on ROAD.
- Verification: full text (https://arxiv.org/html/2503.17067).
- Other datasets in the paper: none for experiments. Sec. IV-D only explains why ROAD was chosen.
- ROAD data used: the injection and masquerade versions of correlated_signal, max_engine_coolant_temp, max_speedometer and reverse_light (Table II). Reverse light has a single row, so on and off are not reported separately.
- Method:
  - In the cloud, multi-distribution mixture-model clustering plus physical knowledge produces a payload rule bank (PCVS module).
  - In the vehicle, an LSTM generates time rules.
  - Detection is rule matching on the vehicle terminal.
- Labels: rule mining from data. The text I read did not make clear which traffic (normal-only or labelled) the rules are mined from.
- Split and threshold: not described.
- Task and evaluation unit: frame classification as attack or normal. The masquerade module outputs hard labels, so no AUC is given for those rows.
- Key ROAD results:
  - Table II, injection F1: correlated 0.9718, coolant 0.9885, speedometer 0.9708, reverse-light 0.9849.
  - Table II, masquerade F1: correlated 0.9166, coolant 0.7138, speedometer 0.8663, reverse-light 0.7115.
  - Table III average: accuracy 0.950, F1 0.8905, AUC 0.99. Baseline F1 values: EfficientNet 0.5236, MobileNet 0.5132, MLP 0.5227, RF 0.3752, CANet 0.3585.
- Efficiency: the vehicle terminal is simulated on a Jetson Orin Nano (Table I). No FL.
- Caveats:
  - No train/test split is described.
  - For the masquerade rows, the reported F1 is below the harmonic mean of the listed precision and recall. For correlated-signal masquerade, P = 0.9996 and R = 0.9563 imply about 0.98, but F1 = 0.9166 is listed. The averaging scheme is therefore unclear.
  - The Accelerator captures are not used.
  - This is a preprint; I found no venue.

### CNN with multi-scale CAN-ID histograms — Baldini, Information 2023
- Link: https://doi.org/10.3390/info14110605 (PDF: https://www.mdpi.com/2078-2489/14/11/605/pdf)
- Uses ROAD in its own experiments: yes. Sec. 3.4 describes the ROAD data, and Sec. 4 and Table 7 report ROAD results.
- Verification: full text.
- Other datasets in the paper: HCRL Car-Hacking.
- ROAD data used: fuzzing plus the five targeted-ID (fabrication) attacks: correlated signal, max coolant, max speedometer, reverse-light off and on (Sec. 3.4, Table 3 message counts). No masquerade captures.
- Method: per non-overlapping window, histograms of 1-, 2- and 3-ID sequences (multi-scale dictionaries) feed a 1D CNN. Payload is not used.
- Labels: supervised, multi-class.
- Split and threshold: windows are split randomly 3/4 train and 1/4 test, with 1/10 of training used for validation, repeated 10 times over 4 folds (40 runs) (workflow step 8). Hyper-parameters PD = 70 and WS = 300 were picked for ROAD from the same experiments (Sec. 4.1).
- Task and evaluation unit: window-level classification.
- Key ROAD results (Table 7): error rate 0.0022, miss rate 0.01642, false discovery rate 0.0542.
- Efficiency / FL: none.
- Caveats:
  - Random window split within captures.
  - Hyper-parameters were tuned on the reported results.
  - The ID-only features cannot see masquerade attacks, which are not tested.

### Characteristic functions vs ANN — Chevalier et al., Informatics and Automation 20(4), 2021
- Link: https://doi.org/10.15622/ia.20.4.4 (PDF: https://ia.spcras.ru/index.php/sp/article/download/15028/14982)
- Uses ROAD in its own experiments: yes. Sec. 3 says the ORNL "Road data set" was used to evaluate the work.
- Verification: full text.
- Other datasets in the paper: none in this paper. Their earlier work used other sets.
- ROAD data used: per-capture scenarios for correlated signal 1–3, fuzzing 1–3, max coolant, max speedometer 1–3, and reverse-light off/on 1–3, each with masquerade ("m") variants. The Accelerator captures are excluded (Sec. 3). The authors relabelled frames from the metadata.
- Method:
  - CF: per-ID "characteristic function" rules (value sets and bounded differentials) learned from legitimate messages.
  - NN: a feed-forward network with about 1200 parameters, trained per scenario on the non-masquerade logs.
  - NN′: a variant trained with artificially generated intrusions.
- Labels: CF uses legitimate traffic. The NN is supervised.
- Split and threshold: not clearly separated. The NN was trained for 20 epochs with a 0.2 validation split, and the test set seems to come from the same scenario logs.
- Task and evaluation unit: per-message classification.
- Key ROAD results (Table 2, F1):
  - CF scores 1.0 on all injection captures and most masquerade captures. The exceptions are reverse-light-off masquerade 3 (0) and reverse-light-on masquerade 1/2/3 (0.001, 0.340, 0.578).
  - The NN scores 0 on max coolant and on its masquerade variant.
- Efficiency: CF is reported as an order of magnitude faster than the NN (abstract). No FL.
- Caveats: train and test are probably drawn from the same captures, and per-capture results are reported with no held-out captures.

### Log-ratio oversampling + outlier detection + metric learning — Jin et al., Information Sciences 579, 2021: **likely yes, secondary evidence only**
- Link: https://doi.org/10.1016/j.ins.2021.08.010
- Uses ROAD in its own experiments: likely. Baldini (Information 2023, Sec. 3.4) says it used "the same set of attacks used in [30]", where [30] is Jin et al. Baldini's Table 7 lists [30] on the ROAD data set. The OpenAlex reference list of Jin et al. includes ROAD.
- Verification: secondary (a citing paper) plus the reference list. I did not see the abstract or full text (Elsevier, closed).
- ROAD data used: per Baldini, fuzzing plus the five targeted-ID fabrication attacks.
- Key ROAD results (as reported by Baldini, Table 7): error rate 0.001, miss rate 0.002, false discovery rate 0.002.
- Caveats: Baldini notes that Jin et al. oversampled and removed outliers, which significantly changed the original data (Sec. 4.4).

### XiveNet hybrid CAN testbed — Lambert et al., ISPDC 2024
- Link: https://doi.org/10.1109/ISPDC62236.2024.10705390
- Uses ROAD in its own experiments: yes, as replayed traffic. The abstract says experiments with "Oak Ridge National Laboratories Road Data Set" traffic show that the testbed replicates a real vehicle, and that "ORNL's timing-based intrusion detection" was run on the testbed and produced alerts.
- Verification: abstract only (Semantic Scholar).
- Method: testbed validation and replay. This is not a new IDS.
- Key ROAD results: no numbers in the abstract.
- Caveats: this is not a detection benchmark. List it only if testbed uses count.

### READ-Bench (historical-case retrieval for time-series diagnosis) — Pastrana et al., arXiv 2026
- Link: https://arxiv.org/abs/2609.32123
- Uses ROAD in its own experiments: yes. ROAD is one of 12 diagnostic datasets (Table 3).
- Verification: full text.
- ROAD data used: multivariate ROAD signals (the text states 664 channels). The relevance label is "attack family and variant", and the split is by capture (dataset protocol table).
- Task and evaluation unit: retrieval of historical windows with the same attack class. This is not intrusion detection.
- Key ROAD results: per-dataset retrieval scores appear in the main tables. I did not extract them because the task is not intrusion detection.
- Caveats: probably out of scope for an IDS results table. Worth a footnote as a non-IDS use.

### Unclear (cite ROAD per OpenAlex; dataset use not confirmable)
- DriveGuardAI (Tobaly, Zalevsky, Yaniv; IEEE Access 2026, DOI 10.1109/ACCESS.2026.3746154). This is capture-scenario classification with labels per capture, and the abstract gives "three splits of 12 captures each". Main-to-fusion Macro-F1 goes from 0.7181 to 0.7271, 0.5350 to 0.5750, and 0.7213 to 0.7291. The abstract does not name the dataset, and Xplore was blocked. If it is ROAD, it is a rare capture-held-out evaluation.
- Springer chapters with no abstract available. All cite ROAD per OpenAlex:
  - ITC-IDS (LNCS 2026, 10.1007/978-981-92-7531-1_27)
  - CANDLe reproducible DL benchmark (LNCS 2026, 10.1007/978-3-032-42936-0_20)
  - Few-shot MAML IVN IDS (LNICST 2026, 10.1007/978-3-032-23450-6_16)
  - Explainable CAN IDS via feature extraction (LNCS 2025/26, 10.1007/978-981-95-7394-3_31)
  - Multi-agent attack-and-defense framework (LNDECT 2026, 10.1007/978-3-032-29561-3_13)
  - DL-driven detection in vehicular communication (SCI 2025, 10.1007/978-981-96-5190-0_12)
- Assiri, Saudi J. Appl. Sci. Technol. 2026 (10.63908/tebrb211). The abstract names CICIDS2017 and a "CAN BUS intrusion dataset" without saying which one. The journal PDF returned 403.
- TTIDS (IEEE Access 2022, 10.1109/ACCESS.2022.3174356). The abstract says evaluation was on "two real vehicles", and the OpenAlex full-text index matches "Real ORNL Automotive Dynamometer". Xplore was blocked.
- Dynamic-voting explainable RF IDS (ICACT 2022), which uses "two publicly available datasets".
- Systematic Evaluation of Automotive IDS Datasets (CSCS 2022), which computes dataset metrics.
- Static analysis of CAN communication (Eur. J. Security Research 2021).
- In-vehicle detection of targeted CAN bus attacks (ARES 2021). Its abstract says the authors model and simulate their own targeted attacks.
- Not checked (closed, no abstract, and no ROAD in their OpenAlex references): the federated IoT-J 2026 papers "Clustered FL … Temporal CNN" (Darwaish et al.), RDFL-IDS (Huang et al.), and VECADF.

### Checked and excluded (no ROAD experiments)
- CAN-QA (ICCCN 2026, arXiv 2604.24935): the benchmark is built on Car Hacking. ROAD is cited via its Zenodo record in related work only.
- HW/SW CNN-MLP FPGA accelerator (Research Square 2026): OTIDS only.
- FedLiTeCAN (Ad Hoc Networks 2026, arXiv 2512.24088): no ROAD.
- Deep Defence on Wheels (ACM TECS 2026, arXiv 2610.07489): no ROAD.
- Two-stage threshold+RF IDS (Electronics 15:2239, 2026): OTIDS only.
- Compact dual-stream TCN (Future Internet 2026): ROAD appears only in its related-work table.
- SMRD Siamese multi-view (Sensors 2026): V2X data.
- Digital-twin powertrain IDS (arXiv 2608.17093): no ROAD.
- Adversarial resilience of automotive IDS (ACM TCPS 2025, arXiv 2506.10620): ROAD in references only.
- Scalable hierarchical IoV IDS (IoT-J 2025, arXiv 2505.16215): ROAD only in its related-work table.
- Sci. Rep. 2025 "Securing the CAN bus using deep learning": the abstract lists Car Hacking, Survival Analysis and OTIDS.
- FSL-IDS (IoT-J 2025) and MSC-IDS (IoT-J 2026): Car-Hacking only per the abstracts.
- X-CANIDS (TVT 2023): states that ROAD could not be used because it was recorded on a dynamometer.
- RX-ADS (T-ITS 2023), NDN automotive (ITSC 2022), and the AutoSec 2022 repeatable-evaluation framework: ROAD in references only.
- Digital-twin CAN IDS evaluation (IJPCC 2025): cites ROAD only.
- Sharmin et al. JCS 2024 review (arXiv 2402.06904): a review with no experiments of its own.
- CAIBA, FedBERT-VANET, the path-inference attack paper, and networked control-systems IDS: no ROAD.
- CANival (Veh. Commun. 2024): the original repository evaluates on X-CANIDS and SynCAN only. A third-party re-implementation adds ROAD (see below).

### Code-only leads (GitHub/Zenodo; no paper text checked)
- BusRecall (Kutlu et al., Zenodo 10.5281/zenodo.21889098, 2026). This is the replication package for "What adaptation costs: source-vehicle forgetting in cross-vehicle CAN intrusion detection". It compares continual learning over 24 task orders on can-train-and-test and "the ORNL ROAD dataset" (Zenodo description). I found no paper text.
- dql529/ids-benchmark-validity-audit (Di, Du, Chen, Deng, NUAA; Zenodo 10.5281/zenodo.23321428) accompanies a manuscript on physically implausible timestamps in CAN IDS benchmarks. The README says all 45 ROAD captures have median inter-frame gaps of exactly 1 or 2 µs, and that 64.1% of gaps fall below the protocol's physical floor. If confirmed, this is a caveat for any timing-based ROAD result.
- Mohamedsaied8/Paper_FTC2026 compares transformer encoder, decoder and encoder-decoder IDS on ORNL ROAD, with latency and INT8 benchmarks. It is probably an FTC 2026 paper that I did not find.
- Etrlnx/pjt_1 ("Vaahan", explainable graph-transformer autoencoder). The README reports zero-day ROAD results with 6-fold capture rotation: ROC-AUC 0.967 ± 0.005 and F1 72.9% ± 14.8%.
- keeratpreet/canival-can-ids re-implements CANival on SynCAN, X-CANIDS and ROAD. The README says scoring only the attacked ID, taken from `capture_metadata.json`, raised ROAD injection F1 from 0.165 to 0.926. That uses attack metadata at test time.
- ihmorol/pinn-cps-robo: physics-residual masquerade detection on ROAD (research project, no results).
- hongsh1126/carla-cross-layer-ids: ROAD validation scripts for a draft manuscript.
- Tarun-Pradeep/CAN-ShieldNet and crakashp2905-hub/CAN-Bus-IDS: student projects with the same ROAD table (RF accuracy 75.27%, AUC 84.54%).
- Musabnouman/can-bus-ids-cnn-lstm-vae: MATLAB pipelines including ROAD; the corrected code has not been re-run.
- mzaheen610/CAN-Intrusion-Detection-System: merges CAN-MIRGU, ROAD and Car Hacking.

### Citation variants seen (relevant to "cites only arXiv/Zenodo/ORNL page")
- MIDS cites ROAD through the 2021 NDSS poster (Hollifield et al., ref. [15]); see https://www.ndss-symposium.org/wp-content/uploads/NDSS2021posters_paper_20.pdf. OpenAlex does not list MIDS as a citer of the PLOS/arXiv record. I found it through the OpenAlex full-text and abstract searches.
- MR-TCN, the hierarchical IoV IDS, RX-ADS, NDN-ITSC and X-CANIDS cite arXiv 2012.14600. CAN-QA cites the Zenodo dataset record.
- OpenAlex resolves the PLOS DOI, the arXiv DOI and Zenodo 10462796 to the same work, so OpenAlex citer lists already include arXiv-only and Zenodo-only citers. Citers of the old 0xsam.com/road page are not indexed. A web search for that URL found only the NDSS poster.

---

## Summary table

| Paper | Uses ROAD? | Verification | Headline ROAD number |
|---|---|---|---|
| A1 CANtropy (VehicleSec 2023) | No (SynCAN only; repo supports ROAD) | Full text | – |
| A2 Islam et al. graph IDS (T-ITS) | No (HCRL) | Full text (arXiv v2) | – |
| A2 GGNB (Veh. Commun.) | No (HCRL) | Full text (arXiv) + refs | – |
| A2 Refat et al. 2021 | No (likely) | Reference list | – |
| A3 NovelADS (T-ITS 2022) | No (Car-Hacking attacks) | Abstract + refs | – |
| A4 CANova (C&S 2023) | No (high confidence) | Abstract + reference list | – |
| A5 Pollicino et al. (TCPS) | No (own dataset) | Full text (arXiv v1) | – |
| A6 CANdito (CSCML 2023) | No (ReCAN) | Full text v1 + final refs | – |
| A7 Sharmin et al. (ICSCA 2023) | Yes | Abstract only | No numbers in abstract (entropy/frequency IDS best) |
| A8 DESC-IDS (FGCS) | Unclear, likely (cites ROAD) | Reference list only | 98.80% ORNL accuracy from your note, not verified |
| A9 Alqahtani & Kumar IDS-IVN (CEE 2022) | Unclear (cites ROAD arXiv) | Reference list only | – |
| A10 Khreasat (Sensors 2026) | Yes (cross-dataset test) | Full text (Europe PMC) | HCRL→ROAD ROC-AUC 0.83 correlated, 0.63 fuzzing, 0.43 speedometer (Table 8) |
| A11 Guang et al. (IoT-J 2026) | Duplicate of known stealthy weighted-entropy paper | Abstract | – |
| A12 Swessi & Idoudi (AINA 2022) | Unclear (cites ROAD) | Reference list only | – |
| B MIDS (arXiv 2026) | Yes | Full text | F1 99.21%, FPR 0.17% (Table V) |
| B FluxGraph (Research Square 2026) | Yes (3 masquerade attacks) | Full text (preprint) | F1 0.653 / 0.575 / 0.494 (speedometer / RL-off / RL-on masquerade, Table 5) |
| B CA-QIRL (arXiv 2026) | Yes (decoded signals, row sample) | Full text | Recall 0.985, TSS 0.963, F1 0.166 (Table 3) |
| B Singh et al. CNN-LSTM (IEEE Access 2026) | Yes | Abstract only | F1 0.9976 masquerade, 0.9578 fabrication |
| B MR-TCN, Hellemans et al. (T-ITS 2025) | Yes | Full text | F1 99.7455% (Sec. V-A.2) |
| B ATHENA (arXiv 2025) | Yes | Full text | Avg F1 0.8905, AUC 0.99 (Table III); masquerade F1 0.71–0.92 |
| B Baldini (Information 2023) | Yes (fuzzing + 5 fabrication) | Full text | Error rate 0.0022, miss rate 0.0164 (Table 7) |
| B Chevalier et al. (Inf. & Autom. 2021) | Yes (per capture) | Full text | CF F1 = 1.0 on most captures; RL masquerade 0–0.58 (Table 2) |
| B Jin et al. (Inf. Sci. 2021) | Likely yes | Secondary (Baldini) + refs | Error rate 0.001 (as reported in Baldini Table 7) |
| B XiveNet testbed (ISPDC 2024) | Yes (traffic replay) | Abstract only | No numbers |
| B READ-Bench (arXiv 2026) | Yes (retrieval, not IDS) | Full text | Not extracted (non-IDS task) |
| B DriveGuardAI (IEEE Access 2026) | Unclear | Abstract only | Macro-F1 0.727 / 0.575 / 0.729 over 3 capture splits (dataset not named) |
| B BusRecall (Zenodo 2026) | Yes per package description | Code only | – |
| B Timestamp audit (Di et al., GitHub/Zenodo) | Yes (data audit) | Code only | README: 64.1% of ROAD inter-frame gaps below the physical floor |

---

# 知識蒸餾的做法比較（2026-12-18，主對話）

使用者 12/18：「我想要參考一下其他論文的蒸餾方式」，目的是找相關研究，也找能改學生弱點的做法。範圍選 CAN 入侵偵測的蒸餾、異常偵測的師生蒸餾、語言模型壓縮（不含聯邦蒸餾）。

- 查證：CANMentor 🟡（子代理讀 arXiv HTML 全文）；Hong & Kang 📄 摘要＋作者程式 ✅；其餘 14 篇 ✅（主對話用 pypdf 讀原文 PDF 的方法段和結果段）。
- KDBC、MKF-ADS、WCNC 2026、ICCCN 2026 是［學校授權］論文，這裡只摘要做法，PDF 不外傳。原檔在 `C:\Users\asd45\thesis\論文文件\08-參考文獻\論文庫\07 知識蒸餾與大模型\`；其他的是 arXiv 公開版。

老師可以教學生五種東西：分類機率（攻擊 0.9、正常 0.1）、異常分數（7.2）、排序（窗 A 比窗 B 可疑）、特徵（一串數字）、注意力（哪幾條報文互相參考）。我們的老師是填空打分，沒有分類機率，所以只能教分數、特徵、排序。

## CAN 入侵偵測的蒸餾

| 論文 | 老師 → 學生 | 學什麼 | 損失 | 要攻擊標籤？ | 查證 |
|---|---|---|---|---|---|
| LSF-IDM（Cheng et al., arXiv 2308.01237, 2023） | bert-base（110M）→ BiLSTM 或 DNN | 分類機率 | α·CE ＋ (1−α)·soft CE（有溫度）；論文沒寫 α 和溫度的值 | 要（Car-Hacking） | ✅ |
| KDBC（Li et al., IEEE TIFS 20, 2025）［學校授權］ | BERT → CNN-BiLSTM | 分類 logits | α·BCE ＋ (1−α)·T²·KL，α=0.5，Adam lr 2e-4；溫度值沒寫 | 要 | ✅ |
| KD-GAT（Frenken et al., 預印本 2025） | 多層 GAT → 小 GAT（老師的 6.32%） | logits | α·硬標籤 ＋ (1−α)·KL；先監督預訓練再蒸餾 | 要；can-train-and-test 因類別不平衡變差 | ✅ |
| MKF-ADS（Cheng et al., IEEE TVT 74(9), 2025）［學校授權］ | PatchST → Conv1D＋BiLSTM＋注意力 | 老師的訊號預測 | α·MAE ＋ β·KL；分數＝預測誤差，閾值＝正常報文的 μ＋Kσ | 不用分類標籤（預測式）；有在 ROAD 測 | ✅ |
| CANMentor（arXiv 2611.07853, 2026） | Qwen2.5 或 OPT＋LoRA → BiLSTM（<1 MB） | 分類機率 | 熵加權 τ²·KL（τ=2）＋ 0.2·KL(錨＝蒸餾前的學生)；只送信心 <0.90 的窗 | 要 | 🟡 |
| WCNC 2026、ICCCN 2026（Pourmiri & Eslami）［學校授權］ | CNN／LSTM／Transformer → 決策樹（Trustee，C++） | 老師的預測標籤 | 決策樹擬合老師標籤；ICCCN 把正常樣本加權 ×5，正常的誤報 31.4% → 13.8% | 要 | ✅ |

這 7 篇裡 6 篇學分類機率、要攻擊標籤；方法都沒有聯邦（全文「federated」最多出現 2 次，只在背景段）。我們是不用攻擊標籤、學分數＋特徵、再接聯邦，在這組論文裡沒有重疊。

## 異常偵測的師生蒸餾

| 論文 | 老師 → 學生 | 學什麼 | 損失與重點 | 訓練資料 | 查證 |
|---|---|---|---|---|---|
| Uninformed Students（Bergmann et al., arXiv 1911.02357） | 預訓練網路 → M 個同架構學生 | 局部特徵（標準化） | MSE；分數＝學生平均和老師的誤差＋學生彼此的分歧 | 只用正常 | ✅ |
| STFPM（Wang et al., arXiv 2103.04257） | ImageNet ResNet18 → 同架構學生 | 多層特徵 | 正規化後的 ℓ2（相當於 cosine），各層相加 | 只用正常 | ✅ |
| Reverse Distillation（Deng & Li, arXiv 2201.10703） | 老師編碼器 → 瓶頸 → 學生解碼器 | 多層特徵 | 1−cosine 多層加總；MVTec 影像 AUROC 98.5% | 只用正常 | ✅ |
| EfficientAD（Batzner et al., arXiv 2303.14535） | PDN（從 WideResNet-101 蒸出）→ 學生 | 特徵 | 只學誤差最大的 0.1%（p_hard=0.999），原文說是為了減少正常圖上的誤報；ImageNet 圖上把學生輸出壓到 0，讓它不要在正常以外的圖也模仿老師；兩張異常圖先用分位數對齊再平均 | 正常＋外部圖 | ✅ |
| Hong & Kang（KBS 295:111842, 2024） | 大的一類偵測器 → ResNet18 | 標準化分數 | MSE ＋ margin ranking（外部離群圖要比正常高 0.5） | 正常＋外部離群圖 | 📄＋程式 ✅ |
| AnoMix（Cho et al., arXiv 2610.29063, NeurIPS 2026） | 多個時間序列偵測器 → 不到 80K 參數 | 成對排序 | CoRank：加權 log(1+e^(−y·d))；macro V-PR 直接回歸 67.97% → CoRank 73.93% | 不用標籤 | ✅ |

前四篇推論時老師要在場（分數＝老師和學生的差）。我們車上沒有老師，只能借訓練技巧。

## 語言模型壓縮

| 論文 | 老師 → 學生 | 學什麼 | 損失與重點 | 成效 | 查證 |
|---|---|---|---|---|---|
| DistilBERT（Sanh et al., arXiv 1910.01108） | BERT-base → 6 層，用老師隔層權重初始化 | 輸出機率＋隱藏層方向 | soft CE＋MLM＋cosine。GLUE 消融：拿掉 soft CE −2.96、拿掉 cosine −1.46、拿掉 MLM −0.31、隨機初始化 −3.69 | 保留 97%，參數少 40%，快 60% | ✅ |
| TinyBERT（Jiao et al., arXiv 1909.10351） | BERT-base → 4 層 | 嵌入、隱藏層、注意力、輸出 | 隱藏層 MSE(H_S·W_h, H_T)（W_h 可學投影）、注意力 MSE、soft CE（t=1）；通用＋任務兩階段，資料擴增（遮蓋後換成 BERT 前 K 名） | TinyBERT4 保留 96.8% | ✅ |
| MiniLM（Wang et al., arXiv 2002.10957） | BERT-base → 小 Transformer | 最後一層的注意力分布＋value 關係 | 兩個 KL；學生很小時先蒸一個助教模型 | 參數 50% 時保留 >99% | ✅ |

我們的三項損失：填空 ≈ DistilBERT 的 MLM 項；分數 ≈ Hong & Kang；特徵（學生 128 維經 Linear 到 32 維）≈ TinyBERT 的 W_h。

## 用我們的限制篩選

| 限制 | 排除的做法 |
|---|---|
| 老師不看攻擊標籤（填空打分） | 學分類機率：LSF-IDM、KDBC、KD-GAT、CANMentor |
| 車上沒有老師 | 推論時要老師：STFPM、Reverse Distillation、Uninformed Students、EfficientAD（只能借訓練技巧） |
| 學生要小、要快 | 多個學生的集成 |
| 老師 768 維 12 層，學生 128 維 4 層 | DistilBERT 的隔層複製權重 |

剩下可用的是分數蒸餾、排序、加投影的特徵蒸餾、注意力關係，以及加重正常窗、錨定、只學大誤差等訓練技巧。現在的「填空＋分數＋特徵」在這個範圍內。

## 可以拿來改學生弱點的做法（候選，都還沒做）

弱點一：沒見過的攻擊（測試集 `correlated_signal` 5.9%、`accelerator` 10.3%）。弱點二：分數頭在攻擊前後的正常段誤報（Moriano 開發集 main 0.822、S1 0.893；測試集 0.765、0.957）。

| # | 做法 | 出處 | 針對 | 套到我們 | 成本 |
|---|---|---|---|---|---|
| 1 | 加重正常窗 | ICCCN ✅ | 弱點二 | 知識包 8,192 窗裡 1,443 是攻擊窗（17.6%）；分數蒸餾時提高正常窗比例 | 只改取樣 |
| 2 | 只學誤差最大的部分 | EfficientAD ✅ | 弱點二 | 分數或特徵 MSE 只取前 x% 大的誤差 | 一行 |
| 3 | 錨定項 | CANMentor 🟡 | 弱點二 | 讓學生在本地正常窗上不要偏離 S1 | 多載入一份 S1 |
| 4 | 排序取代分數回歸 | AnoMix ✅、Hong & Kang ✅ | 兩個都有 | 分數頭學「A 比 B 可疑」，不學絕對值 | 換損失 |
| 5 | 改融合方式 | EfficientAD ✅ | 弱點一 | max 改平均；測試集 `correlated_signal` injection 只看填空 19.0%、融合後 10.1%（要開發集也看得到才算數） | 只改評估 |
| 6 | 學注意力關係 | MiniLM ✅ | 弱點一 | 學老師最後一層注意力；頭數不同要處理 | 假設，沒證據 |
| 7 | 多個學生，分歧當分數 | Uninformed Students ✅ | 弱點一 | 2–3 個分數頭 | 推論變 2–3 倍 |

要做的話先在 `docs/steps/` 事前登記，只用開發集。處理順序和停止規則見 [Student 現況與定案前的處理](student-status-20261218.md)。
