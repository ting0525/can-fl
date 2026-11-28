# 參考論文核對紀錄（2026-11-27，給「老師模型：訓練方法、結果、跟論文比較」投影片）

投影片「訓練方法跟論文對照」用到的論文說法，這次逐一回到原文核對。

**怎麼核對的**
- 代理（web-fetch）先讀原文，摘出引句和出處。
- 接著 Claude 用 `quotecheck.py` 自己下載原文頁面（arXiv／ar5iv HTML、GitHub README），確認引句一字不差地出現在原文裡。結果存在 `.build/quotecheck.json`。
- CANBERT、El Boukkouri 的 PDF 由 Claude 用 pypdf 抽出全文後核對（`.build/pdfcheck.py`）。
- 這幾個腳本和結果都放在 `.build/`；PDF 本身沒放進來。

**標記**照 `docs/claims/README.md`：
- ✅ Claude 看過原文那段
- 🟡 只有代理或 Codex 讀過
- 📄 只看了摘要

## 這次核對過的（✅）

| 論文 | 用在投影片哪裡 | 原文（短引） | 出處 |
|---|---|---|---|
| Gururangan 等 2020，*Don't Stop Pretraining*（ACL 2020，arXiv 2004.10964） | 從公開預訓練權重繼續練（新做法的依據） | 「we continue pretraining RoBERTa on a large corpus of unlabeled domain-specific text」；TAPT：「pretraining on the unlabeled training set for a given task」 | §3、§4 |
| 同上 | 學習率、β、暖身、學習率下降 | 「When we used a batch size of 256, we used a maximum learning rate of 0.0001」；表 13：Adam epsilon 1e-6、Adam beta weights 0.9, 0.98、Weight decay 0.01、Warmup proportion 0.06、learning rate decay linear | 附錄 B、表 13 |
| 同上 | TAPT 的遮蓋比例 | 「using the masking probability of 0.15」 | 附錄 B |
| 同上 | 領域適應有用 | 「we observe that DAPT improves over RoBERTa in all domains」 | §3.2 |
| Liu 等 2019，RoBERTa（arXiv 1907.11692） | β2＝0.98 的理由 | 「setting β2=0.98 to improve stability when training with large batch sizes」 | §3.1 |
| 同上 | 6% 暖身、線性降到 0 | 「with a linear warmup for the first 6% of steps followed by a linear decay to 0」 | §5.1 |
| 同上（獨立校對後補查） | 選 checkpoint 用開發集 | 「We finetune for 10 epochs and perform early stopping based on each task’s evaluation metric on the dev set.」 | §5.1 |
| Devlin 等 2019，BERT（arXiv 1810.04805） | 遮 15%、80/10/10 | 「we mask 15% of all WordPiece tokens in each sequence at random」；「the [MASK] token 80% of the time」 | §3.1 |
| Google BERT README（Whole Word Masking，2019-05-31） | 整條報文一起遮的類比 | 「we always mask *all* of the the tokens corresponding to a word at once. The overall masking rate remains the same.」 | README 的 2019-05-31 消息 |
| Joshi 等 2020，SpanBERT（arXiv 1907.10529） | 遮連續片段的類比 | 「With the exception of coreference resolution, masking random spans is preferable to other strategies.」 | §6.1 |
| Warner 等 2024，ModernBERT（arXiv 2412.13663v2） | 模型大小、預訓練遮 30% | 「total parameter count of 149 and 395 million」；「22 and 28 layers」；「native sequence length of 8,192 tokens」；「use a masking rate of 30 percent, as the original rate of 15 percent has since been shown to be sub-optimal」；表 3：Betas (0.90, 0.98) | §2.1.3、§2.2.2、§5、附錄 A |
| Wettig 等 2023，*Should You Mask 15%…*（arXiv 2202.08005） | 遮蓋比例跟模型大小、只用 [MASK] | 「masking 40% outperforms 15% for BERT-large size models」；「large models take 40% as the optimal masking rate; base models take 20% and medium models take 15%」；「The 80-10-10 rule performs worse than simply using all [MASK]」；「we suggest to use only [MASK] for MLM pre-training」 | 摘要、§3、§7 |
| Alkhatib 等 2022，CAN-BERT（AICCSA 2022，arXiv 2210.09439） | 最接近的 CAN 論文 | 「only normal data are used for training」；「the total number of transformer encoder layers as 4」；序列長度「16, 32, 64, 128 and 256」；「early stopping for a total number of 200 epochs and a patience of 10 epochs」；遮蓋率和注意力頭數「tuned based on a validation set」（表 II 遮蓋率 0.45、候選 5）；「we use the F1-score metric」 | §IV.A、§V.A、§V.C、§VI.A、表 II |
| Lee 等，LAnoBERT（arXiv 2111.09564；Applied Soft Computing 2023） | 只用正常資料、從零、取最高 5 個 | 「Training is initiated from scratch using the initialized BERT」；「The log sequences used for training are all normal logs.」；「masking was conducted in this study at 20%」；「k is set to 5」；「The best F1 score threshold cannot be determined in advance」；表 5 預訓練版 Thunderbird AUROC 0.3505 | §4.2、§4.3.3、§4.3.4、§5.3、表 5 |
| Guo 等 2021，LogBERT（arXiv 2103.04475） | 只用正常資料、在驗證集調參數 | 「only normal log sequences」；g、r「will be tuned based on a validation set」 | §3.1、§3.3 |
| Nwafor、Olufowobi 2022，CANBERT（ICMLA 2022，作者 PDF） | CAN 上遮 15%、從零、再監督式微調 | 「training our bidirectional encoder model from scratch」；Byte-level BPE 斷詞；正常駕駛資料上「15% of the data is masked for training」；再用已標註的攻擊資料微調；批次 64、Adam、學習率 1e-5、64/20/16 切分 | §V、§VI |
| Li、Fu 2023，SecureBERT／LLaMA-2 CAN IDS（arXiv 2311.12074） | 用預訓練模型原本的斷詞器讀 CAN（監督式） | 「using the tokenizer associated with the transformer model」；「a customized tokenizer based on the original RoBERTa tokenizer」 | §III-C、§IV-A |
| El Boukkouri 等 2022（LREC 2022，pp. 2626–2633） | 從零 vs 繼續預訓練、同一套設定 | 每個完整預訓練階段都是「Step 1 3,519 updates … Step 2 782 more updates」；摘要：「the initial corpus only has a weak influence on the performance of BERT models when these are further pre-trained on a medical corpus」 | §4.3.1、摘要 |
| Salazar 等 2020，MLM Scoring（arXiv 1910.14659） | 標準打分是一次遮一個詞元 | 「computed by masking tokens one by one」；「(|W| inference passes)」 | 摘要、§2.2 |
| Sun 等 2019，*How to Fine-Tune BERT for Text Classification?*（arXiv 1905.05583） | 每 32 條一段讀的類比（長文切段） | 「The input text is firstly divided into k=L/510 fractions」；「we use mean pooling, max pooling and self-attention to combine the representations of all the fractions」。**但**「The truncation method of head+tail achieves the best performance」：切段在他們的分類任務裡不是最好的 | §5.3.1、表 2 |
| ModernBERT（同上，第二輪 `quotecheck2.py`） | 超參數對照頁 | 「ModernBERT base has a hidden size of 768」；「We use the StableAdamW optimizer」；「a modified trapezoidal Learning Rate (LR) schedule」；「We trained ModernBERT-base at a constant LR of 8e-4 for 1.7 trillion tokens following a 3 billion token warmup」 | §2.1.3、§2.2.2 |
| CAN-BERT（同上，第二輪） | 超參數對照頁 | 表 II：d_model 256、d_ff 512、h 1、P_drop 0.1、m 0.45、# Candidates 5、Adam β1 0.9、β2 0.999、Learning rate 0.001、Batch size 32、# Epochs 200、Patience 10；「a single attention head is sufficiant [sic] to detect different types of intrusions」 | §VI.A、表 II |
| Gururangan（同上，第二輪） | 超參數對照頁 | 「We train RoBERTa on each domain for 12.5K steps, which amounts to single pass on each domain dataset」；TAPT「Each dataset was trained for 100 epochs」；「an effective batch size of 2048 through gradient accumulation」 | §3.2、附錄 B |
| Koltai 等 2026（arXiv 2606.30430） | 出處 | arXiv 的 Comments 欄：「Accepted at ACSW'26 Workshop on Automotive Cyber Security」（v1，2026-06-29）。11/21 狀態檔「EuroS&PW 還是 ACSW」的問題解決 | arXiv 頁面 |

更早核對、這次沿用的（✅）：
- Moriano 2026（表 1、表 2、§4.4、§5.1）
- Moriano 2022（§IV-F、Fig. 5）
- Blevins 2021（§II-A、表 II）
- Koltai 2026 表 3、§5
- CANShield 2023（§V-A、§V-B、§VI-B）
- Verma 2024
- CANet 2020 §3.2
- CAN-ODTL 2023 §IV-C
- INDRA 2020 §VI-B

以上見 `docs/steps/2.2-13-road-split-v2.md` 的〈文獻依據〉和 `docs/claims/C07`、`C08`。

## 還沒核對到原文的

| 論文 | 用在哪 | 現在 | 原因 |
|---|---|---|---|
| Nam 等 2021，Bi-GPT（IEEE Access） | 用序列負對數概似打分、只用正常 CAN ID | 🟡（11/16 文獻調查的代理讀過） | IEEE 頁面這次讀不到 |
| Zavrtanik 等 2021，RIAD（Pattern Recognition） | 分組輪流遮的想法來源 | 📄 摘要、公開程式 | 沒找到開放全文 |
| Song、Kim、Kim 2016（ICOIN） | 同 ID 間隔抓注入 | 📄 摘要 | 付費牆 |
| FL-TFlow 2026；31 篇基礎模型論文的統計（C05）；19 篇 ROAD 論文的統計（C09） | CAN 上沒人用公開權重只做正常資料適應 | 🟡 代理讀全文 | 數量多，Claude 只抽查過 |

## 要帶回筆電改的

1. `docs/claims/C07-threshold.md`：INDRA 標的是 🟡。2.2-13 有 11/16 對過的原文引句，可以改成 ✅。
2. `docs/claims/C04-train-foundation-model.md`：Gururangan 2020 標的是 💭，這次核對過，可以改成 ✅（見上表）。
3. `docs/claims/C08-comparison-targets.md`、`docs/status-2026-11-21.md`：Koltai 的出處改成「ACSW'26 Workshop on Automotive Cyber Security（arXiv 2606.30430）」。
4. `results/teacher-road-screen/basic-metrics.md` 第 14 行：「MCC 不受攻擊佔比影響」是錯的。偵測率、誤報率固定時，MCC 在攻擊佔 67.6% 是 0.576、25% 是 0.699、1% 是 0.380（`data.json` 的 `prevalence`）。
5. Gururangan 2020 的文字寫「6 6 % warm-up」，是 ar5iv 的數學排版重複，原意是 6%，跟表 13 的 0.06 一致，沒有矛盾。
