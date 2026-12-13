# CSE432 Final Project Report: Leakage-Controlled Bangla Sentiment Analysis on BanglaBook Reviews

**Project Folder:** `CSE432_Bangla_Sentiment_Analysis`  
**Task:** Three-Class Bangla Sentiment Classification (`Negative = 0`, `Neutral = 1`, `Positive = 2`)  
**Models Evaluated:** Classical ML (`Linear SVM`, `Logistic Regression`, `Multinomial Naive Bayes`, `Random Forest`), Deep Learning (`BiGRU`, `TextCNN`, `BiLSTM`), Transformer (`csebuetnlp/banglabert`), Hyperparameter-Tuned Models, and Multi-Family Ensembles (`Hard Voting`, `Equal Soft Voting`, `Weighted Soft Voting`, `5-Fold CV Stacking Meta-Learner`)  
**Live Demo:** https://banglabook-sentiment-analysis.netlify.app  
**Source Repository:** https://github.com/samivai/banglabook-sentiment-analysis

---

## 1. Executive Summary & Problem Statement

### 1.1 Problem Statement
Sentiment analysis on low-resource morphologically rich languages such as Bengali poses unique linguistic and data-engineering challenges, especially in real-world e-commerce and book review corpora. The raw **BanglaBook** dataset (`158,065` reviews across Train, Validation, and Test splits) exhibits four compounding issues that invalidate naive text-classification pipelines:

1. **Severe Class Imbalance:** `89.57%` of raw training reviews are `Positive`, leaving only `6.12%` `Negative` and `4.30%` `Neutral`. A trivial majority-class classifier achieves `88.38%` validation accuracy while scoring only `0.3128` Macro F1, rendering raw accuracy misleading on its own.
2. **Cross-Split Data Leakage & Label Conflicts:** `37,821` duplicate review rows exist within training, `414` unique review texts carry conflicting sentiment labels, `5,877` reviews overlap between Train and Test, `3,359` overlap between Train and Validation, `1,686` overlap between Validation and Test, and `1,299` appear across all three splits.
3. **Noise, Encoding Artifacts & Character Truncation:** `1,434` training rows contain zero alphabetic characters (only emojis, digits, or punctuation), and `29,288` training reviews (`26.47%`) hit a `255`-character upstream truncation cap.
4. **Bengali Linguistic Sensitivity:** Standard stopword lists remove sentiment-inverting negation tokens (e.g., *না* [na / "not"], *নয়* [noy / "is not"], *নেই* [nei / "none"]) and intensifiers, while inflectional suffixes (*গুলো*, *টি*, *এর*) inflate sparse vocabularies.

### 1.2 Project Objectives & Executive Summary
Across **15 structured stages**, this project constructs a strictly leakage-controlled, end-to-end Bangla sentiment analysis system:
- **Objective 1 (Leak-Free Benchmark Construction):** Remove non-alphabetic noise, label conflicts, intra-split duplicates, and cross-split overlaps across all text representations (`61,091` Train, `10,152` Validation, `31,209` Test).
- **Objective 2 (Cross-Paradigm Modeling & Mathematical Formulation):** Formulate, train, and compare sparse TF-IDF Classical ML models, sequence Deep Learning models (`BiGRU`, `TextCNN`, `BiLSTM`), and fine-tuned `csebuetnlp/banglabert` under explicit imbalance-aware objective weighting.
- **Objective 3 (Hyperparameter Tuning & Multi-Family Ensembling):** Improve minority-class balance through systematic hyperparameter optimization (`50` total tuning trials) and multi-family ensemble learning.
- **Objective 4 (Explainability & Public Deployment):** Explain predictions via linear feature weights, leave-one-out `[MASK]` occlusion attribution, and length-stratified error analysis, and deploy an interactive client-side Netlify web app alongside a dual-engine Python Streamlit application.

On the held-out test set (`N = 31,209`), **Hyperparameter Tuning** improved every model family (`Linear SVM`: `0.5655 -> 0.5856`, `Logistic Regression`: `0.5435 -> 0.5773`, `BiGRU`: `0.5313 -> 0.5745`, and threshold-calibrated `BanglaBERT`: `0.6039 -> 0.6255` Macro F1). **Ensemble Learning** achieved the highest overall generalization: a **5-Fold Stratified Stacking Meta-Learner** combining `BanglaBERT`, `Tuned Linear SVM`, `Tuned Logistic Regression`, and `Tuned BiGRU` reached **`0.6302` Macro F1**, **`0.9110` Accuracy**, **`0.9097` Weighted F1**, and **`0.8581` ROC AUC**.

---

## 2. Dataset & Exploratory Data Analysis (Stages 1–2)

The raw corpus in `01_Dataset/raw/` contains nine original columns across three pre-partitioned CSV splits:
- **Train:** `110,645` reviews (`99,110` positive [89.57%], `6,772` negative [6.12%], `4,763` neutral [4.30%])
- **Validation:** `15,806` reviews
- **Test:** `31,614` reviews
- **Total Raw Corpus:** `158,065` reviews

Key quantitative findings from `02_Exploratory_Data_Analysis.ipynb`:
- **Review Length Distribution:** Mean `17.54` words (`107.56` characters), median `10` words. Exactly `29,288` training reviews (`26.47%`) terminate at `255` characters, revealing an upstream platform truncation limit. `15,791` reviews consist of a single word, and `1,434` training rows contain zero alphabetic characters.
- **Vocabulary Scale:** `1,941,130` raw word tokens and `179,330` unique whitespace-separated tokens before normalization.
- **Data Quality & Leakage Audit:** `37,821` duplicate training entries, `414` unique texts with conflicting ground-truth labels, `3,359` Train–Validation overlaps, `5,877` Train–Test overlaps, `1,686` Validation–Test overlaps, and `1,299` reviews shared across all three splits.

---

## 3. Methodology & Mathematical Formulations (Stages 3–13)

### 3.1 Data Cleaning & Leakage-Controlled Splitting (`03_Data_Cleaning.ipynb`)
1. **Schema & Label Integrity:** Retained `["id", "Review", "sentiment", "label"]` and verified zero string-to-integer label mismatches (`negative = 0`, `neutral = 1`, `positive = 2`).
2. **Unicode & Whitespace Normalization:** Applied Unicode NFC normalization, stripped invisible zero-width and BOM markers (`U+200B`, `U+FEFF`), and collapsed repeated whitespace to form `clean_review`.
3. **Non-Alphabetic Noise Removal:** Dropped rows containing no Unicode alphabetic letters (`1,434` Train, `245` Validation, `405` Test).
4. **Conflict & Duplicate Elimination:** Purged `376` conflicting-label unique texts (`20,182` rows) and `17,648` exact intra-train duplicates.
5. **Cross-Split Leakage Removal:** Removed `4,871` Validation rows overlapping with Test, and `7,523` Train rows overlapping with Validation or Test.
   - **Cleaned Split Sizes:** Train `63,858` (`57.71%` retained), Validation `10,690` (`67.63%` retained), Test `31,209` (`98.72%` retained).

### 3.2 Dual-Track Bangla Text Preprocessing (`04_Bangla_Text_Preprocessing.ipynb`)
Because classical sparse models and pre-trained transformers have conflicting normalization needs, four parallel text columns were produced:
- `ml_text`: URL removal, lowercasing, and Bangla-aware character filtering retaining Unicode Letters (`L`), Combining Marks (`M`), Numbers (`N`), `ZWNJ` (`U+200C`), and `ZWJ` (`U+200D`), compressing raw vocabulary from `164,174` (`clean_review`) to `98,077`.
- `no_stopwords_text`: Removed `33` high-frequency Bangla function words while explicitly **protecting `19` sentiment-critical negation and intensifier tokens**: *না* (`na`, not), *নয়* (`noy`, is not), *নয়* (`noy`), *নেই* (`nei`, none), *নি* (`ni`), *নাই* (`nai`), *কখনো* (`kokhono`, ever), *কখনও* (`kokhonoo`), *কিন্তু* (`kintu`, but), *তবে* (`tobe`, however), *যদিও* (`jodio`, although), *খুব* (`khub`, very), *অনেক* (`onek`, many/much), *অত্যন্ত* (`otyonto`, extremely), *বেশি* (`beshi`, more), *কম* (`kom`, less), *একদম* (`ekdom`, totally), *মোটেও* (`moteo`, at all), and *একেবারে* (`ekebare`, completely).
- `stemmed_text`: Lightweight suffix stripping for common Bangla nominal and case markers (e.g., *গুলো* [-gulo], *গুলি* [-guli], *টি* [-ti], *টা* [-ta], *এর* [-er], *তে* [-te]), reducing vocabulary further to `93,010`.
- `bert_text`: Normalized with `csebuetnlp/normalizer` while keeping natural punctuation and sentence casing intact for `csebuetnlp/banglabert`. Subword length profiling showed a mean of `33.07` WordPiece tokens with `99.99%` of training reviews covered at `max_length = 128`.
- **Cross-Representation Leakage Scrub:** Audited overlaps across *all four* text representations, dropping `538` Validation rows and `2,767` Train rows to guarantee zero normalized leakage.

**Final Leak-Free Processed Splits:**
- **Train:** `61,091` (`54,225` Positive [88.76%], `4,272` Negative [6.99%], `2,594` Neutral [4.25%])
- **Validation:** `10,152` (`8,972` Positive [88.38%], `728` Negative [7.17%], `452` Neutral [4.45%])
- **Test:** `31,209` (`27,957` Positive [89.58%], `1,908` Negative [6.11%], `1,344` Neutral [4.31%])

### 3.3 Feature Engineering & Class Imbalance Formulations (`05_Feature_Engineering.ipynb`)

#### Sublinear TF-IDF Hybrid Feature Representation
For each document $d$ and term or character n-gram $t$, sublinear term frequency dampening prevents long repetitive reviews from dominating vector magnitude:

$$\text{tf}_{\text{sub}}(t, d) = \begin{cases} 1 + \ln(\text{tf}(t, d)), & \text{if } \text{tf}(t, d) > 0 \\ 0, & \text{otherwise} \end{cases}$$

Using scikit-learn's smoothed inverse document frequency over $N$ training documents,

$$\text{idf}(t) = \ln\!\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$

we compute unnormalized weights $u_t(d) = \text{tf}_{\text{sub}}(t, d) \cdot \text{idf}(t)$ and apply row-wise $L_2$ normalization $\hat{\mathbf{v}}(d) = \mathbf{u}(d) / \|\mathbf{u}(d)\|_2$. Our best sparse representation concatenates `50,000` word unigrams/bigrams (`min_df = 2`) with `50,000` character `3–5`-grams (`min_df = 3`):

$$\mathbf{x}_{\text{comb}}(d) = \left[\, \hat{\mathbf{v}}_{\text{word}}(d) \;\big\|\; \hat{\mathbf{v}}_{\text{char}}(d) \,\right] \in \mathbb{R}^{100,000}$$

#### Inverse-Frequency & Square-Root Balanced Class Weighting
Given $K = 3$ classes, $N = 61,091$ training instances, and class counts $N_c$, the standard balanced class weight is:

$$w_c = \frac{N}{K \cdot N_c} \quad \Longrightarrow \quad w_0 = 4.7668\text{ (Negative)},\;\; w_1 = 7.8503\text{ (Neutral)},\;\; w_2 = 0.3755\text{ (Positive)}$$

Because inverse-frequency weighting can cause aggressive minority-class over-prediction in smooth probabilistic models, Stage 11 also evaluated **square-root balanced weights**:

$$w_c^{(\text{sqrt})} = \sqrt{w_c} \quad \Longrightarrow \quad w_0^{(\text{sqrt})} = 2.183,\;\; w_1^{(\text{sqrt})} = 2.802,\;\; w_2^{(\text{sqrt})} = 0.613$$

alongside mild manual weights $\{0: 2.5, 1: 3.5, 2: 0.6\}$.

### 3.4 Multi-Paradigm Model Formulations (`06–08` & `10_Hyperparameter_Tuning`)

1. **Linear Support Vector Machine (`LinearSVC`):** Trains $K$ one-vs-rest hyperplanes by minimizing class-weighted $L_2$-regularized squared hinge loss with penalty parameter $C > 0$:
   $$\min_{\mathbf{w}_c, b_c} \frac{1}{2}\|\mathbf{w}_c\|_2^2 + C \sum_{i=1}^{N} w_{y_i} \max\!\left(0,\; 1 - y_{ic}\left(\mathbf{w}_c^\top \mathbf{x}_i + b_c\right)\right)^2, \quad y_{ic} \in \{-1, +1\}$$
   Decision margins $s_c(\mathbf{x}) = \mathbf{w}_c^\top \mathbf{x} + b_c$ are normalized via softmax to produce probability estimates for ROC AUC and soft ensemble voting.

2. **Multinomial Logistic Regression (`lbfgs`):** Minimizes $L_2$-regularized weighted cross-entropy over weight matrix $\mathbf{W} \in \mathbb{R}^{K \times D}$:
   $$\mathcal{L}_{\text{LR}}(\mathbf{W}, \mathbf{b}) = -\sum_{i=1}^{N} w_{y_i} \ln\!\left(\frac{\exp(\mathbf{w}_{y_i}^\top \mathbf{x}_i + b_{y_i})}{\sum_{k=1}^{K} \exp(\mathbf{w}_k^\top \mathbf{x}_i + b_k)}\right) + \frac{1}{2C}\|\mathbf{W}\|_F^2$$

3. **Multinomial Naive Bayes:** Estimates Laplace-smoothed class-conditional likelihoods ($\alpha > 0$) with class-balanced sample weights:
   $$\hat{y} = \arg\max_{c \in \{0,1,2\}} \left[ \ln \hat{P}(c) + \sum_{j=1}^{D} x_{j} \ln \left(\frac{\sum_{i:\, y_i = c} w_{y_i} x_{ij} + \alpha}{\sum_{i:\, y_i = c} \sum_{m=1}^{D} w_{y_i} x_{im} + \alpha D}\right) \right]$$

4. **Bidirectional GRU with Masked Mean+Max Pooling (`BiGRU`, PyTorch):** Tokenized integer sequences ($L = 80$, vocab $30,000$) pass through an embedding layer ($d_e = 128$, dropout $p$) and a 2-layer Bidirectional GRU producing hidden states $\mathbf{h}_t = [\overrightarrow{\text{GRU}}(\mathbf{e}_t) \;\|\; \overleftarrow{\text{GRU}}(\mathbf{e}_t)] \in \mathbb{R}^{2H}$. With padding mask $m_t = \mathbb{I}(x_t \neq \text{PAD})$, sequence representation concatenates masked average and max pooling before a 2-layer MLP classifier:
   $$\mathbf{h}_{\text{avg}} = \frac{\sum_{t=1}^{T} m_t \mathbf{h}_t}{\max\!\left(\sum_{t=1}^{T} m_t, 1\right)}, \qquad \mathbf{h}_{\text{max}} = \max_{t:\, m_t = 1} \mathbf{h}_t, \qquad \mathbf{z} = \left[\mathbf{h}_{\text{avg}} \;\big\|\; \mathbf{h}_{\text{max}}\right] \in \mathbb{R}^{4H}$$
   Optimization uses `AdamW` (`weight_decay = 1e-4`) and weighted `CrossEntropyLoss`. Compare baselines `TextCNN` (parallel 1D convolutions) and `BiLSTM` (2-layer bidirectional LSTM with the same pooling head).

5. **Fine-Tuned `csebuetnlp/banglabert` & Post-Hoc Threshold Calibration:** A pre-trained Bengali ELECTRA transformer (`max_length = 128`, `lr = 2e-5`, `batch_size = 32`, `fp16 = True`, `3` epochs) minimizes class-weighted `CrossEntropyLoss`. At inference, post-hoc threshold calibration scales predicted softmax probabilities using validation-tuned class multipliers $\boldsymbol{\alpha} = [0.5, 0.4, 1.0]$ to balance precision and recall under extreme skew:
   $$\hat{y}_{\text{cal}}(\mathbf{x}) = \arg\max_{c \in \{0,1,2\}} \Big(\alpha_c \cdot P_{\text{BERT}}(y = c \mid \mathbf{x})\Big)$$

### 3.5 Multi-Family Ensemble Formulations (`10_Hyperparameter_Tuning_and_Ensemble.ipynb`)
Let $\mathcal{M} = \{\text{BanglaBERT}, \text{Tuned Linear SVM}, \text{Tuned LR}, \text{Tuned BiGRU}\}$ denote the four tuned base learners producing predicted class probability vectors $\mathbf{p}^{(m)}(\mathbf{x}) \in \Delta^2$:
- **Hard Voting (Majority Consensus):** Aggregates predicted labels from `BanglaBERT`, `Tuned Linear SVM`, and `Tuned BiGRU` (with `BanglaBERT` breaking 3-way ties).
- **Equal Soft Voting:** Uniform probability average across all four model families: $\bar{\mathbf{p}}(\mathbf{x}) = \frac{1}{4}\sum_{m=1}^{4}\mathbf{p}^{(m)}(\mathbf{x})$.
- **Weighted Soft Voting:** Grid search on the validation simplex ($\lambda_m \ge 0$, $\sum_m \lambda_m = 1$) yielded optimal weights $\boldsymbol{\lambda} = [0.556,\; 0.222,\; 0.000,\; 0.222]$ for `(BERT, SVM, LR, BiGRU)`:
  $$\mathbf{p}_{\text{wt}}(\mathbf{x}) = \sum_{m=1}^{4} \lambda_m \mathbf{p}^{(m)}(\mathbf{x})$$
- **5-Fold Stratified Stacking Meta-Learner:** Concatenates all four probability vectors into a $12$-dimensional meta-feature representation:
  $$\mathbf{z}_{\text{meta}}(\mathbf{x}) = \left[\mathbf{p}_{\text{BERT}}(\mathbf{x}) \;\big\|\; \mathbf{p}_{\text{SVM}}(\mathbf{x}) \;\big\|\; \mathbf{p}_{\text{LR}}(\mathbf{x}) \;\big\|\; \mathbf{p}_{\text{BiGRU}}(\mathbf{x})\right] \in \mathbb{R}^{12}$$
  A `sqrt_balanced` Multinomial Logistic Regression meta-learner (`C = 1.0`) is evaluated via 5-fold Stratified Cross-Validation on Validation and fitted on full Validation meta-features for held-out Test prediction.

### 3.6 Explainability & Primary Evaluation Metrics
- **Leave-One-Out `[MASK]` Occlusion Attribution (`09_Final_Evaluation_and_Explainability.ipynb`):** Measures token $t_j$'s causal contribution to BanglaBERT's predicted probability by substituting `[MASK]` at position $j$:
  $$\Delta P(t_j) = P_{\text{BERT}}(y = \hat{y} \mid \mathbf{x}) - P_{\text{BERT}}(y = \hat{y} \mid \mathbf{x}_{\setminus j \leftarrow [\text{MASK}]})$$
- **Classwise & Macro Evaluation Metrics:** Because majority-class skewness makes overall Accuracy insensitive to minority failure, we optimize and report **Macro F1** and **Macro One-vs-Rest ROC AUC** alongside **Weighted F1** and **Accuracy**:
  $$P_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}, \quad R_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}, \quad F_{1,c} = \frac{2 P_c R_c}{P_c + R_c}$$
  $$F_1^{\text{macro}} = \frac{1}{K}\sum_{c=1}^{K} F_{1,c}, \qquad F_1^{\text{weighted}} = \sum_{c=1}^{K} \frac{N_c}{N} F_{1,c}, \qquad \text{ROC AUC}_{\text{macro}} = \frac{1}{K}\sum_{c=1}^{K} \text{AUC}_c^{\text{OvR}}$$

---

## 4. Experimental Findings & Benchmark Evaluation (Stages 5–12)

### 4.1 Feature Engineering Ablation on Validation (`N = 10,152`)
Evaluated with class-weighted Logistic Regression (`C = 1.0`) against the majority-class baseline (`0.8838` Accuracy, `0.3128` Macro F1):

| Experiment | Features | Acc | Macro P | Macro R | Macro F1 | Wtd F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **D - Combined TF-IDF** | **100,000** | **0.8384** | **0.5177** | 0.5876 | **0.5432** | **0.8551** |
| F - TF-IDF + Stopwords + Stem | 50,000 | 0.8271 | 0.5134 | 0.5943 | 0.5401 | 0.8485 |
| B - Word TF-IDF (1–2 grams) | 50,000 | 0.8276 | 0.5128 | 0.5932 | 0.5396 | 0.8489 |
| E - TF-IDF + Stopword Removal | 50,000 | 0.8257 | 0.5114 | 0.5904 | 0.5372 | 0.8479 |
| C - Char TF-IDF (3–5 grams) | 50,000 | 0.7862 | 0.4874 | **0.5972** | 0.5141 | 0.8224 |
| A - Bag-of-Words | 30,000 | 0.7997 | 0.4771 | 0.5690 | 0.5035 | 0.8284 |

**Finding:** Concatenating 50k word n-grams and 50k subword character 3–5-grams captured both phrase semantics and Bengali inflectional morphology (`0.5432` Macro F1).

### 4.2 Baseline Paradigm Comparison on Validation (`N = 10,152`)

| Model | Family | Features | Acc | Macro P | Macro R | Macro F1 | Wtd F1 | AUC | Time (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BanglaBERT** | Transformer | BERT (128) | 0.8828 | **0.6215** | **0.6615** | **0.6355** | **0.8924** | **0.8427** | 839.56 |
| **Linear SVM** | Classical ML | Comb. TF-IDF | **0.8929** | 0.5905 | 0.5425 | 0.5626 | 0.8851 | 0.7964 | 31.33 |
| **Logistic Regression** | Classical ML | Comb. TF-IDF | 0.8384 | 0.5177 | 0.5876 | 0.5432 | 0.8551 | 0.8062 | 64.29 |
| **BiGRU** | Deep Learning | Emb (80) | 0.8231 | 0.5040 | 0.5918 | 0.5328 | 0.8449 | 0.7966 | 84.40 |
| **TextCNN** | Deep Learning | Emb (80) | 0.7925 | 0.5052 | 0.5907 | 0.5236 | 0.8288 | 0.7859 | 55.00 |
| **BiLSTM** | Deep Learning | Emb (80) | 0.7878 | 0.5083 | 0.5958 | 0.5221 | 0.8265 | 0.8010 | 103.55 |
| **Multinomial NB** | Classical ML | Comb. TF-IDF | 0.7483 | 0.4771 | 0.6037 | 0.4973 | 0.7986 | 0.8074 | 0.32 |
| **Random Forest** | Classical ML | Word TF-IDF | 0.7721 | 0.4543 | 0.5618 | 0.4758 | 0.8061 | 0.7820 | 14.36 |

### 4.3 Systematic Hyperparameter Tuning (`50` Trials, Stage 11)
Hyperparameter searches across `Linear SVM` (20 trials), `Logistic Regression` (12 trials), `Multinomial NB` (12 trials), and `BiGRU` (6 trials), plus probability threshold calibration for `BanglaBERT`, improved validation and test Macro F1 across all five models:

| Model | Best Tuned Configuration | Base Val F1 | Tuned Val F1 | Tuned Test F1 | Test Acc |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **BanglaBERT (Calibrated)** | `mult = [0.5, 0.4, 1.0]` | 0.6355 | **0.6517** | **0.6255** | **0.9143** |
| **Tuned Linear SVM** | `C = 0.1`, `cw = balanced` | 0.5626 | 0.5839 | 0.5856 | 0.9135 |
| **Tuned Logistic Regression** | `C = 0.5`, `cw = sqrt_balanced` | 0.5432 | 0.5834 | 0.5773 | 0.9125 |
| **Tuned BiGRU** | `hid=128, drop=0.4, lr=1e-3, sqrt_bal` | 0.5328 | 0.5706 | 0.5745 | 0.8968 |
| **Tuned Multinomial NB** | `alpha = 0.05`, `cw = sqrt_balanced` | 0.4973 | 0.5570 | 0.5542 | 0.8751 |

**Key Finding:** `sqrt_balanced` weighting dampened extreme minority penalties in Logistic Regression, Multinomial NB, and BiGRU, substantially reducing false minority positives while preserving recall.

### 4.4 Final Held-Out Test Evaluation Across All 13 Variants (`N = 31,209`)
Evaluated once on the untouched `test_processed.csv` split (`1,908` Negative, `1,344` Neutral, `27,957` Positive):

| Model | Family | Acc | Macro P | Macro R | Macro F1 | Wtd F1 | ROC AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stacking Meta-Learner** | **Ensemble** | 0.9110 | 0.6378 | 0.6231 | **0.6302** | 0.9097 | **0.8581** |
| **Weighted Soft Voting** | Ensemble | 0.9078 | 0.6297 | 0.6229 | 0.6262 | 0.9077 | 0.8525 |
| **BanglaBERT (Calibrated)** | Tuned | 0.9143 | 0.6412 | 0.6128 | 0.6255 | **0.9106** | 0.8431 |
| **Equal Soft Voting** | Ensemble | **0.9165** | **0.6524** | 0.5950 | 0.6190 | 0.9101 | 0.8523 |
| **Hard Voting** | Ensemble | 0.9137 | 0.6489 | 0.5875 | 0.6139 | 0.9079 | 0.8539 |
| **BanglaBERT (Baseline)** | Baseline | 0.8526 | 0.5965 | **0.6512** | 0.6039 | 0.8770 | 0.8340 |
| **Tuned Linear SVM** | Tuned | 0.9135 | 0.6402 | 0.5540 | 0.5856 | 0.9031 | 0.8293 |
| **Tuned Logistic Regression** | Tuned | 0.9125 | 0.6335 | 0.5477 | 0.5773 | 0.9013 | 0.8336 |
| **Tuned BiGRU** | Tuned | 0.8968 | 0.5861 | 0.5643 | 0.5745 | 0.8938 | 0.8256 |
| **Linear SVM (Baseline)** | Baseline | 0.9053 | 0.6003 | 0.5441 | 0.5655 | 0.8963 | 0.8019 |
| **Tuned Multinomial NB** | Tuned | 0.8751 | 0.5366 | 0.5770 | 0.5542 | 0.8803 | 0.8204 |
| **Logistic Regression (Base)** | Baseline | 0.8202 | 0.5190 | 0.6129 | 0.5435 | 0.8501 | 0.8147 |
| **BiGRU (Baseline)** | Baseline | 0.8409 | 0.5011 | 0.5874 | 0.5313 | 0.8591 | 0.8037 |

#### Per-Class Held-Out Test Performance (Key Models)

| Model | Negative F1 (`n=1,908`) | Neutral F1 (`n=1,344`) | Positive F1 (`n=27,957`) |
| :--- | ---: | ---: | ---: |
| **Stacking Meta-Learner** | **0.6633** (P: 0.6801, R: 0.6473) | **0.2702** (P: 0.2791, R: 0.2619) | 0.9572 (P: 0.9543, R: 0.9602) |
| **BanglaBERT (Calibrated)** | 0.6611 (P: 0.6790, R: 0.6441) | 0.2564 (P: 0.2921, R: 0.2284) | **0.9590** (P: 0.9524, R: 0.9657) |
| **Tuned Linear SVM** | 0.5844 (P: 0.6588, R: 0.5252) | 0.2143 (P: 0.3214, R: 0.1607) | 0.9580 (P: 0.9405, R: 0.9761) |
| **BanglaBERT (Baseline)** | 0.6608 (P: 0.6710, R: 0.6509) | 0.2279 (P: 0.1571, R: 0.4152) | 0.9229 (P: 0.9614, R: 0.8874) |
| **Linear SVM (Baseline)** | 0.5528 (P: 0.5943, R: 0.5168) | 0.1898 (P: 0.2668, R: 0.1473) | 0.9538 (P: 0.9397, R: 0.9683) |

**Overall Best Model:** The **5-Fold CV Stacking Meta-Learner** achieves the highest Test Macro F1 (`0.6302`) and Test ROC AUC (`0.8581`), lifting Neutral F1 from `0.2279` (baseline BanglaBERT) to `0.2702`. **Equal Soft Voting** achieves the highest overall Accuracy (`0.9165`).

---

## 5. Explainable AI & Length-Stratified Error Analysis (`05_Explainability/`)

1. **Classical ML Feature Importance (`classical_top_word_features.csv`):**
   - **Negative predictors:** *না* ("not", weight `2.634`), *সবচেয়ে খারাপ* ("worst", `2.402`), and *লাগলো না* ("did not like", `1.899`).
   - **Neutral predictors:** *গড়* ("average", `2.126`) and *কিছুটা আলাদা* ("somewhat different", `2.105`).
   - **Positive predictors:** *ভালো লাগছে* ("feels good", `1.267`) and *অসাধারণ* ("extraordinary", `0.977`).
   - Bag-of-words TF-IDF remains vulnerable to spurious domain or topical n-grams lacking sentence-level syntactic scope.

2. **BanglaBERT `[MASK]` Occlusion Attribution (`banglabert_word_attributions.csv`):**
   - Leave-one-out `[MASK]` perturbation confirms that `BanglaBERT` attends to compositional discourse cues: *তবে* ("however", `+0.0225`) and *একটু* ("a bit", `+0.0539`) drive `Neutral` predictions; *বাজে* ("bad") and *ফালতু* ("rubbish") drive `Negative`; *আলহামদুলিল্লাহ* ("Alhamdulillah", `+0.0056`) and *সহজ* ("easy") drive `Positive`.

3. **Length-Stratified Error Analysis (`error_analysis_by_length.csv`):**

| Review Length Bucket | Test Count | Accuracy | Macro F1 | Error Rate |
| :--- | ---: | ---: | ---: | ---: |
| **Short (`<= 5` words)** | `12,199` | `0.7966` | `0.5733` | `20.34%` |
| **Medium (`6–20` words)** | `7,321` | **`0.8973`** | **`0.6450`** | **`10.27%`** |
| **Long (`> 20` words)** | `11,689` | `0.8831` | `0.6160` | `11.69%` |

Short `1–5` word reviews exhibit the highest error rate (`20.34%`) due to scarce disambiguating context, whereas medium-length (`6–20` word) reviews provide balanced semantic context (`0.6450` Macro F1).

---

## 6. Deployed Solution, Limitations & Future Work

### 6.1 Implemented Deployment Architecture (`06_Streamlit_App/`, `netlify_site/`, GitHub)
1. **Public Web Application (Netlify):** Live at **https://banglabook-sentiment-analysis.netlify.app**. Exports our **Tuned Linear SVM** (`1.17 MB` quantized vocabulary + weights in `data/svm_model.json`, `91.35%` Test Accuracy) directly into client-side JavaScript (`0` backend cold-start), featuring instant single-review Bangla sentiment inference, token-level green/red contribution highlights, batch CSV scoring, interactive benchmark comparisons, and Explainable AI charts.
2. **Full Python Streamlit Application (`06_Streamlit_App/app.py`):** Dual-engine local/server interface supporting full `BanglaBERT` (`csebuetnlp/banglabert`) neural inference with interactive leave-one-out `[MASK]` occlusion heatmaps alongside fast `Linear SVM` analysis and CSV batch scoring.
3. **Open Reproducible Repository (GitHub):** Published at **https://github.com/samivai/banglabook-sentiment-analysis** with all notebooks (`02`–`10`), metrics CSVs, XAI artifacts, report, and presentation assets.

### 6.2 Limitations & Future Work
- **Minority Neutral Ceiling:** Even after stacking (`0.2702` Neutral F1), distinguishing `Neutral` (`4.25%` of train) from lukewarm `Positive` or hedged `Negative` reviews remains challenging due to subjective rating boundaries.
- **255-Character Upstream Truncation:** Over a quarter (`26.47%`) of training reviews were capped upstream, cutting off late sentiment reversals (*কিন্তু* / "but" clauses near the end of reviews).
- **Future Directions:** Exploring focal loss or label-smoothed ordinal regression (`0 < 1 < 2`), LLM-assisted paraphrasing/oversampling specifically for the `Neutral` class, and quantized ONNX/WebGPU deployment of `BanglaBERT` directly inside the static web interface.
